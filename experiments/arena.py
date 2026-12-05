"""Run and summarize reproducible batches through the observer's course referee.

标准开局批次仍然走观察面板自己的调度器（``server.execute_batch``）：命令行、
批次文件和恢复流程与之前完全一致。带 ``--opening-set`` 的批次由本文件执行，
因为观察面板的子进程命令行无法传递开局；每局依然在独立解释器里运行
（``arena.py --play-slot <json>``），一个卡死的机器人不会拖垮整批。

每个批次报告（对应 docs/zdh-v4-plan.md §3.1 与 §5.3）：

* 总体、执攻、执守得分率，以及按 ``(seed, opening)`` 换边配对的 Bootstrap 95% 区间；
* 双方种子与双方源码 SHA-256，使任何一对都能精确重放；
* 故障统计（超时/非法走法/异常）与无故障子集得分率分开给出；
* 同 SHA 版本提示：同一份源码的两个 ID 不能被当成两份独立证据；
* 棋谱去重：``unique_openings``、``unique_prefix_6ply``、``unique_full_games``、
  ``d4_unique_full_games``（旋转镜像下的不同完整棋谱数）。

用法::

    py -3.12 -B experiments/arena.py batch-s1-smoke --versions zdh-v4-search zdh-v3-context-search \
        --opening-set experiments/openings.json --pairs 10
    py -3.12 -B experiments/arena.py batch-s1-base --summary
"""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from math import ceil
import os
from pathlib import Path
import random
from statistics import mean, median
import subprocess
import sys
import threading


PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _entry in (str(PROJECT_ROOT / "tools" / "observer"), str(PROJECT_ROOT / "experiments")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import openings as opening_book  # noqa: E402
from matches import play_game  # noqa: E402
from records import (  # noqa: E402
    RUNS_DIR, current_time, load_run, read_summary, resolve_version, save_json,
)
from server import TASKS, batch_path, execute_batch  # noqa: E402

DEFAULT_WORKERS = 4
MAX_WORKERS = 8
# 一局最多 60s + 60s，再叠加开局重放与记录开销；240s 只是防挂死的护栏。
WORKER_TIMEOUT_SECONDS = 240
BOOTSTRAP_SEED = 8311
BOOTSTRAP_RESAMPLES = 4000
PREFIX_PLIES = 6


# ---------------------------------------------------------------------------
# 统计工具
# ---------------------------------------------------------------------------

def percentile(values, fraction):
    if values:
        return sorted(values)[max(0, ceil(len(values) * fraction) - 1)]
    return None


def paired_interval(values, seed=BOOTSTRAP_SEED, resamples=BOOTSTRAP_RESAMPLES):
    """固定种子的配对 Bootstrap 均值区间；样本单位是完整换边配对。"""
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    samples = [mean(rng.choices(values, k=len(values))) for _ in range(resamples)]
    return [percentile(samples, 0.025), percentile(samples, 0.975)]


def bootstrap_mean(values, seed=BOOTSTRAP_SEED, resamples=BOOTSTRAP_RESAMPLES):
    """固定种子的单样本 Bootstrap 均值区间，用于执攻/执守得分率。"""
    if not values:
        return {"n": 0, "mean": None, "low": None, "high": None}
    interval = paired_interval(values, seed, resamples)
    return {
        "n": len(values),
        "mean": mean(values),
        "low": interval[0] if interval else None,
        "high": interval[1] if interval else None,
    }


def points(result, side):
    return 0.5 if result == "draw" else float(result == f"{side}_win")


def summarize_roles(roles):
    role_stats = {}
    for side, rows in sorted(roles.items()):
        scores = [score for score, _ in rows]
        elapsed = [seconds for _, seconds in rows if seconds is not None]
        role_stats[side] = {
            "games": len(scores), "win_draw_loss": [scores.count(value) for value in (1, 0.5, 0)],
            "points": sum(scores) * 2, "score_rate": mean(scores) if scores else None,
            "score_rate_interval_95": bootstrap_mean(scores),
            "elapsed_mean_seconds": mean(elapsed) if elapsed else None,
            "elapsed_median_seconds": median(elapsed) if elapsed else None,
            "elapsed_p95_seconds": percentile(elapsed, 0.95),
            "elapsed_max_seconds": max(elapsed, default=None),
        }
    return role_stats


# ---------------------------------------------------------------------------
# 质量、身份与去重
# ---------------------------------------------------------------------------

def fault_summary(games_runs):
    counts = Counter()
    for _game, run in games_runs:
        if run.get("end_reason") in ("worker_error", "worker_timeout"):
            counts["worker_error"] += 1
        elif run.get("exception"):
            counts["exception"] += 1
        elif run.get("timeout"):
            counts["timeout"] += 1
        elif run.get("illegal_move"):
            counts["illegal_move"] += 1
        elif run.get("result") == "error":
            counts["worker_error"] += 1
        else:
            counts["clean"] += 1
    total = sum(counts.values())
    faults = total - counts["clean"]
    return {
        "games": total, "clean": counts["clean"], "timeout": counts["timeout"],
        "illegal_move": counts["illegal_move"], "exception": counts["exception"],
        "worker_error": counts["worker_error"], "fault_games": faults,
        "fault_rate": (faults / total) if total else None,
    }


def same_sha_aliases(games_runs):
    """同一份源码出现在多个版本 ID 下时给出提示，避免重复当作独立证据。"""
    sha_to_versions = defaultdict(set)
    for game, run in games_runs:
        hashes = run.get("version_hashes") or {}
        for side in ("attacker", "defender"):
            value = hashes.get(side)
            if isinstance(value, str) and value:
                sha_to_versions[value].add(game[side])
    aliases = [
        {"sha256": sha, "versions": sorted(versions), "count": len(versions)}
        for sha, versions in sorted(sha_to_versions.items()) if len(versions) > 1
    ]
    warnings = [
        "{} 个版本 ID 共用同一 SHA-256（{}）：它们不能算作独立证据。".format(
            item["count"], ", ".join(item["versions"]))
        for item in aliases
    ]
    return {"aliases": aliases, "warnings": warnings}


def game_sequence(run):
    sequence = []
    for step in run.get("moves") or []:
        if not isinstance(step, dict):
            continue
        try:
            sequence.append(opening_book.flat_move(step.get("move")))
        except (TypeError, ValueError):
            continue
    return sequence


def dedup_summary(games_runs):
    """开局、6 手前缀与完整棋谱的去重计数（含 D4 旋转镜像）。"""
    openings_seen = set()
    prefix = set()
    full = set()
    d4_full = set()
    skipped = 0
    for game, run in games_runs:
        openings_seen.add(run.get("opening_id") or game.get("opening_id") or "standard")
        sequence = game_sequence(run)
        if not sequence:
            skipped += 1
            continue
        prefix.add(tuple(sequence[:PREFIX_PLIES]))
        full.add(tuple(sequence))
        d4_full.add(opening_book.d4_canonical_game_key(sequence))
    return {
        "unique_openings": len(openings_seen),
        "unique_prefix_6ply": len(prefix),
        "unique_full_games": len(full),
        "d4_unique_full_games": len(d4_full),
        "games_without_moves": skipped,
    }


def version_identity(games_runs):
    """``{version: {"sha256": [...], "bot_seeds": [...]}}``，用于复现与同 SHA 检查。"""
    identity = defaultdict(lambda: {"sha256": set(), "bot_seeds": set()})
    for game, run in games_runs:
        hashes = run.get("version_hashes") or {}
        bot_seeds = run.get("bot_seeds") or {}
        for side in ("attacker", "defender"):
            version = game[side]
            sha = hashes.get(side)
            if isinstance(sha, str) and sha:
                identity[version]["sha256"].add(sha)
            seed = bot_seeds.get(side)
            if type(seed) is int:
                identity[version]["bot_seeds"].add(seed)
    return {
        version: {"sha256": sorted(values["sha256"]),
                  "bot_seeds": sorted(values["bot_seeds"])}
        for version, values in sorted(identity.items())
    }


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------

def summarize(task):
    completed = []
    unreadable = 0
    for index, game in enumerate(task["schedule"], 1):
        run_id = f"{task['id']}-{index:05}"
        if not (RUNS_DIR / f"{run_id}.json").is_file():
            continue
        try:
            completed.append((game, load_run(run_id)))
        except (OSError, ValueError, json.JSONDecodeError):
            unreadable += 1

    faults = Counter()
    series = defaultdict(list)
    for game, run in completed:
        faults.update([run.get("end_reason") or "unknown"])
        if run["result"] in ("attacker_win", "defender_win", "draw"):
            versions = tuple(sorted((game["attacker"], game["defender"])))
            series[versions].append((game, run))

    matchups = []
    for (version, opponent), games in sorted(series.items()):
        overall = []
        clean_scores = []
        by_pair = defaultdict(list)
        roles = defaultdict(list)
        opponent_roles = defaultdict(list)
        openings_used = set()
        for game, run in games:
            side = "attacker" if game["attacker"] == version else "defender"
            other_side = "defender" if side == "attacker" else "attacker"
            score = points(run["result"], side)
            overall.append(score)
            roles[side].append((score, run.get(f"{side}_elapsed_seconds")))
            opponent_roles[other_side].append((1 - score, run.get(f"{other_side}_elapsed_seconds")))
            by_pair[(run.get("seed"), run.get("opening_id") or game.get("opening_id") or "standard")].append(
                (side, score))
            if not (run.get("exception") or run.get("timeout") or run.get("illegal_move")
                    or run.get("result") == "error"):
                clean_scores.append(score)
            openings_used.add(run.get("opening_id") or game.get("opening_id") or "standard")
        paired_scores = defaultdict(list)
        for (seed, opening_id), group in by_pair.items():
            if len(group) == 2 and group[0][0] != group[1][0]:
                cluster = opening_id if task.get("opening_set") else seed
                paired_scores[cluster].append(mean(score for _, score in group))
        identity = version_identity(games)
        matchups.append({
            "version": version,
            "opponent": opponent,
            "score_rate": mean(overall) if overall else None,
            "paired_groups": sum(map(len, paired_scores.values())),
            "paired_interval_sample_count": len(paired_scores),
            "paired_score_interval_95": paired_interval(
                [mean(scores) for scores in paired_scores.values()]),
            "roles": summarize_roles(roles),
            "opponent_roles": summarize_roles(opponent_roles),
            "faults": fault_summary(games),
            "score_rate_clean": mean(clean_scores) if clean_scores else None,
            "clean_games": len(clean_scores),
            "openings": sorted(openings_used),
            "identity": identity,
        })

    return {
        "batch_id": task["id"],
        "planned_games": len(task["schedule"]),
        "recorded_games": len(completed),
        "unreadable_games": unreadable,
        "end_reasons": dict(faults),
        "max_plies": max((run.get("plies") or 0 for _, run in completed), default=0),
        "opening_set": {key: value for key, value in (task.get("opening_set") or {}).items()
                        if key != "openings"},
        "faults": fault_summary(completed),
        "same_sha": same_sha_aliases(completed),
        "dedup": dedup_summary(completed),
        "matchups": matchups,
    }


# ---------------------------------------------------------------------------
# 赛程
# ---------------------------------------------------------------------------

def bot_seed(bot_id, opening_id, pair_seed):
    """按机器人身份固定的种子：交换攻守后同一机器人仍拿到同一个种子。"""
    material = "{}|{}|{}".format(bot_id, opening_id, pair_seed).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:4], "little") & 0x7FFFFFFF


def select_openings(payload, count):
    """从冻结集合里均匀取 ``count`` 个开局。

    40 对时就是全部 40 个；样本更小时也不会只落在第一层（2 半回合）上，而是
    按等距抽样覆盖各层与各风格，且选择完全由集合顺序决定、可复现。
    """
    records = payload["openings"]
    rounds, tail = divmod(count, len(records))
    selected = records * rounds
    if tail == 0:
        return selected
    if rounds:
        return selected + select_openings(payload, tail)
    if count <= 1:
        return records[:1]
    step = (len(records) - 1) / (count - 1)
    return [records[round(index * step)] for index in range(count)]


def make_schedule(args, opening_set=None):
    if args.single:
        slot = {"attacker": args.single[0], "defender": args.single[1], "seed": args.seed}
        if opening_set is not None:
            record = select_openings(opening_set["payload"], 1)[0]
            opening_id = record["opening_id"]
            slot.update({
                "opening_id": opening_id, "opening_seed": record.get("opening_seed"),
                "attacker_bot_seed": bot_seed(slot["attacker"], opening_id, args.seed),
                "defender_bot_seed": bot_seed(slot["defender"], opening_id, args.seed),
            })
        return [slot]
    if opening_set is None:
        return [{"attacker": first, "defender": second, "seed": seed}
                for attacker, defender in combinations(args.versions, 2)
                for seed in range(args.seed, args.seed + args.pairs)
                for first, second in ((attacker, defender), (defender, attacker))]
    schedule = []
    records = select_openings(opening_set["payload"], args.pairs)
    for attacker, defender in combinations(args.versions, 2):
        for offset, record in enumerate(records):
            opening_id = record["opening_id"]
            seed = args.seed + offset
            schedule.append({
                "attacker": attacker, "defender": defender, "seed": seed,
                "opening_id": opening_id, "opening_seed": record.get("opening_seed"),
                "attacker_bot_seed": bot_seed(attacker, opening_id, seed),
                "defender_bot_seed": bot_seed(defender, opening_id, seed),
            })
            schedule.append({
                "attacker": defender, "defender": attacker, "seed": seed,
                "opening_id": opening_id, "opening_seed": record.get("opening_seed"),
                "attacker_bot_seed": bot_seed(defender, opening_id, seed),
                "defender_bot_seed": bot_seed(attacker, opening_id, seed),
            })
    return schedule


# ---------------------------------------------------------------------------
# 执行
# ---------------------------------------------------------------------------

def play_slot(payload):
    """子进程入口：打一局（含可选开局）并写入 run 记录。"""
    play_game(payload["attacker"], payload["defender"], payload["seed"], payload["batch_id"],
              payload["run_id"], opening=payload.get("opening"),
              attacker_seed=payload.get("attacker_bot_seed"),
              defender_seed=payload.get("defender_bot_seed"))
    return 0


def opening_record_map(task):
    return {record["opening_id"]: record
            for record in (task.get("opening_set") or {}).get("openings") or []}


def slot_payload(task, run_id, game, openings_by_id):
    opening_id = game.get("opening_id") or "standard"
    record = openings_by_id.get(opening_id) or {"opening_id": opening_id, "moves": []}
    return {
        "attacker": game["attacker"], "defender": game["defender"],
        "seed": game["seed"], "batch_id": task["id"], "run_id": run_id,
        "attacker_bot_seed": game.get("attacker_bot_seed"),
        "defender_bot_seed": game.get("defender_bot_seed"),
        "opening": {"opening_id": opening_id,
                    "plies": len(record.get("moves") or []),
                    "moves": record.get("moves") or [],
                    "opening_seed": record.get("opening_seed"),
                    "d4_canonical_hash": record.get("d4_canonical_hash")},
    }


def write_error_record(task, run_id, game, reason, detail):
    hashes = task.get("version_hashes") or {}
    try:
        save_json(RUNS_DIR / f"{run_id}.json", {
            "schema_version": 1, "experiment_id": run_id, "date": current_time(),
            "source": "arena", "batch_id": task["id"], "seed": game["seed"],
            "result": "error", "end_reason": reason, "exception": detail or reason,
            "players": {side: game[side] for side in ("attacker", "defender")},
            "version_hashes": {side: hashes.get(game[side], "")
                               for side in ("attacker", "defender")},
            "opening_id": game.get("opening_id") or "standard",
            "opening_plies": 0, "moves": [], "plies": 0,
            "timeout": reason == "worker_timeout", "illegal_move": False,
        })
    except OSError:
        pass


def run_slot(task, run_id, game, openings_by_id):
    payload = slot_payload(task, run_id, game, openings_by_id)
    command = [sys.executable, "-B", str(Path(__file__).resolve()),
               "--play-slot", json.dumps(payload, ensure_ascii=False)]
    try:
        subprocess.run(command, check=True, timeout=WORKER_TIMEOUT_SECONDS,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, OSError) as error:
        timed_out = isinstance(error, subprocess.TimeoutExpired)
        detail = str(error) if timed_out else (getattr(error, "stderr", "") or str(error))
        write_error_record(task, run_id, game,
                           "worker_timeout" if timed_out else "worker_error", detail)
    run_path = RUNS_DIR / f"{run_id}.json"
    if not run_path.is_file():
        write_error_record(task, run_id, game, "worker_error",
                           "子进程结束但没有写出 run 记录")
    return run_id


def refresh_results(task):
    by_run = {}
    for index, _game in enumerate(task["schedule"], 1):
        run_id = f"{task['id']}-{index:05}"
        run_path = RUNS_DIR / f"{run_id}.json"
        if not run_path.is_file():
            continue
        try:
            info = run_path.stat()
            by_run[run_id] = read_summary(run_path, info.st_mtime_ns, info.st_size)
        except (OSError, ValueError, TypeError):
            continue
    task["results_by_run"] = by_run
    task["results"] = [by_run[key] for key in sorted(by_run)]
    task["completed_games"] = len(by_run)
    return task


def verify_versions(task):
    """开跑前确认版本源码没有变；变更过的批次必须显式重建。"""
    hashes = task.get("version_hashes") or {}
    current = {}
    for game in task["schedule"]:
        for side in ("attacker", "defender"):
            version = game[side]
            if version not in current:
                current[version] = resolve_version(version)["sha256"]
            expected = hashes.get(version)
            if expected and current[version] != expected:
                raise SystemExit(
                    "版本 %s 的源码已变化（批次记录 %s…，当前 %s…）；请用新批次 ID 重跑。"
                    % (version, expected[:12], current[version][:12]))


def verify_opening_set(task, opening_set):
    frozen = (task.get("opening_set") or {}).get("sha256")
    if opening_set is None or not frozen:
        return
    if opening_set["sha256"] != frozen:
        raise SystemExit("开局库 %s 已变化（批次记录 %s…，当前 %s…）；冻结集合不允许中途替换。"
                         % (opening_set["path"], frozen[:12], opening_set["sha256"][:12]))


def execute_opening_batch(task, path, opening_set, workers):
    """并行跑完所有缺少 run 记录的槽位；每局一个独立解释器。"""
    if opening_set is not None:
        # 冻结的开局集不允许在批次中途被替换。
        verify_opening_set(task, opening_set)
    openings_by_id = opening_record_map(task)
    pending = []
    for index, game in enumerate(task["schedule"], 1):
        run_id = f"{task['id']}-{index:05}"
        if not (RUNS_DIR / f"{run_id}.json").is_file():
            pending.append((run_id, game))
    if not pending:
        return task
    worker_count = max(1, min(MAX_WORKERS, workers, len(pending)))
    cursor = [0]
    cursor_lock = threading.Lock()
    save_lock = threading.Lock()

    def take():
        with cursor_lock:
            if cursor[0] >= len(pending):
                return None
            cursor[0] += 1
            return pending[cursor[0] - 1]

    def worker():
        while True:
            item = take()
            if item is None:
                return
            run_slot(task, item[0], item[1], openings_by_id)
            with save_lock:
                refresh_results(task)
                save_json(path, task)

    threads = [threading.Thread(target=worker, name="arena-{}".format(index), daemon=True)
               for index in range(min(worker_count, len(pending)))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    refresh_results(task)
    return task


# ---------------------------------------------------------------------------
# 批次构建
# ---------------------------------------------------------------------------

def build_task(args, schedule, opening_set):
    version_ids = {game[side] for game in schedule for side in ("attacker", "defender")}
    workers = max(1, min(MAX_WORKERS, args.workers))
    task = {
        "id": args.batch_id, "created_at": current_time(), "schedule": schedule,
        "status": "queued", "results": [], "results_by_run": {},
        "completed_games": 0, "total_games": len(schedule),
        "version_hashes": {version: resolve_version(version)["sha256"]
                           for version in sorted(version_ids)},
    }
    if opening_set is None:
        # 标准开局批次交给观察面板调度器，批次结构保持原样（包括不写 workers，
        # 让 server 继续按 CPU 数自动决定并行度）。
        task["opening_id"] = "standard"
    else:
        task["workers"] = {
            "requested": workers, "effective": max(1, min(workers, len(schedule))),
            "auto": False, "limit": MAX_WORKERS,
            "cpu_count": os.cpu_count() or 1, "reserved_cpus": 1,
        }
        payload = opening_set["payload"]
        task["opening_set"] = {
            "path": opening_set["path"],
            "sha256": opening_set["sha256"],
            "count": len(payload["openings"]),
            "frozen": bool(payload.get("frozen", True)),
            "openings": [
                {"opening_id": record["opening_id"],
                 "plies": record.get("plies", len(record.get("moves") or [])),
                 "opening_seed": record.get("opening_seed"),
                 "d4_canonical_hash": record.get("d4_canonical_hash"),
                 "moves": record.get("moves") or []}
                for record in payload["openings"]
            ],
        }
    return task


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_opening_path(path):
    """允许 ``--opening-set openings.json`` 在仓库根目录写短名。"""
    path = Path(path)
    if path.is_file():
        return path
    candidate = PROJECT_ROOT / "experiments" / path.name
    return candidate if candidate.is_file() else path


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("batch_id", nargs="?", help="Unique identifier starting with batch-")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--versions", nargs="+", metavar="VERSION", help="Each pair plays both roles")
    mode.add_argument("--single", nargs=2, metavar=("ATTACKER", "DEFENDER"))
    mode.add_argument("--summary", action="store_true", help="Read results without running games")
    parser.add_argument("--seed", type=int, default=42000)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--opening-set", type=Path, metavar="FILE",
                        help="冻结开局库（openings.json）；每个 seed 用一个开局")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help="并行进程数 1..8；公允计时复核用 1 或 2")
    parser.add_argument("--play-slot", metavar="JSON", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.play_slot:
        return play_slot(json.loads(args.play_slot))
    if not args.batch_id:
        parser.error("需要批次 ID")
    if not 1 <= args.workers <= MAX_WORKERS:
        parser.error("--workers 必须在 1..%d 之间" % MAX_WORKERS)
    path = batch_path(args.batch_id)

    if args.summary:
        try:
            task = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            parser.error("找不到批次 %s" % args.batch_id)
        print(json.dumps(summarize(task), indent=2))
        return 0

    opening_set = None
    if args.opening_set is not None:
        args.opening_set = resolve_opening_path(args.opening_set)
        try:
            payload = opening_book.load_openings(args.opening_set)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        problems = opening_book.verify_openings(payload)
        if problems:
            parser.error("开局库校验失败：" + "；".join(problems[:3]))
        opening_set = {"path": str(Path(args.opening_set).resolve()),
                       "sha256": file_sha256(args.opening_set), "payload": payload}

    if args.versions and (len(set(args.versions)) != len(args.versions) or len(args.versions) < 2):
        parser.error("--versions requires at least two distinct version IDs")
    if args.single and args.single[0] == args.single[1]:
        parser.error("--single requires distinct version IDs for the two roles")
    if args.pairs < 1 or args.seed < 0:
        parser.error("--pairs must be positive and --seed must be nonnegative")
    schedule = make_schedule(args, opening_set) if args.versions or args.single else None
    if path.exists():
        task = json.loads(path.read_text(encoding="utf-8"))
        if schedule is not None and schedule != task["schedule"]:
            parser.error("This batch ID already has a different schedule")
        if task.get("status") == "running":
            parser.error("Use the observer recovery flow to resume an interrupted running batch")
        verify_opening_set(task, opening_set)
    elif schedule is not None:
        task = build_task(args, schedule, opening_set)
        save_json(path, task)
    else:
        parser.error("A new batch needs --versions or --single")
    if task["status"] != "completed":
        if opening_set is None and "opening_set" not in task:
            TASKS[args.batch_id] = task
            execute_batch(args.batch_id)
            task = TASKS.get(args.batch_id, task)
        else:
            verify_versions(task)
            task["status"] = "running"
            save_json(path, task)
            execute_opening_batch(task, path, opening_set, args.workers)
            task["status"] = "completed" if task["completed_games"] >= task["total_games"] else "cancelled"
            if task["status"] != "completed":
                task["error"] = "Only {} of {} games were recorded.".format(
                    task["completed_games"], task["total_games"])
            task["finished_at"] = current_time()
            save_json(path, task)
    print(json.dumps(summarize(task), indent=2))
    if task["status"] != "completed" or any(
            run.get("result") == "error" for run in task.get("results") or []):
        raise SystemExit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
