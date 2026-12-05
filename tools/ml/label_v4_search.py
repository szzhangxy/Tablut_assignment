"""用冻结 V4 给真实棋谱做固定深度的精确候选标注（Python 3.12 标准库）。

输入是观察面板写下的真实棋谱（``data/runs/*.json``）：每份记录带 ``boards``
（首帧是**开局前的初始盘面**，之后每走一手追加一帧）与 ``moves``。本脚本：

1. **从 boards 重放**每份棋谱：逐手用冻结 V4 引擎的 ``make`` 走一遍，核对比分帧
   是否一致，并用引擎自己的 Zobrist 重建"当前行动方 + 历史键集合"——也就是
   ``Player.load_opening_history`` 所建立的同一套重复局面上下文（首局面含初始）。
   重放不合法 / 帧不一致的记录整份丢弃并计数。
2. **过滤故障与终局**：超时、非法步、异常、``result == "error"``、执行器故障的
   记录直接跳过；逐帧检查终局条件（王到边 / 无王 / 攻方少于两个 / 无合法步），
   终局帧之后不再产出样本。
3. **固定深度精确标注**：对每个局面用冻结 V4（``AlphaBetaSearch``，分阶段排序，
   阶段评价关闭，PVS 关闭——即冻结候选的配置）搜到指定深度。第一根候选天然是
   full-window 的 ``EXACT``；其余候选里，只有分差在 ``--band`` 内、且被窗口
   ``(best - band - 1, +INF)`` 的**严格有界复搜**证成 ``EXACT`` 的才写进标签。
   复搜超时或失败 low 的候选直接丢掉——绝不把 ``UPPER`` 写成 ``EXACT``。
4. 产出 ``train_ordering.py`` 直接可读的 JSON：每份源棋谱一个
   ``*.labels.json``，顶层字段与 run 记录同形（``players`` / ``opening`` /
   ``opening_id`` / ``decisions``），``decisions`` 里每条都有 ``board``、
   ``side``、``completed_depth`` 与带 ``depth``/``bound`` 的 ``candidates``，
   所以 ``tools/ml/train_ordering.py --runs "data/v4-labels/*.labels.json"``
   不需要任何改动。

分组与切分：每份样本带上源记录的 ``opening.d4_canonical_hash``（缺省退化为
``opening_id``）。``--exclude-openings`` 可以传入一份独立评测用的开局库（或一组
``d4_canonical_hash`` / ``opening_id``），这些组的局面一律不标注，保证训练不会
跨到独立评测开局上。

用法::

    py -3.12 -B tools/ml/label_v4_search.py \
        --runs "data/runs/batch-v4-final-*.json" --depth 4 --seconds 4 \
        --workers 4 --out data/v4-labels
    py -3.12 -B tools/ml/label_v4_search.py --runs "data/runs/*.json" \
        --exclude-openings experiments/openings.json --max-samples 400

训练仍在 Python 3.9 + CUDA（``tools/ml/train_ordering.py``），本脚本只做标注。

退出码：0 有产出；2 没有产出（样本不足 / 全部被过滤）；1 参数或环境错误。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import glob as glob_module
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback


SCHEMA_VERSION = 1
ROOT = Path(__file__).resolve().parents[2]
FROZEN_REL = Path("bots/versions/zdh-v4-search/TeamXX.py")
FROZEN = ROOT / FROZEN_REL
DEFAULT_OUT = ROOT / "data" / "v4-labels"
BOARD_SIZE = 9
FAULT_END_REASONS = ("worker_error", "worker_timeout")

_ENGINE_CACHE = {}


def bump(stats, key, amount=1):
    """Increment a counter that may not exist yet (partial dicts are allowed)."""
    stats[key] = stats.get(key, 0) + amount


# ---------------------------------------------------------------------------
# 冻结引擎加载
# ---------------------------------------------------------------------------

def load_frozen(path=FROZEN):
    """Import the frozen V4 module by path (stdlib only; no torch, no numpy)."""
    path = Path(path).resolve()
    key = str(path)
    cached = _ENGINE_CACHE.get(key)
    if cached is not None:
        return cached
    if not path.is_file():
        raise FileNotFoundError("找不到冻结 V4 源码：%s" % path)
    spec = importlib.util.spec_from_file_location("frozen_v4_label_%d" % len(_ENGINE_CACHE), path)
    if spec is None or spec.loader is None:
        raise RuntimeError("无法导入冻结 V4：%s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("Engine", "TranspositionTable", "AlphaBetaSearch", "SearchTimeout",
                 "decode_board", "INF"):
        if not hasattr(module, name):
            raise RuntimeError("冻结 V4 缺少 %s" % name)
    _ENGINE_CACHE[key] = module
    return module


def engine_identity(module):
    """(version id, source sha256) recorded into every label file."""
    version = getattr(module, "VERSION_ID", "unknown")
    path = Path(getattr(module, "__file__", ""))
    digest = ""
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        pass
    return version, digest


# ---------------------------------------------------------------------------
# 棋谱解析：重放 + 历史重建
# ---------------------------------------------------------------------------

def flat_move(value):
    """``[[r, c], [r, c]]`` / ``[sr, sc, er, ec]`` -> ``(sr, sc, er, ec)`` or None."""
    if not isinstance(value, (list, tuple)):
        return None
    if len(value) == 4 and all(type(item) is int for item in value):
        return (value[0], value[1], value[2], value[3])
    if len(value) == 2 and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in value):
        if all(type(item) is int for point in value for item in point):
            return (value[0][0], value[0][1], value[1][0], value[1][1])
    return None


def record_group(payload):
    opening = payload.get("opening") or {}
    if isinstance(opening, dict):
        group = opening.get("d4_canonical_hash") or opening.get("id")
        if group:
            return str(group)
    return str(payload.get("opening_id") or "standard")


def is_faulty(payload):
    """True for any record that must not be used as a label source."""
    if not isinstance(payload, dict):
        return True
    if payload.get("timeout") or payload.get("illegal_move"):
        return True
    if payload.get("exception"):
        return True
    if payload.get("result") == "error":
        return True
    if payload.get("end_reason") in FAULT_END_REASONS:
        return True
    if payload.get("fault_category") not in (None, "clean"):
        return True
    return False


def replay_record(payload, module, stats):
    """Replay one record; return ``[(rows, side, history_keys, ply), ...]``.

    ``boards[0]`` is the position before the first move (the standard start for
    an opening-bearing record), ``boards[k]`` is after ``k`` moves.  Keys are the
    engine's own Zobrist, so the repetition context matches what the bot itself
    reconstructed from the same prefix.
    """
    boards = payload.get("boards")
    moves = payload.get("moves")
    if not isinstance(boards, list) or not isinstance(moves, list) or not boards:
        bump(stats, "bad_boards")
        return []
    if len(boards) != len(moves) + 1:
        bump(stats, "bad_boards")
        return []
    try:
        codes = module.decode_board(boards[0])
    except (KeyError, IndexError, TypeError, ValueError):
        bump(stats, "bad_boards")
        return []
    engine = module.Engine(codes)
    keys = [engine.key(True)]                     # ply 0, attacker to move
    positions = []
    broken = False
    for index, step in enumerate(moves):
        side = index % 2 == 0
        move = flat_move(step.get("move") if isinstance(step, dict) else step)
        if move is None:
            bump(stats, "bad_moves")
            broken = True
            break
        start, target = move[0] * BOARD_SIZE + move[1], move[2] * BOARD_SIZE + move[3]
        engine.make((start, target))
        try:
            expected = module.decode_board(boards[index + 1])
        except (KeyError, IndexError, TypeError, ValueError):
            bump(stats, "bad_boards")
            broken = True
            break
        if bytes(engine.board) != bytes(expected):
            bump(stats, "mismatched_frames")
            broken = True
            break
        keys.append(engine.key(not side))
        positions.append((boards[index], side, frozenset(keys[:index + 1]), index))
    if broken:
        # A record whose frames do not replay is not trustworthy at all: a label
        # taken from its earlier plies would silently describe a different game.
        bump(stats, "replay_rejected")
        return []
    if not positions:
        bump(stats, "no_positions")
    # The final board is where the game ended; never label it.
    return positions


def position_is_playable(module, engine, side):
    """Not decided, and the side to move has a legal move (referee order)."""
    if engine.quick_result() is not None:
        return False
    return bool(engine.has_any_move(side))


# ---------------------------------------------------------------------------
# 固定深度精确标注
# ---------------------------------------------------------------------------

def label_position(module, rows, side, history_keys, depth, seconds, band, stats):
    """Label one position; returns ``(decision, reason)`` with ``decision`` or ``None``."""
    engine = module.Engine(module.decode_board(rows), eval_attacker=False, eval_defender=False)
    if not position_is_playable(module, engine, side):
        bump(stats, "terminal_positions")
        return None, "terminal"
    moves = engine.gen_moves(side)
    if len(moves) < 2:
        bump(stats, "single_move")
        return None, "single_move"

    deadline = time.perf_counter() + float(seconds)
    table = module.TranspositionTable()
    table.new_search()
    search = module.AlphaBetaSearch(engine, deadline, table, use_picker=True, use_pvs=False)
    started = time.perf_counter()
    try:
        _best, best_score, depth_done, scored = search.run(
            side, history_keys, int(depth), deadline, deadline)
    except module.SearchTimeout:
        bump(stats, "incomplete")
        return None, "incomplete"
    elapsed = time.perf_counter() - started
    if depth_done != int(depth) or best_score is None:
        bump(stats, "incomplete")
        return None, "incomplete"

    exact = {}
    probes = []
    legal = set(moves)
    for value, move, bound, candidate_depth in scored:
        if candidate_depth != depth_done or move not in legal:
            continue
        if value < best_score - int(band):
            continue
        if bound == "EXACT":
            exact[move] = int(value)
            continue
        if bound != "UPPER":
            continue                                 # a LOWER root label is unreachable here
        if time.perf_counter() >= deadline:
            probes.append({"move": _flat(move), "window": None, "value": None,
                           "bound": "timeout"})
            break
        alpha = int(best_score) - int(band) - 1
        beta = module.INF
        try:
            new_value, new_bound = search.research_root_move(
                move, depth_done, alpha, beta, deadline)
        except module.SearchTimeout:
            probes.append({"move": _flat(move), "window": [alpha, beta], "value": None,
                           "bound": "timeout"})
            break
        probes.append({"move": _flat(move), "window": [alpha, beta],
                       "value": int(new_value), "bound": new_bound})
        # EXACT from research_root_move means the window proved alpha < value < beta.
        if new_bound == "EXACT" and alpha < new_value < beta:
            exact[move] = int(new_value)

    bump(stats, "exact_candidates", len(exact))
    if len(exact) < 2:
        bump(stats, "no_signal")
        return None, "no_signal"
    ordered = sorted(exact.items(), key=lambda item: (-item[1], item[0]))
    decision = {
        "completed_depth": int(depth_done),
        "side": "attacker" if side else "defender",
        "board": [str(row) for row in rows],
        "candidates": [
            {"move": _flat(move), "score": int(score), "bound": "EXACT",
             "depth": int(depth_done)}
            for move, score in ordered],
        "root_sampling": {"applied": False, "reason": "label_v4_search",
                          "researched": probes},
        "nodes": int(search.nodes),
        "budget_seconds": float(seconds),
        "search_seconds": round(elapsed, 6),
    }
    stats["labeled_positions"] = stats.get("labeled_positions", 0) + 1
    return decision, "ok"


def _flat(move):
    return [move[0] // BOARD_SIZE, move[0] % BOARD_SIZE,
            move[1] // BOARD_SIZE, move[1] % BOARD_SIZE]


# ---------------------------------------------------------------------------
# 单文件任务（进程池入口）
# ---------------------------------------------------------------------------

def label_file(job):
    """Label every usable position of one record; returns a JSON-able report."""
    path = Path(job["path"])
    stats = {
        "positions": 0, "labeled_positions": 0, "terminal_positions": 0,
        "single_move": 0, "no_signal": 0, "incomplete": 0, "excluded": 0,
        "bad_boards": 0, "bad_moves": 0, "mismatched_frames": 0,
        "replay_rejected": 0, "no_positions": 0, "exact_candidates": 0,
    }
    report = {"path": str(path), "ok": False, "reason": None, "decisions": [],
              "stats": stats, "group": None, "source": None}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        report["reason"] = "unreadable"
        return report
    if is_faulty(payload):
        report["reason"] = "faulty_record"
        return report
    module = load_frozen(job["engine"])
    group = record_group(payload)
    report["group"] = group
    report["source"] = {key: payload.get(key) for key in
                        ("players", "version_hashes", "opening", "seed",
                         "result", "end_reason")}
    if group in set(job["excluded_groups"]):
        report["reason"] = "excluded_group"
        bump(stats, "excluded")
        return report

    positions = replay_record(payload, module, stats)
    stats["positions"] = len(positions)
    if not positions:
        report["reason"] = "unusable_record"
        return report
    limit = int(job["max_positions"])
    selected_positions = positions[:limit] if limit > 0 else positions
    for rows, side, history_keys, _ply in selected_positions:
        decision, reason = label_position(
            module, rows, side, history_keys, job["depth"], job["seconds"],
            job["band"], stats)
        if decision is None:
            if reason == "terminal":
                break                                # the rest of the game is unreachable
            continue
        report["decisions"].append(decision)
    report["ok"] = bool(report["decisions"])
    report["reason"] = "ok" if report["ok"] else "no_labels"
    return report


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------

def exclusion_set(payload):
    """Groups to keep out of training: d4 hashes *and* opening ids."""
    groups = set()
    records = payload.get("openings") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        return groups
    for record in records:
        if isinstance(record, dict):
            for key in ("d4_canonical_hash", "opening_id", "id"):
                value = record.get(key)
                if value:
                    groups.add(str(value))
        elif isinstance(record, str):
            groups.add(record)
    return groups


def write_label_file(report, out_dir, tool_meta, depth):
    source = report["source"]
    path = Path(report["path"])
    # Deterministic and collision-free: two records with the same file name in
    # different batches must not overwrite each other's labels.
    suffix = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:8]
    name = "%s-%s.labels.json" % (path.stem, suffix)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "source": "label_v4_search",
        "experiment_id": path.stem + "-labels",
        "labeled_from": str(path),
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "players": source.get("players"),
        "version_hashes": source.get("version_hashes"),
        "opening": source.get("opening"),
        "opening_id": report["group"],
        "seed": source.get("seed"),
        "result": source.get("result"),
        "end_reason": source.get("end_reason"),
        "timeout": False,
        "illegal_move": False,
        "exception": "",
        "decisions": report["decisions"],
        "label_meta": {
            "tool": "tools/ml/label_v4_search.py",
            "engine_version": tool_meta["version"],
            "engine_sha256": tool_meta["sha256"],
            "depth": int(depth),
            "positions_labeled": len(report["decisions"]),
            "contract": "train_ordering.py reads candidates[].depth/bound and "
                        "root_sampling.researched[] only",
        },
    }
    target = Path(out_dir) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------

def collect_files(patterns):
    """Expand file paths and shell-style globs deterministically."""
    files = []
    for pattern in patterns:
        candidate = Path(pattern)
        if candidate.is_file():
            files.append(candidate)
            continue
        files.extend(Path(match) for match in sorted(glob_module.glob(pattern, recursive=True)))
    seen = set()
    unique = []
    for path in files:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True,
                        help="棋谱文件或 glob（如 data/runs/*.json）")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="输出目录（每份源棋谱一个 *.labels.json）")
    parser.add_argument("--depth", type=int, default=4, help="固定标注深度（>=2）")
    parser.add_argument("--seconds", type=float, default=4.0,
                        help="每个局面的搜索时限（秒）；搜不到该深度就跳过并计数")
    parser.add_argument("--band", type=int, default=120,
                        help="只给最优分差在此范围内的候选做有界复搜")
    parser.add_argument("--max-positions", type=int, default=8,
                        help="每份棋谱最多标注几个局面（0 = 全部）")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="全局最多产出几条决策（0 = 不限）")
    parser.add_argument("--workers", type=int, default=1,
                        help="并行进程数（每个进程独立加载冻结 V4）")
    parser.add_argument("--exclude-openings", type=Path,
                        help="独立评测开局库或组名单 JSON：这些组的局面不标注")
    parser.add_argument("--engine", type=Path, default=FROZEN,
                        help="冻结 V4 源码路径")
    parser.add_argument("--summary", type=Path,
                        help="汇总 JSON 路径（默认 <out>/_label_summary.json）")
    parser.add_argument("--dry-run", action="store_true", help="只列文件，不标注")
    args = parser.parse_args(argv)

    if args.depth < 2:
        parser.error("--depth 至少为 2（更浅的层没有排序信号）")
    if args.seconds <= 0:
        parser.error("--seconds 必须为正")
    if args.band < 0:
        parser.error("--band 不能为负")
    if args.workers < 1:
        parser.error("--workers 至少为 1")

    files = collect_files(args.runs)
    if args.dry_run:
        print(json.dumps({"files": [str(path) for path in files]},
                         ensure_ascii=False, indent=2))
        return 0 if files else 2
    if not files:
        print(json.dumps({"ok": False, "reason": "no_files", "patterns": args.runs},
                         ensure_ascii=False), file=sys.stderr)
        return 2

    excluded = set()
    if args.exclude_openings is not None:
        try:
            excluded = exclusion_set(json.loads(
                Path(args.exclude_openings).read_text(encoding="utf-8")))
        except (OSError, ValueError) as error:
            parser.error("无法读取 --exclude-openings：%s" % error)

    module = load_frozen(args.engine)
    version, digest = engine_identity(module)
    tool_meta = {"version": version, "sha256": digest}
    jobs = [{
        "path": str(path), "engine": str(Path(args.engine).resolve()),
        "depth": args.depth, "seconds": args.seconds, "band": args.band,
        "max_positions": args.max_positions, "excluded_groups": sorted(excluded),
    } for path in files]

    started = time.perf_counter()
    reports = []
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for report in pool.map(label_file, jobs, chunksize=1):
                reports.append(report)
    else:
        for job in jobs:
            reports.append(label_file(job))

    summary = {
        "schema_version": SCHEMA_VERSION,
        "ok": False,
        "engine": tool_meta,
        "depth": args.depth,
        "band": args.band,
        "excluded_groups": len(excluded),
        "files_requested": len(files),
        "files_used": 0,
        "files_skipped": 0,
        "decisions": 0,
        "error_records": [],
        "skip_reasons": {},
        "outputs": [],
        "counts": {},
        "seconds": 0.0,
    }
    labels_written = 0
    for report in reports:
        for key, value in report["stats"].items():
            summary["counts"][key] = summary["counts"].get(key, 0) + value
        if not report["ok"]:
            summary["files_skipped"] += 1
            reason = report["reason"] or "unknown"
            summary["skip_reasons"][reason] = summary["skip_reasons"].get(reason, 0) + 1
            summary["error_records"].append(
                {"path": report["path"], "reason": reason})
            continue
        if args.max_samples and labels_written >= args.max_samples:
            summary["skip_reasons"]["sample_limit"] = \
                summary["skip_reasons"].get("sample_limit", 0) + 1
            summary["error_records"].append(
                {"path": report["path"], "reason": "sample_limit"})
            continue
        if args.max_samples:
            keep = args.max_samples - labels_written
            report["decisions"] = report["decisions"][:keep]
        target = write_label_file(report, args.out, tool_meta, args.depth)
        labels_written += len(report["decisions"])
        summary["files_used"] += 1
        summary["decisions"] += len(report["decisions"])
        summary["outputs"].append(str(target))

    summary["seconds"] = round(time.perf_counter() - started, 3)
    summary["ok"] = summary["decisions"] > 0
    summary_path = args.summary or (Path(args.out) / "_label_summary.json")
    try:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8")
    except OSError as error:
        print("汇总写盘失败：%s" % error, file=sys.stderr)

    if not summary["ok"]:
        summary["reason"] = "no_labels"
        print(json.dumps(summary, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("下一步（3.9 + CUDA）：py -3.9 tools/ml/train_ordering.py --runs \"%s/*.labels.json\" "
          "--depth %d --out bots/versions/zdh-v4-ml/teamxx_weights.json"
          % (args.out, args.depth), file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(1)
    except Exception:                       # noqa: BLE001 - keep the failure visible
        traceback.print_exc()
        raise SystemExit(1)
