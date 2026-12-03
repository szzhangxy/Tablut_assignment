"""批次统计、完整性与赛程校验。

用法示例：

    py -3.12 -B experiments/analyze.py batch-2026-... --format markdown
    py -3.12 -B experiments/analyze.py batch-a batch-b --strict
    py -3.12 -B experiments/analyze.py batch-a --check-only --format json
    py -3.12 -B experiments/analyze.py data/batches/batch-a.json --export-csv out.csv

只使用 Python 3.12 标准库。读取与校验逻辑也供 experiments/timer.py 复用。
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import random
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_PROTOCOL_PATH = PROJECT_ROOT / "experiments" / "protocol.json"

SIDES = ("attacker", "defender")
WINNER_FOR_RESULT = {
    "attacker_win": "attacker",
    "defender_win": "defender",
    "draw": None,
}
WORKER_REASONS = {"worker_error", "worker_timeout"}
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

DEFAULT_PROTOCOL = {
    "per_player_time_budget_seconds": 60.0,
    "default_opening_id": "standard",
    "default_repetitions_per_role_assignment": 20,
    "default_seed_start": 42000,
    "results": {"win_points": 2, "draw_points": 1, "loss_points": 0},
}


class DataError(Exception):
    """输入文件缺失、无法解析或不是支持的记录类型。"""


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def make_issue(code: str, message: str, severity: str = "error", **context) -> dict:
    item = {"code": code, "message": message, "severity": severity}
    for key, value in context.items():
        if value is not None:
            item[key] = value
    return item


def load_protocol(path: Path | str | None = None) -> dict:
    config = dict(DEFAULT_PROTOCOL)
    try:
        data = json.loads(Path(path or DEFAULT_PROTOCOL_PATH).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return config
    if not isinstance(data, dict):
        return config
    for key in (
        "per_player_time_budget_seconds",
        "default_opening_id",
        "default_repetitions_per_role_assignment",
        "default_seed_start",
        "results",
    ):
        if key in data:
            config[key] = data[key]
    if not isinstance(config.get("default_opening_id"), str):
        config["default_opening_id"] = "standard"
    return config


def read_json(path: Path | str) -> object:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DataError(f"无法读取 {path}: {exc}") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise DataError(f"JSON 解析失败 {path}: {exc.msg}（第 {exc.lineno} 行）") from exc


def as_int(value) -> int | None:
    return value if type(value) is int else None


def numeric(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _flatten_move(value) -> list[int] | None:
    if not isinstance(value, (list, tuple)):
        return None
    if len(value) == 4 and all(type(item) is int for item in value):
        return list(value)
    if (
        len(value) == 2
        and all(isinstance(point, (list, tuple)) and len(point) == 2 for point in value)
        and all(type(number) is int for point in value for number in point)
    ):
        return [value[0][0], value[0][1], value[1][0], value[1][1]]
    return None


def move_alignment_issues(data: dict) -> list[str]:
    """轻量检查 moves/decisions 是否指向同一步，供计时器提示不相符棋谱。"""
    issues: list[str] = []
    moves = data.get("moves")
    decisions = data.get("decisions")
    if isinstance(moves, list) and type(data.get("plies")) is int and data["plies"] != len(moves):
        issues.append(f"plies={data['plies']} 与 moves 长度 {len(moves)} 不一致")
    if not isinstance(moves, list) or not isinstance(decisions, list):
        return issues
    for decision in decisions:
        if not isinstance(decision, dict):
            continue
        ply = as_int(decision.get("ply"))
        chosen = _flatten_move(decision.get("chosen_move"))
        if ply is None or chosen is None:
            continue
        if not 1 <= ply <= len(moves):
            issues.append(f"决策步号 {ply} 超出 moves 范围 1..{len(moves)}")
            continue
        move = moves[ply - 1]
        if not isinstance(move, dict):
            continue
        actual = _flatten_move(move.get("move"))
        if decision.get("side") is not None and move.get("side") is not None:
            if decision.get("side") != move.get("side"):
                issues.append(f"第 {ply} 步决策执棋方与 moves 不符")
        if actual is not None and chosen != actual:
            issues.append(f"第 {ply} 步决策走法与 moves 不符")
    return issues


def percentile(values, percent: float) -> float | None:
    """线性插值分位数，位置为 (n - 1) * p / 100。"""
    numbers = sorted(float(value) for value in values)
    if not numbers:
        return None
    if len(numbers) == 1:
        return numbers[0]
    position = (len(numbers) - 1) * percent / 100.0
    lower = int(math.floor(position))
    upper = min(lower + 1, len(numbers) - 1)
    fraction = position - lower
    return numbers[lower] + (numbers[upper] - numbers[lower]) * fraction


def summary_stats(values) -> dict:
    numbers = [float(value) for value in values if value is not None]
    if not numbers:
        return {"n": 0}
    return {
        "n": len(numbers),
        "mean": sum(numbers) / len(numbers),
        "median": percentile(numbers, 50),
        "p50": percentile(numbers, 50),
        "p95": percentile(numbers, 95),
        "p99": percentile(numbers, 99),
        "max": max(numbers),
        "min": min(numbers),
    }


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> dict | None:
    """二项比例的 Wilson 95% 区间；不用于得分率（含 0.5 分和局）。"""
    if total <= 0:
        return None
    successes = max(0, min(int(successes), int(total)))
    total = int(total)
    phat = successes / total
    denominator = 1.0 + z * z / total
    centre = (phat + z * z / (2.0 * total)) / denominator
    margin = z * math.sqrt((phat * (1.0 - phat) + z * z / (4.0 * total)) / total) / denominator
    return {
        "method": "wilson",
        "level": 0.95,
        "successes": successes,
        "n": total,
        "low": max(0.0, centre - margin),
        "high": min(1.0, centre + margin),
    }


def bootstrap_mean(values, seed: int = 0, resamples: int = 2000) -> dict:
    """固定种子的配对/分组 bootstrap 均值区间。样本单位由调用者决定。"""
    numbers = [float(value) for value in values]
    if not numbers:
        return {"n": 0, "mean": None, "low": None, "high": None, "resamples": resamples, "seed": seed}
    mean = sum(numbers) / len(numbers)
    result = {"n": len(numbers), "mean": mean, "low": None, "high": None, "resamples": resamples, "seed": seed}
    if resamples <= 0:
        result["note"] = "已关闭 bootstrap"
        return result
    if len(numbers) < 2:
        result["note"] = "样本少于 2，无法给出有意义的区间"
        return result
    generator = random.Random(seed)
    size = len(numbers)
    means = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(size):
            total += numbers[generator.randrange(size)]
        means.append(total / size)
    result["low"] = percentile(means, 2.5)
    result["high"] = percentile(means, 97.5)
    return result


def rate(numerator: int, denominator: int) -> dict:
    return {
        "numerator": int(numerator),
        "denominator": int(denominator),
        "rate": (numerator / denominator) if denominator else None,
    }


def _truthy_flag(value) -> bool:
    if value is True:
        return True
    if value in (1,):
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return False


# ---------------------------------------------------------------------------
# 输入定位与加载
# ---------------------------------------------------------------------------


def sniff_kind(data) -> str | None:
    if not isinstance(data, dict):
        return None
    if "schedule" in data or ("completed_games" in data and "total_games" in data):
        return "batch"
    if "players" in data or "moves" in data or "decisions" in data or "result" in data:
        return "run"
    return None


def resolve_target(target: str, data_root: Path) -> tuple[Path, str]:
    text = str(target)
    path = Path(text)
    if path.is_file():
        return path.resolve(), "path"
    if SAFE_ID_RE.match(text):
        batch_path = Path(data_root) / "batches" / f"{text}.json"
        if batch_path.is_file():
            return batch_path.resolve(), "batch"
        run_path = Path(data_root) / "runs" / f"{text}.json"
        if run_path.is_file():
            return run_path.resolve(), "run"
    raise DataError(
        f"找不到输入 {text!r}；可用批次 ID、run ID 或现有 JSON 路径。"
        f"已尝试 {Path(data_root) / 'batches'} 与 {Path(data_root) / 'runs'}。"
    )


def _new_run_entry(
    source: str,
    run_id: str,
    path: Path,
    batch_key: str | None = None,
    slot_index: int | None = None,
    slot: dict | None = None,
) -> dict:
    return {
        "source": source,
        "run_id": run_id,
        "path": path,
        "batch_key": batch_key,
        "slot_index": slot_index,
        "slot": slot,
        "data": None,
        "error": None,
        "error_detail": None,
    }


def _load_run_entry(entry: dict) -> None:
    path: Path = entry["path"]
    if not path.is_file():
        entry["error"] = "missing_file"
        entry["error_detail"] = f"缺少文件 {path}"
        return
    try:
        entry["data"] = read_json(path)
    except DataError as exc:
        entry["error"] = "bad_json"
        entry["error_detail"] = str(exc)


def _run_number_for_batch(path: Path, batch_key: str) -> str | None:
    """只认 <batch_key>-<至少五位数字>.json，避免共享前缀批次互相误认。"""
    prefix = f"{batch_key}-"
    stem = path.stem
    if not stem.startswith(prefix):
        return None
    suffix = stem[len(prefix):]
    if len(suffix) < 5 or not suffix.isdigit():
        return None
    return suffix


def _expand_batch(load: dict, path: Path, data: dict, data_root: Path) -> None:
    key = path.stem
    schedule = data.get("schedule")
    batch = {
        "batch_id": key,
        "path": str(path),
        "declared_id": data.get("id"),
        "data": data,
        "schedule": schedule if isinstance(schedule, list) else None,
        "schedule_games": len(schedule) if isinstance(schedule, list) else None,
        "status": data.get("status"),
        "completed_games": as_int(data.get("completed_games")),
        "total_games": as_int(data.get("total_games")),
        "issues": [],
    }

    def issue(code: str, message: str, severity: str = "error", **context) -> None:
        batch["issues"].append(make_issue(code, message, severity, batch_id=key, **context))

    if data.get("id") is not None and str(data.get("id")) != key:
        issue(
            "batch_id_mismatch",
            f"批次文件 {path.name} 的 id={data.get('id')!r} 与文件名不一致",
        )
    if data.get("status") != "completed":
        issue(
            "batch_not_completed",
            f"批次 status={data.get('status')!r}，只有 completed 批次才算完整",
        )
    if batch["total_games"] is None:
        issue("batch_counts_missing", "批次缺少整数 total_games", "error")
    if batch["completed_games"] is None:
        issue("batch_counts_missing", "批次缺少整数 completed_games", "error")
    if batch["total_games"] is not None and batch["completed_games"] is not None:
        if batch["completed_games"] < batch["total_games"]:
            issue(
                "batch_incomplete",
                f"批次只完成 {batch['completed_games']}/{batch['total_games']} 局",
            )
        elif batch["completed_games"] > batch["total_games"]:
            issue(
                "batch_counts_invalid",
                f"completed_games={batch['completed_games']} 大于 total_games={batch['total_games']}",
            )
    if (
        batch["total_games"] is not None
        and batch["schedule_games"] is not None
        and batch["total_games"] != batch["schedule_games"]
    ):
        issue(
            "batch_count_mismatch",
            f"total_games={batch['total_games']} 与赛程长度 {batch['schedule_games']} 不一致",
        )
    if not isinstance(schedule, list):
        issue("batch_missing_schedule", "批次缺少 schedule 列表，无法按有序赛程映射 runs", "error")

    if isinstance(schedule, list):
        seen_schedule: dict = {}
        for index, slot in enumerate(schedule):
            label = index + 1
            if not isinstance(slot, dict):
                issue("invalid_schedule_slot", f"赛程第 {label} 项不是对象", slot=label)
                slot = {}
            for side in SIDES:
                if not isinstance(slot.get(side), str) or not slot.get(side):
                    issue(
                        "invalid_schedule_slot",
                        f"赛程第 {label} 项缺少 {side} 版本 ID",
                        slot=label,
                    )
            if as_int(slot.get("seed")) is None:
                issue("invalid_schedule_seed", f"赛程第 {label} 项缺少整数 seed", slot=label)
            if slot.get("opening_id") is not None and not isinstance(slot.get("opening_id"), str):
                issue(
                    "invalid_schedule_opening",
                    f"赛程第 {label} 项的 opening_id 不是字符串",
                    "warning",
                    slot=label,
                )
            try:
                duplicate_key = (
                    slot.get("attacker"),
                    slot.get("defender"),
                    slot.get("seed"),
                    slot.get("opening_id"),
                )
                if duplicate_key in seen_schedule:
                    issue(
                        "duplicate_schedule",
                        f"赛程第 {label} 项与第 {seen_schedule[duplicate_key]} 项重复",
                        slot=label,
                    )
                else:
                    seen_schedule[duplicate_key] = label
            except TypeError:
                pass

            expected_run_id = f"{key}-{index + 1:05d}"
            run_path = Path(data_root) / "runs" / f"{expected_run_id}.json"
            entry = _new_run_entry(
                "batch",
                expected_run_id,
                run_path,
                batch_key=key,
                slot_index=index,
                slot=slot if isinstance(slot, dict) and slot else None,
            )
            _load_run_entry(entry)
            load["runs"].append(entry)

        expected_ids = {f"{key}-{index + 1:05d}" for index in range(len(schedule))}
        runs_dir = Path(data_root) / "runs"
        if runs_dir.is_dir():
            for extra in sorted(runs_dir.glob(f"{glob.escape(key)}-*.json")):
                if _run_number_for_batch(extra, key) is None:
                    continue
                if extra.stem not in expected_ids:
                    issue(
                        "unexpected_run",
                        f"批次目录存在赛程外的 run 文件 {extra.name}（未计入统计）",
                        "error",
                    )
    else:
        runs_dir = Path(data_root) / "runs"
        if runs_dir.is_dir():
            for run_path in sorted(runs_dir.glob(f"{glob.escape(key)}-*.json")):
                if _run_number_for_batch(run_path, key) is None:
                    continue
                entry = _new_run_entry("batch_scan", run_path.stem, run_path, batch_key=key)
                _load_run_entry(entry)
                load["runs"].append(entry)

    load["batches"].append(batch)


def load_inputs(targets, data_root: Path | str = DEFAULT_DATA_DIR) -> dict:
    """读取批次与 run；坏文件记录为问题而不中断其余输入。"""
    data_root = Path(data_root)
    load = {"targets": [], "batches": [], "runs": [], "issues": []}
    seen_batches: set[str] = set()
    seen_runs: set[str] = set()

    for target in targets:
        target_text = str(target)
        try:
            path, _hint = resolve_target(target_text, data_root)
        except DataError as exc:
            load["issues"].append(make_issue("input_not_found", str(exc), "error", target=target_text))
            load["targets"].append({"target": target_text, "path": None, "kind": None, "error": str(exc)})
            continue

        try:
            data = read_json(path)
        except DataError as exc:
            load["issues"].append(
                make_issue("input_bad_json", str(exc), "error", target=target_text, path=str(path))
            )
            load["targets"].append(
                {"target": target_text, "path": str(path), "kind": None, "error": str(exc)}
            )
            continue

        kind = sniff_kind(data)
        if kind is None:
            message = f"{path} 既不是批次也不是单局记录"
            load["issues"].append(
                make_issue("unsupported_json", message, "error", target=target_text, path=str(path))
            )
            load["targets"].append(
                {"target": target_text, "path": str(path), "kind": None, "error": message}
            )
            continue

        load["targets"].append({"target": target_text, "path": str(path), "kind": kind})
        if kind == "batch":
            if str(path) in seen_batches:
                load["issues"].append(
                    make_issue("duplicate_target", f"批次 {target_text} 被重复指定", "warning", target=target_text)
                )
                continue
            seen_batches.add(str(path))
            _expand_batch(load, path, data, data_root)
        else:
            if str(path) in seen_runs:
                load["issues"].append(
                    make_issue("duplicate_target", f"run {target_text} 被重复指定", "warning", target=target_text)
                )
                continue
            seen_runs.add(str(path))
            run_id = data.get("experiment_id") if isinstance(data.get("experiment_id"), str) else path.stem
            batch_key = data.get("batch_id") if isinstance(data.get("batch_id"), str) else None
            entry = _new_run_entry("direct", run_id, path, batch_key=batch_key)
            entry["data"] = data
            load["runs"].append(entry)

    return load


def build_context(load: dict) -> dict:
    """收集声明的版本哈希与观察到的哈希，供身份校验和分组标签使用。"""
    declared: dict[str, dict[str, str]] = {}
    observed: dict[str, set[str]] = {}

    for batch in load["batches"]:
        key = batch["batch_id"]
        declaration = batch["data"].get("version_hashes")
        clean: dict[str, str] = {}
        if isinstance(declaration, dict):
            for bot, value in declaration.items():
                if isinstance(bot, str) and isinstance(value, str) and SHA256_RE.match(value):
                    clean[bot] = value.lower()
                else:
                    batch["issues"].append(
                        make_issue(
                            "invalid_declared_hash",
                            f"批次 version_hashes[{bot!r}] 不是 64 位十六进制字符串",
                            "error",
                            batch_id=key,
                        )
                    )
        elif declaration is not None:
            batch["issues"].append(
                make_issue(
                    "invalid_declared_hashes",
                    "批次 version_hashes 不是对象",
                    "warning",
                    batch_id=key,
                )
            )
        declared[key] = clean

    for entry in load["runs"]:
        data = entry.get("data")
        if not isinstance(data, dict):
            continue
        players = data.get("players") if isinstance(data.get("players"), dict) else {}
        hashes = data.get("version_hashes") if isinstance(data.get("version_hashes"), dict) else {}
        for side in SIDES:
            bot = players.get(side)
            value = hashes.get(side)
            if isinstance(bot, str) and isinstance(value, str) and SHA256_RE.match(value):
                observed.setdefault(bot, set()).add(value.lower())

    multi = {bot for bot, values in observed.items() if len(values) > 1}
    return {"declared": declared, "observed": observed, "multi": multi}


# ---------------------------------------------------------------------------
# 单局分类
# ---------------------------------------------------------------------------


def classify_run(entry: dict, batch_meta: dict | None, context: dict, protocol: dict, seen_keys: set) -> dict:
    batch_key = entry.get("batch_key")
    slot_index = entry.get("slot_index")
    run_id = entry.get("run_id") or Path(entry.get("path") or "unknown").stem
    rec = {
        "run_id": run_id,
        "batch_id": batch_key,
        "slot": (slot_index + 1) if isinstance(slot_index, int) else None,
        "source": entry.get("source"),
        "path": str(entry.get("path")),
        "status": "excluded",
        "exclusion_reasons": [],
        "issues": [],
        "fault": False,
        "fault_reasons": [],
        "worker": False,
        "human": False,
        "duplicate": False,
        "official": False,
        "strength": False,
        "players": {},
        "hashes": {},
        "seed": None,
        "opening_id": None,
        "result": None,
        "end_reason": "",
        "winner": None,
        "plies": None,
        "moves_count": None,
        "elapsed": {side: None for side in SIDES},
        "elapsed_sources": {side: None for side in SIDES},
        "data": None,
    }

    def issue(code: str, message: str, severity: str = "error") -> None:
        item = make_issue(code, message, severity)
        item["run_id"] = run_id
        if batch_key:
            item["batch_id"] = batch_key
        if rec["slot"] is not None:
            item["slot"] = rec["slot"]
        rec["issues"].append(item)

    def warn(code: str, message: str) -> None:
        issue(code, message, "warning")

    def exclude(code: str, message: str, severity: str = "error") -> None:
        if code not in rec["exclusion_reasons"]:
            rec["exclusion_reasons"].append(code)
        issue(code, message, severity)

    if entry.get("error") == "missing_file":
        rec["status"] = "missing"
        issue("missing_file", f"赛程槽位缺少 run 文件：{entry.get('path')}")
        return rec
    if entry.get("error"):
        rec["status"] = "bad_json"
        issue("bad_json", f"run 文件不可用：{entry.get('error_detail') or entry.get('error')}")
        return rec

    data = entry.get("data")
    if not isinstance(data, dict):
        rec["status"] = "bad_json"
        issue("bad_json", "run 文件内容不是 JSON 对象")
        return rec
    rec["data"] = data
    scheduled_mode = entry.get("source") in {"batch", "batch_scan"} and batch_meta is not None

    players = data.get("players")
    if isinstance(players, dict):
        rec["players"] = {
            side: players.get(side) for side in SIDES if isinstance(players.get(side), str)
        }
    else:
        rec["players"] = {}
    if not all(rec["players"].get(side) for side in SIDES):
        exclude("missing_players", "run 缺少 players.attacker 或 players.defender")

    if rec["players"].get("attacker") == "human" or rec["players"].get("defender") == "human":
        rec["human"] = True
        exclude("human_game", "人机对局不计入机器人批次成绩", "warning")

    experiment_id = data.get("experiment_id")
    if experiment_id is None:
        warn("missing_experiment_id", "run 缺少 experiment_id，按文件序号识别")
    elif str(experiment_id) != run_id:
        exclude(
            "run_id_mismatch",
            f"experiment_id={experiment_id!r} 与期望 run ID {run_id!r} 不一致",
        )

    if batch_meta is not None:
        reported_batch = data.get("batch_id")
        if reported_batch is None:
            warn("missing_batch_id", "run 缺少 batch_id")
        elif str(reported_batch) != batch_meta["batch_id"]:
            exclude(
                "batch_id_mismatch",
                f"batch_id={reported_batch!r} 与所属批次 {batch_meta['batch_id']!r} 不一致",
            )

    slot = entry.get("slot")
    if isinstance(slot, dict):
        for side in SIDES:
            expected = slot.get(side)
            if expected is not None and rec["players"].get(side) != expected:
                exclude(
                    "schedule_roles_mismatch",
                    f"赛程第 {rec['slot']} 项 {side}={expected!r}，run 为 {rec['players'].get(side)!r}",
                )

    seed_value = data.get("seed")
    if isinstance(slot, dict) and as_int(slot.get("seed")) is not None:
        expected_seed = as_int(slot.get("seed"))
        if as_int(seed_value) is None:
            exclude("missing_seed", f"run 缺少整数 seed，赛程期望 {expected_seed}")
        elif seed_value != expected_seed:
            exclude(
                "schedule_seed_mismatch",
                f"run seed={seed_value} 与赛程 seed={expected_seed} 不一致",
            )
    if as_int(seed_value) is not None:
        rec["seed"] = seed_value
    elif not (isinstance(slot, dict) and as_int(slot.get("seed")) is not None):
        warn("missing_seed", "run 缺少整数 seed，无法参与配对")

    default_opening = str(protocol.get("default_opening_id") or "standard")
    expected_opening = None
    if scheduled_mode:
        expected_opening = default_opening
        slot_opening = slot.get("opening_id") if isinstance(slot, dict) else None
        batch_opening = batch_meta["data"].get("opening_id") if batch_meta else None
        if isinstance(slot_opening, str) and slot_opening:
            expected_opening = slot_opening
        elif isinstance(batch_opening, str) and batch_opening:
            expected_opening = batch_opening

    actual_opening = data.get("opening_id")
    if actual_opening is None:
        rec["opening_id"] = default_opening
        if expected_opening is not None and expected_opening != default_opening:
            exclude(
                "opening_missing",
                f"run 缺少 opening_id，赛程期望 {expected_opening!r}",
            )
        else:
            warn("opening_defaulted", f"run 未记录 opening_id，按 {default_opening!r} 处理")
    elif not isinstance(actual_opening, str) or not actual_opening:
        exclude("invalid_opening", "run 的 opening_id 不是非空字符串")
    else:
        rec["opening_id"] = actual_opening
        if expected_opening is not None and actual_opening != expected_opening:
            exclude(
                "schedule_opening_mismatch",
                f"run opening_id={actual_opening!r} 与赛程默认/声明 {expected_opening!r} 不一致",
            )

    declared_hashes = context["declared"].get(batch_key, {}) if batch_key else {}
    run_hashes = data.get("version_hashes")
    if not isinstance(run_hashes, dict):
        rec["hashes"] = {side: None for side in SIDES}
        if scheduled_mode and declared_hashes:
            exclude(
                "missing_hash",
                "批次声明了 version_hashes，但 run 缺少 version_hashes 对象",
            )
        else:
            warn("missing_hashes", "run 缺少 version_hashes 对象")
    else:
        missing_hash_sides = []
        for side in SIDES:
            bot = rec["players"].get(side)
            expected_hash = declared_hashes.get(bot) if bot else None
            value = run_hashes.get(side)
            if value is None:
                rec["hashes"][side] = None
                if scheduled_mode and expected_hash:
                    exclude(
                        "missing_hash",
                        f"{side} 版本 {bot!r} 在批次声明了哈希，但 run 缺少该侧哈希",
                    )
                else:
                    missing_hash_sides.append(side)
                continue
            if not isinstance(value, str) or not SHA256_RE.match(value):
                rec["hashes"][side] = None
                exclude("invalid_hash", f"{side} 的 version_hash 不是 64 位十六进制字符串")
                continue
            value = value.lower()
            rec["hashes"][side] = value
            if expected_hash and value != expected_hash:
                exclude(
                    "hash_mismatch",
                    f"{side} 版本 {bot!r} 的 SHA-256 与批次声明不一致（run={value[:12]}…，"
                    f"batch={expected_hash[:12]}…）",
                )
            elif expected_hash is None and batch_meta is not None:
                warn("unverified_hash", f"{side} 版本 {bot!r} 未在批次 version_hashes 中声明")
        if missing_hash_sides:
            warn("missing_hash", f"{', '.join(missing_hash_sides)} 侧缺少 version_hash")

    end_reason = data.get("end_reason")
    if not isinstance(end_reason, str):
        end_reason = "" if end_reason is None else str(end_reason)
    rec["end_reason"] = end_reason
    raw_result = data.get("result")
    rec["result"] = raw_result if isinstance(raw_result, str) else None

    if end_reason in WORKER_REASONS:
        rec["worker"] = True
        exclude(
            "worker_failure",
            f"end_reason={end_reason!r} 属于调度/worker 失败，不计入两套成绩",
        )
    if rec["result"] == "error":
        exclude("execution_error", "result=error 的记录没有课程裁判判定的胜负")
    elif rec["result"] in WINNER_FOR_RESULT:
        rec["winner"] = WINNER_FOR_RESULT[rec["result"]]
    elif rec["result"] in (None, "", "in_progress", "unfinished"):
        exclude("unfinished", "对局尚未完成（result 缺失或为 in_progress）")
    else:
        exclude("invalid_result", f"未知 result={rec['result']!r}")

    if _truthy_flag(data.get("timeout")) or end_reason == "timeout":
        rec["fault"] = True
        rec["fault_reasons"].append("timeout")
    if _truthy_flag(data.get("illegal_move")) or end_reason == "illegal_move":
        rec["fault"] = True
        rec["fault_reasons"].append("illegal_move")
    if data.get("exception") or end_reason == "exception":
        rec["fault"] = True
        rec["fault_reasons"].append("exception")

    moves = data.get("moves")
    decisions = data.get("decisions")
    plies = data.get("plies")
    if plies is not None and (type(plies) is not int or plies < 0):
        warn("invalid_plies", f"plies={plies!r} 不是非负整数")
        plies = None
    if isinstance(moves, list):
        rec["moves_count"] = len(moves)
        if plies is None:
            plies = len(moves)
        elif plies != len(moves):
            exclude("truncated", f"plies={plies} 与 moves 长度 {len(moves)} 不一致")
    elif moves is not None:
        exclude("truncated", "moves 不是列表")
    no_decisions = not (isinstance(decisions, list) and decisions)
    no_moves = moves is None or (isinstance(moves, list) and not moves)
    if moves is None and (plies or 0) > 0 and no_decisions:
        exclude("truncated", "有 plies 但没有 moves 或 decisions 证据")
    if no_moves and no_decisions and (plies or 0) == 0:
        if scheduled_mode:
            exclude("summary_only", "赛程 run 只有摘要字段，没有 moves/decisions，无法作为正式成绩")
        else:
            warn("summary_only_run", "run 只有摘要字段，没有逐步棋谱/决策；保留为描述性记录")
    if plies is not None:
        rec["plies"] = plies
    if rec["result"] in WINNER_FOR_RESULT and not end_reason:
        warn("missing_end_reason", "run 缺少 end_reason")

    if not rec["exclusion_reasons"] and rec["result"] in WINNER_FOR_RESULT:
        duplicate_key = (
            rec["players"].get("attacker"),
            rec["players"].get("defender"),
            rec["seed"],
            rec["opening_id"] or "standard",
            rec["hashes"].get("attacker"),
            rec["hashes"].get("defender"),
        )
        if rec["seed"] is None:
            duplicate_key = duplicate_key + ("unseeded", run_id)
        if duplicate_key in seen_keys:
            rec["duplicate"] = True
            exclude("duplicate_run", "与先前 run 的赛程（版本、角色、seed、开局、哈希）重复，避免重复计分")
        else:
            seen_keys.add(duplicate_key)

    if not rec["exclusion_reasons"] and rec["result"] in WINNER_FOR_RESULT:
        rec["official"] = True
        rec["strength"] = not rec["fault"] and not rec["worker"] and not rec["human"]
        rec["status"] = "official" if rec["strength"] else "official_fault"

    if rec["official"]:
        all_moves = [step for step in moves if isinstance(step, dict)] if isinstance(moves, list) else []
        all_decisions = (
            [step for step in decisions if isinstance(step, dict)]
            if isinstance(decisions, list)
            else []
        )
        for side in SIDES:
            total = numeric(data.get(f"{side}_elapsed_seconds"))
            source = "side_total" if total is not None else None
            if total is None:
                steps = [step for step in all_moves if step.get("side") == side]
                values = [numeric(step.get("elapsed_seconds")) for step in steps]
                decision_steps = [step for step in all_decisions if step.get("side") == side]
                if steps and all(value is not None for value in values):
                    total = sum(values)
                    source = "moves_sum"
                    warn("elapsed_from_moves", f"{side} 缺少总耗时，用 moves 求和重建")
                elif moves is None and decision_steps:
                    values = [numeric(step.get("elapsed_seconds")) for step in decision_steps]
                    if values and all(value is not None for value in values):
                        total = sum(values)
                        source = "decisions_sum"
                        warn("elapsed_from_decisions", f"{side} 缺少总耗时，用 decisions 求和重建")
                if total is None:
                    warn("missing_elapsed", f"{side} 缺少可用耗时，统计中不按 0 补")
            rec["elapsed"][side] = total
            rec["elapsed_sources"][side] = source

    return rec


# ---------------------------------------------------------------------------
# 统计聚合
# ---------------------------------------------------------------------------


def _version_label(bot: str | None, value: str | None, multi: set[str]) -> str:
    if not bot:
        return "unknown"
    if bot in multi and value:
        return f"{bot}@{value[:8]}"
    return bot


def _outcome(rec: dict, side: str) -> str:
    if rec["result"] == "draw":
        return "draw"
    return "win" if rec["winner"] == side else "loss"


def _points(rec: dict, side: str) -> int:
    outcome = _outcome(rec, side)
    return 2 if outcome == "win" else 1 if outcome == "draw" else 0


def _finalise_record(games: int, wins: int, draws: int, losses: int, elapsed: list, missing_elapsed: int) -> dict:
    points = wins * 2 + draws
    score_rate = (wins + 0.5 * draws) / games if games else None
    win_rate = wins / games if games else None
    return {
        "games": games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "points": points,
        "score_rate": score_rate,
        "win_rate": win_rate,
        "wilson_95": wilson_interval(wins, games),
        "elapsed": {**summary_stats(elapsed), "missing": missing_elapsed},
    }


def build_groups(classified: list[dict], subset: str, multi: set[str]) -> list[dict]:
    groups: dict[tuple, dict] = {}
    for rec in classified:
        if not rec.get(subset):
            continue
        for side in SIDES:
            other = "defender" if side == "attacker" else "attacker"
            bot = rec["players"].get(side)
            if not bot or bot == "human":
                continue
            opponent = rec["players"].get(other)
            version_hash = rec["hashes"].get(side)
            opponent_hash = rec["hashes"].get(other)
            version_label = _version_label(bot, version_hash, multi)
            opponent_label = _version_label(opponent, opponent_hash, multi)
            key = (side, version_label, opponent_label)
            group = groups.get(key)
            if group is None:
                group = {
                    "side": side,
                    "version": version_label,
                    "version_id": bot,
                    "version_hash": version_hash,
                    "opponent": opponent_label,
                    "opponent_id": opponent,
                    "opponent_hash": opponent_hash,
                    "games": 0,
                    "wins": 0,
                    "draws": 0,
                    "losses": 0,
                    "elapsed_values": [],
                    "missing_elapsed": 0,
                }
                groups[key] = group
            group["games"] += 1
            outcome = _outcome(rec, side)
            if outcome == "win":
                group["wins"] += 1
            elif outcome == "draw":
                group["draws"] += 1
            else:
                group["losses"] += 1
            value = rec["elapsed"].get(side)
            if value is None:
                group["missing_elapsed"] += 1
            else:
                group["elapsed_values"].append(value)

    output = []
    for group in sorted(groups.values(), key=lambda item: (item["side"], item["version"], item["opponent"])):
        summary = _finalise_record(
            group["games"],
            group["wins"],
            group["draws"],
            group["losses"],
            group["elapsed_values"],
            group["missing_elapsed"],
        )
        summary.update(
            {
                "side": group["side"],
                "version": group["version"],
                "version_id": group["version_id"],
                "version_hash": group["version_hash"],
                "opponent": group["opponent"],
                "opponent_id": group["opponent_id"],
                "opponent_hash": group["opponent_hash"],
            }
        )
        output.append(summary)
    return output


def build_side_totals(classified: list[dict], subset: str) -> list[dict]:
    totals = {}
    for side in SIDES:
        totals[side] = {
            "side": side,
            "games": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "elapsed_values": [],
            "missing_elapsed": 0,
        }
    for rec in classified:
        if not rec.get(subset):
            continue
        for side in SIDES:
            item = totals[side]
            item["games"] += 1
            outcome = _outcome(rec, side)
            if outcome == "win":
                item["wins"] += 1
            elif outcome == "draw":
                item["draws"] += 1
            else:
                item["losses"] += 1
            value = rec["elapsed"].get(side)
            if value is None:
                item["missing_elapsed"] += 1
            else:
                item["elapsed_values"].append(value)
    output = []
    for side in SIDES:
        item = totals[side]
        summary = _finalise_record(
            item["games"],
            item["wins"],
            item["draws"],
            item["losses"],
            item["elapsed_values"],
            item["missing_elapsed"],
        )
        summary["side"] = side
        output.append(summary)
    return output


def _pair_summary(pairs: list[dict], subset: str, seed: int, resamples: int) -> dict:
    selected = [
        pair
        for pair in pairs
        if subset == "official" or (pair["run_a"]["strength"] and pair["run_b"]["strength"])
    ]
    if not selected:
        return {
            "pairs": 0,
            "games": 0,
            "note": "没有满足条件的完整换边配对",
        }

    a_wins = a_draws = a_losses = 0
    a_points = 0
    attacker_points = 0
    attacker_wins = attacker_draws = attacker_losses = 0
    a_rates: list[float] = []
    differences: list[float] = []
    attacker_rates: list[float] = []
    side_differences: list[float] = []
    seeds: set[int] = set()
    openings: set[str] = set()
    batch_scopes: set[str] = set()

    for pair in selected:
        run_a = pair["run_a"]
        run_b = pair["run_b"]
        seeds.add(pair["seed"])
        openings.add(pair["opening"])
        batch_scopes.add(pair["scope"])
        for rec, side in ((run_a, "attacker"), (run_b, "defender")):
            outcome = _outcome(rec, side)
            if outcome == "win":
                a_wins += 1
            elif outcome == "draw":
                a_draws += 1
            else:
                a_losses += 1
        pair_a_points = _points(run_a, "attacker") + _points(run_b, "defender")
        a_points += pair_a_points
        a_rate = pair_a_points / 4.0
        a_rates.append(a_rate)
        differences.append(2.0 * a_rate - 1.0)

        for rec in (run_a, run_b):
            outcome = _outcome(rec, "attacker")
            if outcome == "win":
                attacker_wins += 1
            elif outcome == "draw":
                attacker_draws += 1
            else:
                attacker_losses += 1
        pair_attacker_points = _points(run_a, "attacker") + _points(run_b, "attacker")
        attacker_points += pair_attacker_points
        attacker_rate = pair_attacker_points / 4.0
        attacker_rates.append(attacker_rate)
        side_differences.append(2.0 * attacker_rate - 1.0)

    pair_count = len(selected)
    games = pair_count * 2
    b_wins, b_draws, b_losses = a_losses, a_draws, a_wins
    b_points = games * 2 - a_points
    a_rate = a_points / (games * 2)
    b_rate = b_points / (games * 2)
    attacker_rate = attacker_points / (games * 2)
    defender_rate = 1.0 - attacker_rate

    a_bootstrap = bootstrap_mean(a_rates, seed, resamples)
    difference_bootstrap = bootstrap_mean(differences, seed, resamples)
    attacker_bootstrap = bootstrap_mean(attacker_rates, seed, resamples)
    side_difference_bootstrap = bootstrap_mean(side_differences, seed, resamples)
    b_bootstrap = {
        "n": a_bootstrap["n"],
        "mean": (1.0 - a_bootstrap["mean"]) if a_bootstrap["mean"] is not None else None,
        "low": (1.0 - a_bootstrap["high"]) if a_bootstrap["high"] is not None else None,
        "high": (1.0 - a_bootstrap["low"]) if a_bootstrap["low"] is not None else None,
        "resamples": resamples,
        "seed": seed,
    }
    defender_bootstrap = {
        "n": attacker_bootstrap["n"],
        "mean": (1.0 - attacker_bootstrap["mean"]) if attacker_bootstrap["mean"] is not None else None,
        "low": (1.0 - attacker_bootstrap["high"]) if attacker_bootstrap["high"] is not None else None,
        "high": (1.0 - attacker_bootstrap["low"]) if attacker_bootstrap["low"] is not None else None,
        "resamples": resamples,
        "seed": seed,
    }

    distribution: dict[str, int] = {}
    for value in differences:
        key = f"{value:g}"
        distribution[key] = distribution.get(key, 0) + 1

    caveats = []
    if pair_count < 10:
        caveats.append(f"只有 {pair_count} 个完整配对，bootstrap 区间很宽，只能作为方向性证据。")
    if len(set(differences)) <= 1:
        caveats.append("配对差值分布退化（所有配对结果相同），bootstrap 方差为 0。")
    if subset == "strength" and pair_count < len(pairs):
        caveats.append(f"棋力子集只使用 {pair_count}/{len(pairs)} 个完整配对，其余含机器人故障。")

    return {
        "pairs": pair_count,
        "games": games,
        "batches": sorted(batch_scopes),
        "seeds": sorted(seeds),
        "openings": sorted(openings),
        "a": {
            "wins": a_wins,
            "draws": a_draws,
            "losses": a_losses,
            "points": a_points,
            "games": games,
            "score_rate": a_rate,
            "bootstrap_95": a_bootstrap,
        },
        "b": {
            "wins": b_wins,
            "draws": b_draws,
            "losses": b_losses,
            "points": b_points,
            "games": games,
            "score_rate": b_rate,
            "bootstrap_95": b_bootstrap,
        },
        "mean_pair_score_difference": difference_bootstrap["mean"],
        "difference_95": difference_bootstrap,
        "pair_difference_distribution": distribution,
        "side_effect": {
            "attacker": {
                "wins": attacker_wins,
                "draws": attacker_draws,
                "losses": attacker_losses,
                "score_rate": attacker_rate,
                "bootstrap_95": attacker_bootstrap,
            },
            "defender": {
                "wins": attacker_losses,
                "draws": attacker_draws,
                "losses": attacker_wins,
                "score_rate": defender_rate,
                "bootstrap_95": defender_bootstrap,
            },
            "difference": attacker_rate - defender_rate,
            "difference_95": side_difference_bootstrap,
        },
        "caveats": caveats,
    }


def build_pairing(classified: list[dict], seed: int, resamples: int) -> dict:
    eligible = [rec for rec in classified if rec["official"] and not rec["human"]]
    bases: dict[tuple, dict] = {}
    unhashed = 0
    missing_seed = 0
    seed_hash_map: dict[tuple, set] = {}

    for rec in eligible:
        attacker = rec["players"].get("attacker")
        defender = rec["players"].get("defender")
        if not attacker or not defender:
            continue
        hash_a = rec["hashes"].get("attacker")
        hash_d = rec["hashes"].get("defender")
        if hash_a is None or hash_d is None:
            unhashed += 1
            continue
        if rec["seed"] is None:
            missing_seed += 1
            continue
        bots = sorted((attacker, defender))
        bot_hashes = {attacker: hash_a, defender: hash_d}
        first, second = bots[0], bots[1]
        opening = rec["opening_id"] or "standard"
        scope = rec["batch_id"] or "__direct__"
        key = (
            scope,
            first,
            bot_hashes.get(first),
            second,
            bot_hashes.get(second),
            rec["seed"],
            opening,
        )
        base = bases.get(key)
        if base is None:
            base = {
                "scope": scope,
                "first": first,
                "second": second,
                "hash_first": bot_hashes.get(first),
                "hash_second": bot_hashes.get(second),
                "seed": rec["seed"],
                "opening": opening,
                "entries": [],
            }
            bases[key] = base
        base["entries"].append(rec)
        seed_hash_map.setdefault((first, second, rec["seed"], opening), set()).add(
            (bot_hashes.get(first), bot_hashes.get(second))
        )

    pairs: list[dict] = []
    unpaired_games = 0
    self_play_games = 0
    for base in bases.values():
        entries = base["entries"]
        first = base["first"]
        second = base["second"]
        if first == second:
            self_play_games += len(entries)
            continue
        run_a = next((rec for rec in entries if rec["players"].get("attacker") == first), None)
        run_b = next((rec for rec in entries if rec["players"].get("attacker") == second), None)
        if run_a is None or run_b is None:
            unpaired_games += len(entries)
            continue
        pairs.append(
            {
                "a": first,
                "b": second,
                "a_hash": base["hash_first"],
                "b_hash": base["hash_second"],
                "seed": base["seed"],
                "opening": base["opening"],
                "scope": base["scope"],
                "run_a": run_a,
                "run_b": run_b,
            }
        )

    deduped: list[dict] = []
    seen_pairs: set[tuple] = set()
    duplicate_pairs = 0
    for pair in pairs:
        key = (
            pair["a"],
            pair["a_hash"],
            pair["b"],
            pair["b_hash"],
            pair["seed"],
            pair["opening"],
        )
        if key in seen_pairs:
            duplicate_pairs += 1
            continue
        seen_pairs.add(key)
        deduped.append(pair)
    pairs = deduped

    matchup_groups: dict[tuple, list[dict]] = {}
    for pair in pairs:
        matchup_groups.setdefault((pair["a"], pair["a_hash"], pair["b"], pair["b_hash"]), []).append(pair)

    matchups = []
    for (a, a_hash, b, b_hash), matchup_pairs in sorted(matchup_groups.items()):
        matchups.append(
            {
                "version_a": a,
                "version_b": b,
                "hash_a": a_hash,
                "hash_b": b_hash,
                "official": _pair_summary(matchup_pairs, "official", seed, resamples),
                "strength": _pair_summary(matchup_pairs, "strength", seed, resamples),
            }
        )

    warnings = []
    if not pairs:
        warnings.append("没有完整换边配对，配对效应与配对 bootstrap 未计算；单局统计仍可用。")
    if unpaired_games:
        warnings.append(f"{unpaired_games} 局缺少换边对手，未进入配对 bootstrap。")
    if duplicate_pairs:
        warnings.append(
            f"{duplicate_pairs} 个配对因 seed/开局/哈希重复被去重，未当作独立样本。"
        )
    if unhashed:
        warnings.append(f"{unhashed} 局缺少完整版本哈希，未进入配对 bootstrap。")
    if missing_seed:
        warnings.append(f"{missing_seed} 局缺少 seed，未进入配对 bootstrap。")
    if self_play_games:
        warnings.append(f"{self_play_games} 局为同一版本自对弈，未进入版本配对效应。")
    for key, hash_pairs in seed_hash_map.items():
        if len(hash_pairs) > 1:
            warnings.append(
                f"seed={key[2]} opening={key[3]} 的 {key[0]} vs {key[1]} 出现不同哈希；"
                "不同哈希没有合并为同一配对。"
            )

    complete_pairs = len(pairs)
    strength_pairs = sum(1 for pair in pairs if pair["run_a"]["strength"] and pair["run_b"]["strength"])
    return {
        "bootstrap": {"seed": seed, "resamples": resamples, "unit": "完整换边配对"},
        "complete_pairs": complete_pairs,
        "strength_complete_pairs": strength_pairs,
        "unpaired_games": unpaired_games,
        "duplicate_pairs_skipped": duplicate_pairs,
        "unhashed_games": unhashed,
        "missing_seed_games": missing_seed,
        "self_play_games": self_play_games,
        "matchups": matchups,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------


def _run_output(rec: dict) -> dict:
    return {
        "run_id": rec["run_id"],
        "batch_id": rec["batch_id"],
        "slot": rec["slot"],
        "source": rec["source"],
        "path": rec["path"],
        "seed": rec["seed"],
        "opening_id": rec["opening_id"],
        "players": rec["players"],
        "version_hashes": rec["hashes"],
        "result": rec["result"],
        "end_reason": rec["end_reason"],
        "status": rec["status"],
        "official": rec["official"],
        "strength": rec["strength"],
        "fault": rec["fault"],
        "fault_reasons": rec["fault_reasons"],
        "worker": rec["worker"],
        "human": rec["human"],
        "duplicate": rec["duplicate"],
        "exclusion_reasons": rec["exclusion_reasons"],
        "plies": rec["plies"],
        "moves_count": rec["moves_count"],
        "elapsed": rec["elapsed"],
        "elapsed_sources": rec["elapsed_sources"],
        "issues": rec["issues"],
    }


def _build_quality(load: dict, classified: list[dict]) -> dict:
    run_slots = len(classified)
    missing = sum(1 for rec in classified if rec["status"] == "missing")
    bad_json_runs = sum(1 for rec in classified if rec["status"] == "bad_json")
    direct_bad_json = sum(1 for item in load["issues"] if item["code"] == "input_bad_json")
    bad_json = bad_json_runs + direct_bad_json
    runs_found = run_slots - missing
    worker_failures = sum(1 for rec in classified if rec["worker"])
    data_runs = run_slots - missing - bad_json_runs - worker_failures
    official_games = sum(1 for rec in classified if rec["official"])
    strength_games = sum(1 for rec in classified if rec["strength"])
    excluded_games = sum(1 for rec in classified if rec["status"] == "excluded")
    fault_games = sum(1 for rec in classified if rec["official"] and rec["fault"])
    timeout = sum(1 for rec in classified if rec["official"] and "timeout" in rec["fault_reasons"])
    illegal = sum(1 for rec in classified if rec["official"] and "illegal_move" in rec["fault_reasons"])
    exception = sum(1 for rec in classified if rec["official"] and "exception" in rec["fault_reasons"])
    repeated_position = sum(
        1 for rec in classified if rec["official"] and rec["end_reason"] == "repeated_position"
    )
    duplicates = sum(1 for rec in classified if rec["duplicate"])
    unfinished = sum(1 for rec in classified if "unfinished" in rec["exclusion_reasons"])
    truncated = sum(1 for rec in classified if "truncated" in rec["exclusion_reasons"])
    summary_only = sum(1 for rec in classified if "summary_only" in rec["exclusion_reasons"])
    hash_mismatches = sum(1 for rec in classified if "hash_mismatch" in rec["exclusion_reasons"])
    missing_hashes = sum(1 for rec in classified if "missing_hash" in rec["exclusion_reasons"])
    schedule_mismatches = sum(
        1
        for rec in classified
        if any(
            reason in rec["exclusion_reasons"]
            for reason in (
                "schedule_roles_mismatch",
                "schedule_seed_mismatch",
                "schedule_opening_mismatch",
                "batch_id_mismatch",
                "run_id_mismatch",
            )
        )
    )
    fault_outside_official = sum(1 for rec in classified if rec["fault"] and not rec["official"])
    all_timeout = sum(
        1 for rec in classified if "timeout" in rec["fault_reasons"] and not rec["worker"]
    )
    all_illegal = sum(
        1 for rec in classified if "illegal_move" in rec["fault_reasons"] and not rec["worker"]
    )
    all_exception = sum(
        1 for rec in classified if "exception" in rec["fault_reasons"] and not rec["worker"]
    )
    all_fault = sum(1 for rec in classified if rec["fault"] and not rec["worker"])
    direct_runs = sum(1 for rec in classified if rec["source"] == "direct")
    scheduled_games = 0
    for batch in load["batches"]:
        if batch["schedule_games"] is not None:
            scheduled_games += batch["schedule_games"]
        elif batch["total_games"] is not None:
            scheduled_games += batch["total_games"]
    completed_batches = sum(1 for batch in load["batches"] if batch["status"] == "completed")
    incomplete_batches = len(load["batches"]) - completed_batches

    rates = {
        "timeout": rate(timeout, official_games),
        "illegal_move": rate(illegal, official_games),
        "exception": rate(exception, official_games),
        "fault": rate(fault_games, official_games),
        "repeated_position": rate(repeated_position, official_games),
        "duplicate": rate(duplicates, runs_found),
    }
    return {
        "run_slots": run_slots,
        "runs_found": runs_found,
        "data_runs": data_runs,
        "direct_runs": direct_runs,
        "scheduled_games": scheduled_games,
        "missing": missing,
        "bad_json": bad_json,
        "official_games": official_games,
        "strength_games": strength_games,
        "excluded_games": excluded_games,
        "fault_games": fault_games,
        "fault_outside_official": fault_outside_official,
        "duplicates": duplicates,
        "worker_failures": worker_failures,
        "unfinished": unfinished,
        "truncated": truncated,
        "summary_only": summary_only,
        "hash_mismatches": hash_mismatches,
        "missing_hashes": missing_hashes,
        "schedule_mismatches": schedule_mismatches,
        "completed_batches": completed_batches,
        "incomplete_batches": incomplete_batches,
        "rates": rates,
        "wilson_95": {
            "fault_rate": wilson_interval(fault_games, official_games),
            "timeout_rate": wilson_interval(timeout, official_games),
            "illegal_move_rate": wilson_interval(illegal, official_games),
            "exception_rate": wilson_interval(exception, official_games),
            "repeated_position_rate": wilson_interval(repeated_position, official_games),
        },
        "rates_all_runs": {
            "timeout": rate(all_timeout, data_runs),
            "illegal_move": rate(all_illegal, data_runs),
            "exception": rate(all_exception, data_runs),
            "fault": rate(all_fault, data_runs),
        },
        "wilson_all_runs": {
            "fault_rate": wilson_interval(all_fault, data_runs),
            "timeout_rate": wilson_interval(all_timeout, data_runs),
            "illegal_move_rate": wilson_interval(all_illegal, data_runs),
            "exception_rate": wilson_interval(all_exception, data_runs),
        },
        "rate_denominators": {
            "timeout": "official_games",
            "illegal_move": "official_games",
            "exception": "official_games",
            "fault": "official_games",
            "repeated_position": "official_games",
            "duplicate": "runs_found",
            "all_runs": "data_runs",
        },
    }


def _batch_output(batch: dict) -> dict:
    data = batch["data"]
    schedule = batch.get("schedule") or []
    seeds = sorted(
        {
            slot.get("seed")
            for slot in schedule
            if isinstance(slot, dict) and as_int(slot.get("seed")) is not None
        }
    )
    opening_values = set()
    for slot in schedule:
        if not isinstance(slot, dict):
            continue
        opening = slot.get("opening_id")
        if not isinstance(opening, str) or not opening:
            opening = data.get("opening_id")
        if not isinstance(opening, str) or not opening:
            opening = "standard"
        opening_values.add(opening)
    openings = sorted(opening_values)
    raw_hashes = data.get("version_hashes")
    version_hashes = (
        {
            bot: value
            for bot, value in raw_hashes.items()
            if isinstance(bot, str) and isinstance(value, str)
        }
        if isinstance(raw_hashes, dict)
        else {}
    )
    return {
        "batch_id": batch["batch_id"],
        "path": batch["path"],
        "declared_id": batch["declared_id"],
        "status": batch["status"],
        "completed_games": batch["completed_games"],
        "total_games": batch["total_games"],
        "schedule_games": batch["schedule_games"],
        "seeds": seeds,
        "openings": openings,
        "version_hashes": version_hashes,
        "issue_count": len(batch["issues"]),
    }


def _build_caveats(report: dict) -> list[str]:
    quality = report["quality"]
    caveats: list[str] = []
    if quality["official_games"] == 0:
        caveats.append("没有可用于官方成绩的完整对局；下面的表可能为空。")
    if quality["fault_games"]:
        caveats.append(
            f"{quality['fault_games']} 局含机器人故障（超时/非法走法/异常），已计入官方成绩，"
            "但被剔除出棋力子集。"
        )
    if quality["missing"] or quality["bad_json"]:
        caveats.append(
            f"缺失 {quality['missing']} 局、坏 JSON {quality['bad_json']} 个；这些局不计入任何成绩。"
        )
    if quality["duplicates"]:
        caveats.append(
            f"{quality['duplicates']} 个重复 run 只保留首次出现，未重复计分或重复当作独立样本。"
        )
    if report.get("multi_hash_players"):
        caveats.append(
            "同一版本 ID 出现多个 SHA-256：分组已按哈希拆分；不同哈希没有在配对中混用。"
        )
    official = report.get("official") or {}
    small = [
        group
        for group in official.get("groups", [])
        if group["games"] < 20
    ]
    if small:
        examples = "、".join(
            f"{group['side']}/{group['version']} n={group['games']}" for group in small[:5]
        )
        caveats.append(f"部分组样本少于 20 局（{examples}），Wilson/ bootstrap 区间应谨慎解读。")
    elapsed_missing = sum(
        group["elapsed"].get("missing", 0)
        for group in official.get("groups", [])
    )
    if elapsed_missing:
        caveats.append(f"{elapsed_missing} 个版本-角色观测缺少耗时；未按 0 填充。")
    degenerate_elapsed = [
        group
        for group in official.get("groups", [])
        if group["elapsed"].get("n", 0) > 1
        and group["elapsed"].get("max") == group["elapsed"].get("min")
    ]
    if degenerate_elapsed:
        examples = "、".join(
            f"{group['side']}/{group['version']}" for group in degenerate_elapsed[:5]
        )
        caveats.append(f"部分组耗时分布退化（所有值相同：{examples}），P95/最大值没有区分度。")
    pairing = report.get("pairing") or {}
    if report.get("official") is not None:
        if not pairing.get("complete_pairs"):
            caveats.append("没有完整换边配对，无法估计配对效应或做配对 bootstrap。")
        elif pairing.get("complete_pairs", 0) < 10:
            caveats.append(
                f"完整配对只有 {pairing['complete_pairs']} 个，配对效应只是方向性证据。"
            )
        if pairing.get("bootstrap", {}).get("resamples", 0) == 0:
            caveats.append("bootstrap 已关闭，未给出区间。")
    return caveats


def build_analysis(
    targets,
    data_root: Path | str = DEFAULT_DATA_DIR,
    protocol: dict | None = None,
    bootstrap_seed: int = 0,
    bootstrap_resamples: int = 2000,
    check_only: bool = False,
) -> dict:
    protocol = protocol or load_protocol()
    load = load_inputs(targets, data_root)
    context = build_context(load)
    batch_meta = {batch["batch_id"]: batch for batch in load["batches"]}
    seen_keys: set = set()
    classified = []
    for entry in load["runs"]:
        batch = batch_meta.get(entry.get("batch_key"))
        classified.append(classify_run(entry, batch, context, protocol, seen_keys))

    issues = list(load["issues"])
    if context["multi"]:
        issues.append(
            make_issue(
                "multiple_hashes",
                "同一版本 ID 观察到多个 SHA-256："
                + "、".join(sorted(context["multi"])),
                "warning",
            )
        )
    for batch in load["batches"]:
        issues.extend(batch["issues"])
    for rec in classified:
        issues.extend(rec["issues"])

    quality = _build_quality(load, classified)
    report = {
        "tool": "analyze",
        "mode": "check" if check_only else "full",
        "inputs": load["targets"],
        "batches": [_batch_output(batch) for batch in load["batches"]],
        "runs": [_run_output(rec) for rec in classified],
        "quality": quality,
        "issues": issues,
        "strict_failed": any(item["severity"] == "error" for item in issues),
        "multi_hash_players": sorted(context["multi"]),
        "official": None,
        "strength": None,
        "pairing": None,
        "caveats": [],
        "methods": {
            "points": {"win": 2, "draw": 1, "loss": 0},
            "score_rate": "(wins + 0.5 * draws) / games",
            "percentile": "线性插值，位置 (n-1)*p/100",
            "wilson": "只用于二项胜率/故障率；不用于含 0.5 分和局的得分率",
            "bootstrap": "固定种子、按完整换边配对重采样",
        },
    }

    if not check_only:
        official_groups = build_groups(classified, "official", context["multi"])
        strength_groups = build_groups(classified, "strength", context["multi"])
        report["official"] = {
            "groups": official_groups,
            "by_side": build_side_totals(classified, "official"),
        }
        report["strength"] = {
            "groups": strength_groups,
            "by_side": build_side_totals(classified, "strength"),
        }
        report["pairing"] = build_pairing(classified, bootstrap_seed, bootstrap_resamples)
        report["caveats"] = _build_caveats(report)

    return report


# ---------------------------------------------------------------------------
# CSV 导出
# ---------------------------------------------------------------------------


def _csv_safe(value):
    if isinstance(value, str) and value and value[0] in "=+-@":
        return "'" + value
    return value


def export_csv(report: dict, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = (
        "batch_id",
        "run_id",
        "slot",
        "seed",
        "opening_id",
        "attacker",
        "defender",
        "attacker_hash",
        "defender_hash",
        "result",
        "end_reason",
        "status",
        "official",
        "strength",
        "exclusion_reasons",
        "attacker_elapsed_seconds",
        "defender_elapsed_seconds",
        "timeout",
        "illegal_move",
        "exception",
        "plies",
    )
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for run in report["runs"]:
            players = run.get("players") or {}
            hashes = run.get("version_hashes") or {}
            elapsed = run.get("elapsed") or {}
            row = {
                "batch_id": run.get("batch_id") or "",
                "run_id": run.get("run_id"),
                "slot": run.get("slot") or "",
                "seed": run.get("seed") if run.get("seed") is not None else "",
                "opening_id": run.get("opening_id") or "",
                "attacker": players.get("attacker") or "",
                "defender": players.get("defender") or "",
                "attacker_hash": hashes.get("attacker") or "",
                "defender_hash": hashes.get("defender") or "",
                "result": run.get("result") or "",
                "end_reason": run.get("end_reason") or "",
                "status": run.get("status"),
                "official": run.get("official"),
                "strength": run.get("strength"),
                "exclusion_reasons": ";".join(run.get("exclusion_reasons") or []),
                "attacker_elapsed_seconds": elapsed.get("attacker")
                if elapsed.get("attacker") is not None
                else "",
                "defender_elapsed_seconds": elapsed.get("defender")
                if elapsed.get("defender") is not None
                else "",
                "timeout": "timeout" in (run.get("fault_reasons") or []),
                "illegal_move": "illegal_move" in (run.get("fault_reasons") or []),
                "exception": "exception" in (run.get("fault_reasons") or []),
                "plies": run.get("plies") if run.get("plies") is not None else "",
            }
            writer.writerow({key: _csv_safe(value) for key, value in row.items()})


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value) -> str:
    if value is None:
        return "-"
    return f"{value * 100:.1f}%"


def _md_escape(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _md_table(headers, rows) -> str:
    lines = ["| " + " | ".join(_md_escape(item) for item in headers) + " |"]
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    for row in rows:
        lines.append("| " + " | ".join(_md_escape(item) for item in row) + " |")
    return "\n".join(lines)


def _short_hash(value: str | None) -> str:
    return f"{value[:8]}…" if value else "-"


def _wilson_text(value: dict | None) -> str:
    if not value:
        return "-"
    return f"{value['low']:.3f}–{value['high']:.3f}"


def _group_rows(groups: list[dict]) -> list[list[str]]:
    rows = []
    for group in groups:
        elapsed = group["elapsed"]
        rows.append(
            [
                group["side"],
                group["version"],
                _short_hash(group.get("version_hash")),
                group["opponent"],
                str(group["games"]),
                f"{group['wins']}/{group['draws']}/{group['losses']}",
                str(group["points"]),
                _pct(group["score_rate"]),
                _pct(group["win_rate"]),
                _wilson_text(group.get("wilson_95")),
                _fmt(elapsed.get("mean")),
                _fmt(elapsed.get("median")),
                _fmt(elapsed.get("p95")),
                _fmt(elapsed.get("max")),
                str(elapsed.get("missing", 0)),
            ]
        )
    return rows


GROUP_HEADERS = (
    "攻守",
    "版本",
    "哈希",
    "对手",
    "n",
    "W/D/L",
    "积分",
    "得分率",
    "胜率",
    "胜率 Wilson 95%",
    "均值(s)",
    "中位数(s)",
    "P95(s)",
    "最大(s)",
    "缺计时",
)

SIDE_HEADERS = (
    "攻守",
    "n",
    "W/D/L",
    "积分",
    "得分率",
    "胜率",
    "胜率 Wilson 95%",
    "均值(s)",
    "中位数(s)",
    "P95(s)",
    "最大(s)",
    "缺计时",
)


def _side_rows(sides: list[dict]) -> list[list[str]]:
    rows = []
    for side in sides:
        elapsed = side["elapsed"]
        rows.append(
            [
                side["side"],
                str(side["games"]),
                f"{side['wins']}/{side['draws']}/{side['losses']}",
                str(side["points"]),
                _pct(side["score_rate"]),
                _pct(side["win_rate"]),
                _wilson_text(side.get("wilson_95")),
                _fmt(elapsed.get("mean")),
                _fmt(elapsed.get("median")),
                _fmt(elapsed.get("p95")),
                _fmt(elapsed.get("max")),
                str(elapsed.get("missing", 0)),
            ]
        )
    return rows


def render_markdown(report: dict) -> str:
    lines = ["# 批次统计分析", ""]
    if report["mode"] == "check":
        lines.append("> 预检模式：只校验完整性与赛程，未计算成绩与 bootstrap。")
        lines.append("")

    lines.append("## 输入")
    input_rows = [
        [item.get("target"), item.get("kind") or "-", item.get("path") or "-"]
        for item in report["inputs"]
    ]
    lines.append(_md_table(("目标", "类型", "路径"), input_rows))
    lines.append("")

    if report["batches"]:
        lines.append("## 批次与赛程")
        batch_rows = []
        for batch in report["batches"]:
            hashes = batch.get("version_hashes") or {}
            hash_text = "；".join(
                f"{bot}={_short_hash(value)}" for bot, value in sorted(hashes.items())
            ) or "-"
            batch_rows.append(
                [
                    batch["batch_id"],
                    batch.get("status"),
                    f"{batch.get('completed_games')}/{batch.get('total_games')}",
                    batch.get("schedule_games"),
                    ", ".join(str(seed) for seed in batch.get("seeds", [])) or "-",
                    ", ".join(batch.get("openings", [])) or "-",
                    hash_text,
                ]
            )
        lines.append(
            _md_table(
                (
                    "批次",
                    "status",
                    "completed/total",
                    "赛程局数",
                    "seed",
                    "opening_id",
                    "版本哈希（前 8 位）",
                ),
                batch_rows,
            )
        )
        lines.append("")

    if report["runs"]:
        lines.append("## Run 清单")
        run_rows = []
        for run in report["runs"]:
            players = run.get("players") or {}
            hashes = run.get("version_hashes") or {}
            elapsed = run.get("elapsed") or {}
            run_rows.append(
                [
                    run["run_id"],
                    run.get("batch_id") or "-",
                    run.get("slot") or "-",
                    run.get("seed") if run.get("seed") is not None else "-",
                    run.get("opening_id") or "-",
                    f"{players.get('attacker') or '-'} vs {players.get('defender') or '-'}",
                    run.get("result") or "-",
                    "是" if run.get("official") else "否",
                    "是" if run.get("strength") else "否",
                    _short_hash(hashes.get("attacker")),
                    _short_hash(hashes.get("defender")),
                    _fmt(elapsed.get("attacker")),
                    _fmt(elapsed.get("defender")),
                    ";".join(run.get("exclusion_reasons") or []) or "-",
                ]
            )
        lines.append(
            _md_table(
                (
                    "run ID",
                    "批次",
                    "槽位",
                    "seed",
                    "opening",
                    "攻守",
                    "结果",
                    "官方",
                    "棋力",
                    "攻方哈希",
                    "守方哈希",
                    "攻方(s)",
                    "守方(s)",
                    "排除原因",
                ),
                run_rows,
            )
        )
        lines.append("")

    quality = report["quality"]
    lines.append("## 数据质量与分母")
    rate_rows = []
    for name, label in (
        ("timeout", "超时率"),
        ("illegal_move", "非法走法率"),
        ("exception", "异常率"),
        ("fault", "故障率"),
        ("repeated_position", "重复局面率（正式对局）"),
        ("duplicate", "重复记录率"),
    ):
        item = quality["rates"][name]
        rate_rows.append(
            [
                label,
                item["numerator"],
                item["denominator"],
                _pct(item["rate"]),
                quality["rate_denominators"].get(name, "-"),
            ]
        )
    lines.append(_md_table(("指标", "分子", "分母", "比例", "分母定义"), rate_rows))
    lines.append("")
    all_rates = quality.get("rates_all_runs") or {}
    if all_rates:
        all_rows = []
        for name, label in (
            ("timeout", "超时率"),
            ("illegal_move", "非法走法率"),
            ("exception", "异常率"),
            ("fault", "故障率"),
        ):
            item = all_rates[name]
            all_rows.append([label, item["numerator"], item["denominator"], _pct(item["rate"]), "data_runs"])
        lines.append("### 全局可靠性（所有数据可用 run）")
        lines.append(_md_table(("指标", "分子", "分母", "比例", "分母定义"), all_rows))
        lines.append("")
    lines.append(
        f"- 赛程局数：{quality['scheduled_games']}；找到 run：{quality['runs_found']}；"
        f"缺失：{quality['missing']}；坏 JSON：{quality['bad_json']}。"
    )
    lines.append(
        f"- 官方成绩分母：{quality['official_games']} 局；棋力子集：{quality['strength_games']} 局；"
        f"被排除：{quality['excluded_games']} 局。"
    )
    lines.append(
        f"- 机器人故障：{quality['fault_games']} 局（超时 {quality['rates']['timeout']['numerator']}、"
        f"非法 {quality['rates']['illegal_move']['numerator']}、异常 {quality['rates']['exception']['numerator']}）；"
        f"worker/调度失败：{quality['worker_failures']}；重复：{quality['duplicates']}；"
        f"截断：{quality['truncated']}；仅摘要：{quality['summary_only']}；"
        f"哈希不符：{quality['hash_mismatches']}；声明哈希缺失：{quality['missing_hashes']}。"
    )
    fault_wilson = quality.get("wilson_95", {}).get("fault_rate")
    if fault_wilson:
        lines.append(
            f"- 故障率 Wilson 95%：{_wilson_text(fault_wilson)}（仅作二项比例，不用于得分率）。"
        )
    lines.append("")

    if report["mode"] == "full" and report.get("official") is not None:
        lines.append("## 官方成绩（含课程裁判判负的机器人故障）")
        lines.append(
            "每个版本-对手-角色一行；故障局按裁判结果计分。"
        )
        lines.append("")
        lines.append(_md_table(GROUP_HEADERS, _group_rows(report["official"]["groups"])))
        lines.append("")
        lines.append("### 按攻守汇总（官方）")
        lines.append(_md_table(SIDE_HEADERS, _side_rows(report["official"]["by_side"])))
        lines.append("")

        lines.append("## 棋力子集（剔除机器人故障局）")
        lines.append(
            "超时、非法走法、异常造成的裁判判负不计入此表；调度/worker 失败、缺失、截断、"
            "身份/哈希不符仍从两套成绩中排除。"
        )
        lines.append("")
        lines.append(_md_table(GROUP_HEADERS, _group_rows(report["strength"]["groups"])))
        lines.append("")
        lines.append("### 按攻守汇总（棋力子集）")
        lines.append(_md_table(SIDE_HEADERS, _side_rows(report["strength"]["by_side"])))
        lines.append("")

        pairing = report.get("pairing") or {}
        lines.append("## 换边配对与 bootstrap")
        lines.append(
            f"bootstrap 固定种子 {pairing.get('bootstrap', {}).get('seed')}，"
            f"重采样 {pairing.get('bootstrap', {}).get('resamples')} 次，"
            f"样本单位为完整换边配对。完整配对 {pairing.get('complete_pairs')} 个，"
            f"其中棋力配对 {pairing.get('strength_complete_pairs')} 个。"
        )
        lines.append("")
        if pairing.get("matchups"):
            pair_rows = []
            for matchup in pairing["matchups"]:
                official = matchup["official"]
                strength = matchup["strength"]
                difference = official.get("difference_95") or {}
                pair_rows.append(
                    [
                        matchup["version_a"],
                        _short_hash(matchup.get("hash_a")),
                        matchup["version_b"],
                        _short_hash(matchup.get("hash_b")),
                        official.get("pairs", 0),
                        ", ".join(str(seed) for seed in official.get("seeds", [])) or "-",
                        _pct(official.get("a", {}).get("score_rate")),
                        _pct(official.get("b", {}).get("score_rate")),
                        _fmt(official.get("mean_pair_score_difference")),
                        f"{_fmt(difference.get('low'))}–{_fmt(difference.get('high'))}",
                        strength.get("pairs", 0),
                    ]
                )
            lines.append(
                _md_table(
                    (
                        "版本 A",
                        "哈希 A",
                        "版本 B",
                        "哈希 B",
                        "官方配对数",
                        "seed",
                        "A 得分率",
                        "B 得分率",
                        "配对差均值",
                        "配对差 95%",
                        "棋力配对数",
                    ),
                    pair_rows,
                )
            )
        else:
            lines.append("没有完整换边配对；未计算配对效应。")
        lines.append("")
        if pairing.get("warnings"):
            lines.append("配对提示：")
            for warning in pairing["warnings"]:
                lines.append(f"- {warning}")
            lines.append("")

    if report["caveats"]:
        lines.append("## 证据局限")
        for caveat in report["caveats"]:
            lines.append(f"- {caveat}")
        lines.append("")

    lines.append("## 问题与警告")
    if report["issues"]:
        issue_rows = [
            [
                item.get("severity"),
                item.get("code"),
                item.get("batch_id") or "-",
                item.get("run_id") or "-",
                item.get("slot") or "-",
                item.get("message"),
            ]
            for item in report["issues"]
        ]
        lines.append(_md_table(("级别", "代码", "批次", "run", "槽位", "说明"), issue_rows))
    else:
        lines.append("未发现完整性问题。")
    lines.append("")

    lines.append("## 统计口径")
    lines.append("- 得分：胜 2、和 1、负 0；得分率 `(wins + 0.5 * draws) / games`。")
    lines.append("- 官方成绩包含课程裁判判负的机器人故障；棋力子集剔除这些局。")
    lines.append("- 调度/worker 失败、缺失、截断、身份/哈希不符、重复 run 从两套成绩中排除；重复只保留首次出现。")
    lines.append("- 分位数使用线性插值，位置 `(n-1)*p/100`。")
    lines.append("- Wilson 95% 只用于二项胜率或故障率；得分率（含 0.5 分和局）不使用 Wilson。")
    lines.append("- 配对 bootstrap 只使用同一 matchup、哈希、seed、opening 且完成换边的配对；重复 seed 不重复当独立样本。")
    lines.append("- 不同批次的不同 seed 可以合并；同一 seed 不同哈希不会混入同一配对。")
    lines.append("- 所有耗时单位秒；缺失耗时显示为缺失，不按 0 填充。")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _report_input_paths(report: dict) -> set[Path]:
    paths = set()
    for item in report.get("inputs", []):
        if item.get("path"):
            paths.add(Path(item["path"]).resolve())
    for batch in report.get("batches", []):
        if batch.get("path"):
            paths.add(Path(batch["path"]).resolve())
    for run in report.get("runs", []):
        if run.get("path"):
            paths.add(Path(run["path"]).resolve())
    return paths


def _emit_diagnostics(report: dict) -> None:
    errors = [item for item in report["issues"] if item["severity"] == "error"]
    for item in errors[:30]:
        location = ""
        if item.get("batch_id"):
            location += f"[{item['batch_id']}"
            if item.get("slot"):
                location += f" #{item['slot']}"
            location += "] "
        elif item.get("run_id"):
            location += f"[{item['run_id']}] "
        print(f"analyze: {location}{item['code']}: {item['message']}", file=sys.stderr)
    if len(errors) > 30:
        print(f"analyze: 另有 {len(errors) - 30} 个错误未逐条打印", file=sys.stderr)
    if report["strict_failed"]:
        print("analyze: 发现阻断性问题；--strict/--check-only 会返回非零退出码。", file=sys.stderr)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="校验批次赛程并统计 Tablut 机器人对局结果。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("targets", nargs="+", help="一个或多个 batch ID、batch JSON 路径，或 run JSON 路径")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown", help="输出格式")
    parser.add_argument("--strict", action="store_true", help="完整性或赛程问题存在时返回非零")
    parser.add_argument("--check-only", action="store_true", dest="check_only", help="只做预检，不计算成绩")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="data 目录")
    parser.add_argument("--bootstrap", type=int, default=2000, help="bootstrap 重采样次数；0 表示关闭")
    parser.add_argument("--bootstrap-seed", type=int, default=0, help="bootstrap 固定随机种子")
    parser.add_argument("--output", type=Path, help="写入文件而不是标准输出")
    parser.add_argument("--export-csv", type=Path, help="导出规范化 run 表")
    args = parser.parse_args(argv)

    if args.bootstrap < 0:
        parser.error("--bootstrap 不能为负数")
    if args.bootstrap and args.bootstrap < 100:
        print("analyze: 提示：--bootstrap 少于 100 次，区间不稳定。", file=sys.stderr)

    report = build_analysis(
        args.targets,
        data_root=args.data_dir,
        bootstrap_seed=args.bootstrap_seed,
        bootstrap_resamples=args.bootstrap,
        check_only=args.check_only,
    )

    input_paths = _report_input_paths(report)
    for label, path in (("--output", args.output), ("--export-csv", args.export_csv)):
        if path is not None and Path(path).resolve() in input_paths:
            print(f"analyze: {label} 指向输入 batch/run，拒绝覆盖：{path}", file=sys.stderr)
            return 1

    if args.export_csv:
        try:
            export_csv(report, args.export_csv)
        except OSError as exc:
            print(f"analyze: 无法导出 CSV：{exc}", file=sys.stderr)
            return 1

    text = (
        json.dumps(report, ensure_ascii=False, indent=2)
        if args.format == "json"
        else render_markdown(report)
    )
    if args.output:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + ("\n" if not text.endswith("\n") else ""), encoding="utf-8")
        except OSError as exc:
            print(f"analyze: 无法写入输出文件：{exc}", file=sys.stderr)
            return 1
    else:
        print(text)

    _emit_diagnostics(report)

    if not report["quality"]["runs_found"]:
        return 1
    if args.check_only or args.strict:
        return 1 if report["strict_failed"] else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
