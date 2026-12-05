"""已有批次 / run 的计时分析。

用法示例：

    py -3.12 -B experiments/timer.py batch-2026-...
    py -3.12 -B experiments/timer.py batch-2026-00001 --format json
    py -3.12 -B experiments/timer.py data/runs/B-04.json --format markdown
    py -3.12 -B experiments/timer.py --version v1-telemetry --role attacker

无输入时分析 data/batches/*.json；没有批次时分析 data/runs/*.json。
耗时样本优先取 `moves[].elapsed_seconds`，缺失时按 (side, ply) 与 decisions 配对补齐；
不会把 moves 与 decisions 的耗时重复累计。只有完全无法从棋谱取到耗时、且 run 没有
moves 时，才把 decisions 当作逐步样本，并明确给出遗留格式提示。

只使用 Python 3.12 标准库。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

if __package__:
    from . import analyze as core
else:
    import analyze as core

SIDES = core.SIDES
_fmt = core._fmt
_md_table = core._md_table


def _side_matches(version: str | None, side: str, versions: set[str], roles: set[str]) -> bool:
    if roles and side not in roles:
        return False
    if versions and version not in versions:
        return False
    return True


def _discover_targets(data_root: Path) -> list[str]:
    batches = sorted((Path(data_root) / "batches").glob("*.json"))
    if batches:
        return [str(path) for path in batches]
    runs = sorted((Path(data_root) / "runs").glob("*.json"))
    return [str(path) for path in runs]


def _input_paths(report: dict) -> set[Path]:
    paths = set()
    for item in report.get("targets", []):
        if item.get("path"):
            paths.add(Path(item["path"]).resolve())
    for value in report.get("input_run_paths", []):
        if value:
            paths.add(Path(value).resolve())
    for run in report.get("runs", []):
        if run.get("path"):
            paths.add(Path(run["path"]).resolve())
    return paths


def _reliability(entries: list[dict]) -> dict:
    denominator = 0
    counts = {"timeout": 0, "illegal_move": 0, "exception": 0}
    for entry in entries:
        data = entry.get("data")
        if not isinstance(data, dict):
            continue
        end_reason = data.get("end_reason")
        if not isinstance(end_reason, str):
            end_reason = "" if end_reason is None else str(end_reason)
        if end_reason in core.WORKER_REASONS:
            continue
        denominator += 1
        if core._truthy_flag(data.get("timeout")) or end_reason == "timeout":
            counts["timeout"] += 1
        if core._truthy_flag(data.get("illegal_move")) or end_reason == "illegal_move":
            counts["illegal_move"] += 1
        if data.get("exception") or end_reason == "exception":
            counts["exception"] += 1
    return {
        "scope": "input_data_runs_excluding_worker",
        "denominator": denominator,
        "counts": counts,
        "rates": {
            name: {"numerator": value, "denominator": denominator, "rate": value / denominator if denominator else None}
            for name, value in counts.items()
        },
    }


def _warning(code: str, message: str, run_id: str | None = None) -> dict:
    item = {"code": code, "message": message, "severity": "warning"}
    if run_id:
        item["run_id"] = run_id
    return item


def _side_timing(side: str, data: dict, moves: list | None, decisions: list | None, run_id: str) -> tuple[dict, list[dict]]:
    warnings: list[dict] = []
    side_moves = (
        [(index + 1, step) for index, step in enumerate(moves)
         if isinstance(step, dict) and step.get("side") == side and step.get("kind") != "opening"]
        if isinstance(moves, list)
        else []
    )
    side_decisions = (
        [step for step in decisions if isinstance(step, dict) and step.get("side") == side]
        if isinstance(decisions, list)
        else []
    )

    by_ply: dict[int, dict] = {}
    plain_decisions: list[dict] = []
    for step in side_decisions:
        ply = core.as_int(step.get("ply"))
        if ply is None:
            plain_decisions.append(step)
        else:
            by_ply.setdefault(ply, step)

    steps: list[dict] = []
    missing_steps = 0
    plain_index = 0
    for ply, step in side_moves:
        elapsed = core.numeric(step.get("elapsed_seconds"))
        origin = "moves"
        if elapsed is None:
            decision = by_ply.get(ply)
            if decision is None and plain_index < len(plain_decisions):
                decision = plain_decisions[plain_index]
                plain_index += 1
            if decision is not None:
                elapsed = core.numeric(decision.get("elapsed_seconds"))
                origin = "decisions_matched"
        if elapsed is None:
            missing_steps += 1
        else:
            steps.append({"ply": ply, "elapsed": elapsed, "origin": origin})

    if moves is None:
        if side_decisions:
            def sort_key(item):
                index, step = item
                ply = core.as_int(step.get("ply"))
                return (ply is None, ply if ply is not None else index)

            for index, step in sorted(enumerate(side_decisions), key=sort_key):
                elapsed = core.numeric(step.get("elapsed_seconds"))
                if elapsed is None:
                    missing_steps += 1
                    continue
                ply = core.as_int(step.get("ply"))
                steps.append({"ply": ply if ply is not None else index + 1, "elapsed": elapsed, "origin": "decisions"})
            warnings.append(
                _warning(
                    "legacy_decisions_only",
                    f"{side} 没有 moves，按 decisions 作为逐步耗时样本（遗留格式）",
                    run_id,
                )
            )
        else:
            warnings.append(_warning("no_step_data", f"{side} 没有 moves/decisions 逐步耗时", run_id))
    elif side_moves and missing_steps:
        warnings.append(
            _warning(
                "missing_step_elapsed",
                f"{side} 有 {missing_steps} 步缺少耗时，未按 0 计入样本",
                run_id,
            )
        )

    total = core.numeric(data.get(f"{side}_elapsed_seconds"))
    source = "side_total" if total is not None else None
    if total is None:
        if moves is not None and side_moves and missing_steps == 0 and steps:
            total = sum(step["elapsed"] for step in steps)
            source = "moves_sum"
            warnings.append(
                _warning("elapsed_from_moves", f"{side} 缺少总耗时，用 moves 求和重建", run_id)
            )
        elif moves is None and steps:
            total = sum(step["elapsed"] for step in steps)
            source = "decisions_sum"
            warnings.append(
                _warning("elapsed_from_decisions", f"{side} 缺少总耗时，用 decisions 求和重建", run_id)
            )
        else:
            warnings.append(
                _warning("missing_game_elapsed", f"{side} 缺少总耗时，未按 0 填充", run_id)
            )

    depth_values: list[float] = []
    nodes_total = 0.0
    nodes_elapsed = 0.0
    nodes_decisions = 0
    telemetry_missing = 0
    step_by_ply = {step["ply"]: step["elapsed"] for step in steps}
    for step in side_decisions:
        depth = core.numeric(step.get("completed_depth"))
        if depth is not None:
            depth_values.append(depth)
        nodes = core.numeric(step.get("nodes"))
        if nodes is None or nodes < 0:
            continue
        elapsed = core.numeric(step.get("elapsed_seconds"))
        if elapsed is None:
            ply = core.as_int(step.get("ply"))
            if ply is not None:
                elapsed = step_by_ply.get(ply)
        if elapsed is None or elapsed <= 0:
            telemetry_missing += 1
            continue
        nodes_total += nodes
        nodes_elapsed += elapsed
        nodes_decisions += 1
    if telemetry_missing:
        warnings.append(
            _warning(
                "telemetry_missing_elapsed",
                f"{side} 有 {telemetry_missing} 条带 nodes 的决策缺少可用耗时，未计入吞吐",
                run_id,
            )
        )

    return (
        {
            "steps": steps,
            "missing_steps": missing_steps,
            "total": total,
            "source": source,
            "depth_values": depth_values,
            "nodes_total": nodes_total,
            "nodes_elapsed": nodes_elapsed,
            "nodes_decisions": nodes_decisions,
            "telemetry_missing": telemetry_missing,
        },
        warnings,
    )


def _extract_run(entry: dict, protocol: dict) -> tuple[dict | None, list[dict]]:
    run_id = entry.get("run_id") or "unknown"
    if entry.get("error") == "missing_file":
        return None, [_warning("missing_run", f"缺少 run 文件：{entry.get('path')}", run_id)]
    if entry.get("error"):
        return None, [
            _warning("bad_json_run", f"run 文件不可用：{entry.get('error_detail') or entry.get('error')}", run_id)
        ]

    data = entry.get("data")
    if not isinstance(data, dict):
        return None, [_warning("bad_json_run", "run 文件内容不是 JSON 对象", run_id)]
    run_id = data.get("experiment_id") if isinstance(data.get("experiment_id"), str) else run_id

    players = data.get("players") if isinstance(data.get("players"), dict) else {}
    if not all(isinstance(players.get(side), str) and players.get(side) for side in SIDES):
        return None, [_warning("missing_players", "run 缺少 players.attacker/defender", run_id)]
    if any(players.get(side) == "human" for side in SIDES):
        return None, [_warning("human_run", "人机对局没有机器人计时样本，已跳过", run_id)]

    end_reason = data.get("end_reason")
    if not isinstance(end_reason, str):
        end_reason = "" if end_reason is None else str(end_reason)
    result = data.get("result")
    if end_reason in core.WORKER_REASONS or result == "error":
        return None, [
            _warning(
                "worker_run_skipped",
                f"end_reason={end_reason!r} / result={result!r} 属于调度或 worker 失败，"
                "不作为机器人超时或计时样本",
                run_id,
            )
        ]

    budget = core.numeric(data.get("budget_seconds"))
    budget_source = "run"
    if budget is None:
        budget = core.numeric(protocol.get("per_player_time_budget_seconds"))
        budget_source = "protocol"
    if budget is None:
        budget = 60.0
        budget_source = "fallback"

    moves = data.get("moves")
    if moves is not None and not isinstance(moves, list):
        moves = None
    decisions = data.get("decisions")
    if decisions is not None and not isinstance(decisions, list):
        decisions = None

    run_report = {
        "run_id": run_id,
        "path": str(entry.get("path")),
        "batch_id": entry.get("batch_key") or (data.get("batch_id") if isinstance(data.get("batch_id"), str) else None),
        "seed": core.as_int(data.get("seed")),
        "opening_id": data.get("opening_id") if isinstance(data.get("opening_id"), str) else "standard",
        "result": result if isinstance(result, str) else None,
        "end_reason": end_reason,
        "players": {side: players.get(side) for side in SIDES},
        "budget_seconds": budget,
        "budget_source": budget_source,
        "elapsed": {},
        "elapsed_sources": {},
        "steps": {},
        "missing_steps": {},
        "side_move_counts": {},
        "telemetry": {},
        "timeout": core._truthy_flag(data.get("timeout")) or end_reason == "timeout",
        "illegal_move": core._truthy_flag(data.get("illegal_move")) or end_reason == "illegal_move",
        "exception": bool(data.get("exception")) or end_reason == "exception",
        "warnings": [],
    }

    warnings: list[dict] = []
    if data.get("opening_id") is None:
        warnings.append(_warning("opening_defaulted", "run 未记录 opening_id，按 standard 标注", run_id))
    if result not in core.WINNER_FOR_RESULT and result != "error":
        warnings.append(_warning("incomplete_run", f"result={result!r}，仍按已有记录分析计时", run_id))
    for message in core.move_alignment_issues(data):
        warnings.append(_warning("move_alignment", message, run_id))

    for side in SIDES:
        timing, side_warnings = _side_timing(side, data, moves, decisions, run_id)
        run_report["elapsed"][side] = timing["total"]
        run_report["elapsed_sources"][side] = timing["source"]
        run_report["steps"][side] = timing["steps"]
        run_report["missing_steps"][side] = timing["missing_steps"]
        run_report["side_move_counts"][side] = (
            len([step for step in moves if isinstance(step, dict) and step.get("side") == side])
            if isinstance(moves, list)
            else 0
        )
        run_report["telemetry"][side] = {
            "completed_depth": core.summary_stats(timing["depth_values"]),
            "depth_values": timing["depth_values"],
            "nodes_total": timing["nodes_total"],
            "elapsed_seconds": timing["nodes_elapsed"],
            "decisions_with_nodes": timing["nodes_decisions"],
            "nodes_per_second": (
                timing["nodes_total"] / timing["nodes_elapsed"] if timing["nodes_elapsed"] > 0 else None
            ),
            "missing_elapsed": timing["telemetry_missing"],
        }
        warnings.extend(side_warnings)
    run_report["warnings"] = warnings
    return run_report, warnings


def _build_groups(runs: list[dict], versions: set[str], roles: set[str]) -> list[dict]:
    groups: dict[tuple, dict] = {}
    for run in runs:
        for side in SIDES:
            version = run["players"].get(side) or "unknown"
            if not _side_matches(version, side, versions, roles):
                continue
            key = (side, version)
            group = groups.get(key)
            if group is None:
                group = {
                    "side": side,
                    "version": version,
                    "runs": set(),
                    "steps": [],
                    "missing_steps": 0,
                    "games": [],
                    "missing_games": 0,
                    "remaining": [],
                    "budgets": set(),
                    "over_budget": 0,
                    "depth_values": [],
                    "nodes_total": 0.0,
                    "nodes_elapsed": 0.0,
                    "nodes_decisions": 0,
                    "telemetry_missing": 0,
                }
                groups[key] = group
            group["runs"].add(run["run_id"])
            group["steps"].extend(step["elapsed"] for step in run["steps"][side])
            group["missing_steps"] += run["missing_steps"][side]
            total = run["elapsed"][side]
            if total is None:
                group["missing_games"] += 1
            else:
                group["games"].append(total)
                budget = run["budget_seconds"]
                group["budgets"].add(budget)
                remaining = budget - total
                group["remaining"].append(remaining)
                if remaining < 0:
                    group["over_budget"] += 1
            telemetry = run["telemetry"][side]
            group["depth_values"].extend(telemetry.get("depth_values") or [])
            group["nodes_total"] += telemetry.get("nodes_total") or 0.0
            group["nodes_elapsed"] += telemetry.get("elapsed_seconds") or 0.0
            group["nodes_decisions"] += telemetry.get("decisions_with_nodes") or 0
            group["telemetry_missing"] += telemetry.get("missing_elapsed") or 0

    output = []
    for group in sorted(groups.values(), key=lambda item: (item["side"], item["version"])):
        step_summary = core.summary_stats(group["steps"])
        step_summary["missing"] = group["missing_steps"]
        game_summary = core.summary_stats(group["games"])
        game_summary["missing"] = group["missing_games"]
        remaining_summary = core.summary_stats(group["remaining"])
        output.append(
            {
                "side": group["side"],
                "version": group["version"],
                "runs": len(group["runs"]),
                "step": step_summary,
                "game": game_summary,
                "budget": {
                    "seconds": sorted(group["budgets"]),
                    "remaining": remaining_summary,
                    "over_budget_games": group["over_budget"],
                },
                "telemetry": {
                    "depth": core.summary_stats(group["depth_values"]),
                    "nodes_total": group["nodes_total"],
                    "elapsed_seconds": group["nodes_elapsed"],
                    "decisions_with_nodes": group["nodes_decisions"],
                    "nodes_per_second": (
                        group["nodes_total"] / group["nodes_elapsed"] if group["nodes_elapsed"] > 0 else None
                    ),
                    "missing_elapsed": group["telemetry_missing"],
                },
            }
        )
    return output


def _build_report(
    targets,
    data_root: Path,
    slowest: int,
    versions: list[str] | None = None,
    roles: list[str] | None = None,
) -> dict:
    protocol = core.load_protocol()
    load = core.load_inputs(targets, data_root)
    runs: list[dict] = []
    warnings: list[dict] = []
    for entry in load["runs"]:
        run, run_warnings = _extract_run(entry, protocol)
        warnings.extend(run_warnings)
        if run is not None:
            runs.append(run)

    version_filter = set(versions or [])
    role_filter = set(roles or [])
    filtered = bool(version_filter or role_filter)
    selected_runs = [
        run
        for run in runs
        if any(
            _side_matches(run["players"].get(side), side, version_filter, role_filter)
            for side in SIDES
        )
    ]
    if filtered and not selected_runs:
        warnings.append(_warning("filter_no_match", "过滤条件没有匹配任何 run 或攻守侧"))

    groups = _build_groups(selected_runs, version_filter, role_filter)
    step_records = []
    for run in selected_runs:
        for side in SIDES:
            version = run["players"].get(side) or "unknown"
            if not _side_matches(version, side, version_filter, role_filter):
                continue
            for step in run["steps"][side]:
                step_records.append(
                    {
                        "run_id": run["run_id"],
                        "batch_id": run["batch_id"],
                        "ply": step["ply"],
                        "side": side,
                        "version": version,
                        "elapsed_seconds": step["elapsed"],
                        "origin": step["origin"],
                    }
                )
    step_records.sort(key=lambda item: (-item["elapsed_seconds"], item["run_id"], item["ply"]))
    slowest_steps = step_records[:slowest] if slowest > 0 else []

    total_steps = sum(
        len(run["steps"][side])
        for run in selected_runs
        for side in SIDES
        if _side_matches(run["players"].get(side), side, version_filter, role_filter)
    )
    game_samples = sum(
        1
        for run in selected_runs
        for side in SIDES
        if _side_matches(run["players"].get(side), side, version_filter, role_filter)
        and run["elapsed"][side] is not None
    )
    over_budget = sum(group["budget"]["over_budget_games"] for group in groups)
    report = {
        "tool": "timer",
        "targets": load["targets"],
        "input_run_paths": sorted(
            {str(entry["path"]) for entry in load["runs"] if entry.get("path") is not None}
        ),
        "runs": selected_runs,
        "groups": groups,
        "slowest_steps": slowest_steps,
        "filter": {
            "versions": sorted(version_filter),
            "roles": sorted(role_filter),
            "active": filtered,
            "matched_runs": len(selected_runs),
        },
        "summary": {
            "runs_analyzed": len(runs),
            "runs_selected": len(selected_runs),
            "steps_measured": total_steps,
            "game_side_samples": game_samples,
            "timeouts": sum(1 for run in selected_runs if run["timeout"]),
            "over_budget_sides": over_budget,
            "warnings": len(warnings),
        },
        "reliability": _reliability(load["runs"]),
        "issues": load["issues"],
        "warnings": warnings,
        "assumptions": [
            "逐步耗时优先取 moves[].elapsed_seconds；缺失时按 (side, ply) 用 decisions 补齐，不重复累计。",
            "只有 run 完全没有 moves 时，才把 decisions 当作逐步样本，并标记为遗留格式。",
            "每局总耗时优先取 attacker/defender_elapsed_seconds；缺失时才用完整逐步样本求和重建。",
            "预算优先取 run.budget_seconds，其次 protocol.json 的 per_player_time_budget_seconds。",
            "缺失耗时保持缺失，不按 0 填充；调度/worker 失败 run 不进入计时样本。",
            "P50/P95/P99 使用线性插值，位置 (n-1)*p/100。",
            "--version/--role 只筛计时分组与最慢步；全局可靠性始终按输入 run 统计。",
        ],
    }
    return report


def export_csv(report: dict, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = (
        "run_id",
        "batch_id",
        "seed",
        "opening_id",
        "side",
        "version",
        "steps",
        "step_mean_seconds",
        "step_p95_seconds",
        "game_elapsed_seconds",
        "budget_seconds",
        "budget_remaining_seconds",
        "elapsed_source",
        "timeout",
        "illegal_move",
        "exception",
    )
    versions = set((report.get("filter") or {}).get("versions") or [])
    roles = set((report.get("filter") or {}).get("roles") or [])
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for run in report["runs"]:
            for side in SIDES:
                version = run["players"].get(side) or "unknown"
                if not _side_matches(version, side, versions, roles):
                    continue
                step_summary = core.summary_stats([step["elapsed"] for step in run["steps"][side]])
                total = run["elapsed"][side]
                budget = run["budget_seconds"]
                row = {
                    "run_id": run["run_id"],
                    "batch_id": run.get("batch_id") or "",
                    "seed": run.get("seed") if run.get("seed") is not None else "",
                    "opening_id": run.get("opening_id") or "",
                    "side": side,
                    "version": version,
                    "steps": step_summary.get("n", 0),
                    "step_mean_seconds": step_summary.get("mean", ""),
                    "step_p95_seconds": step_summary.get("p95", ""),
                    "game_elapsed_seconds": total if total is not None else "",
                    "budget_seconds": budget,
                    "budget_remaining_seconds": budget - total if total is not None else "",
                    "elapsed_source": run["elapsed_sources"].get(side) or "",
                    "timeout": run["timeout"],
                    "illegal_move": run["illegal_move"],
                    "exception": run["exception"],
                }
                writer.writerow({key: core._csv_safe(value) for key, value in row.items()})


def _metric_row(label: str, summary: dict) -> list[str]:
    return [
        label,
        str(summary.get("n", 0)),
        _fmt(summary.get("mean")),
        _fmt(summary.get("p50")),
        _fmt(summary.get("p95")),
        _fmt(summary.get("p99")),
        _fmt(summary.get("max")),
        str(summary.get("missing", 0)),
    ]


def render_markdown(report: dict) -> str:
    lines = ["# Tablut 计时分析", ""]
    lines.append(
        f"- 输入 run：{report['summary']['runs_analyzed']}；选中 run：{report['summary']['runs_selected']}；"
        f"逐步样本：{report['summary']['steps_measured']}；每局侧样本：{report['summary']['game_side_samples']}；"
        f"超时 run：{report['summary']['timeouts']}；超预算侧：{report['summary']['over_budget_sides']}。"
    )
    filter_info = report.get("filter") or {}
    if filter_info.get("active"):
        lines.append(
            f"- 过滤：version={filter_info.get('versions') or '全部'}，"
            f"role={filter_info.get('roles') or '全部'}；只影响分组计时、最慢步和运行清单。"
        )
    lines.append("")

    lines.append("## 输入")
    input_rows = [
        [item.get("target"), item.get("kind") or "-", item.get("path") or "-"]
        for item in report["targets"]
    ]
    lines.append(_md_table(("目标", "类型", "路径"), input_rows))
    lines.append("")

    reliability = report.get("reliability") or {}
    if reliability:
        lines.append("## 全局可靠性（输入级，未按过滤条件缩小；worker 失败除外）")
        rows = []
        for name, label in (("timeout", "超时"), ("illegal_move", "非法走法"), ("exception", "异常")):
            item = reliability["rates"][name]
            rows.append([label, item["numerator"], item["denominator"], _fmt(item["rate"])])
        lines.append(_md_table(("指标", "分子", "分母", "比例"), rows))
        lines.append("- worker/调度失败 run 已跳过，不计入上述分母。")
        lines.append("")

    lines.append("## 分组计时（攻守 + 版本）")
    if not report["groups"]:
        lines.append("没有匹配过滤条件的计时样本。" if filter_info.get("active") else "没有可分析的计时样本。")
        lines.append("")
    for group in report["groups"]:
        lines.append(f"### {group['side']} · {group['version']}")
        lines.append(
            _md_table(
                ("指标", "样本数", "均值(s)", "P50(s)", "P95(s)", "P99(s)", "最大(s)", "缺失"),
                [
                    _metric_row("每步耗时", group["step"]),
                    _metric_row("每局总耗时", group["game"]),
                ],
            )
        )
        budget = group["budget"]
        remaining = budget["remaining"]
        budget_text = ", ".join(f"{value:g}" for value in budget["seconds"]) or "-"
        lines.append(
            f"- 预算：{budget_text}s；剩余样本 {remaining.get('n', 0)}，"
            f"均值 {_fmt(remaining.get('mean'))}s，最小 {_fmt(remaining.get('min'))}s，"
            f"超预算 {budget['over_budget_games']} 局。"
        )
        telemetry = group["telemetry"]
        depth = telemetry.get("depth") or {}
        if depth.get("n"):
            lines.append(
                f"- 遥测：完成深度 n={depth['n']}，均值 {_fmt(depth.get('mean'))}，"
                f"P95 {_fmt(depth.get('p95'))}，最大 {_fmt(depth.get('max'))}；"
                f"吞吐 {_fmt(telemetry.get('nodes_per_second'))} nodes/s"
                f"（{telemetry.get('decisions_with_nodes')} 条有节点记录的决策）。"
            )
        else:
            lines.append("- 遥测：没有可用的完成深度/节点记录。")
        lines.append("")

    lines.append("## 最慢步")
    if report["slowest_steps"]:
        rows = [
            [
                index,
                _fmt(step["elapsed_seconds"]),
                step.get("batch_id") or "-",
                step["run_id"],
                step["ply"],
                step["side"],
                step["version"],
                step["origin"],
            ]
            for index, step in enumerate(report["slowest_steps"], 1)
        ]
        lines.append(
            _md_table(("排序", "用时(s)", "批次", "run ID", "ply", "攻守", "版本", "来源"), rows)
        )
    else:
        lines.append("没有逐步耗时样本。")
    lines.append("")

    lines.append("## 运行清单")
    if report["runs"]:
        rows = []
        for run in report["runs"]:
            rows.append(
                [
                    run["run_id"],
                    run.get("batch_id") or "-",
                    run.get("seed") if run.get("seed") is not None else "-",
                    run["opening_id"],
                    run.get("result") or "-",
                    _fmt(run["elapsed"]["attacker"]),
                    run["elapsed_sources"]["attacker"] or "-",
                    _fmt(run["elapsed"]["defender"]),
                    run["elapsed_sources"]["defender"] or "-",
                    f"{len(run['steps']['attacker'])}/{len(run['steps']['defender'])}",
                    len(run.get("warnings") or []),
                ]
            )
        lines.append(
            _md_table(
                (
                    "run ID",
                    "批次",
                    "seed",
                    "opening",
                    "结果",
                    "攻方(s)",
                    "攻方来源",
                    "守方(s)",
                    "守方来源",
                    "步样本(攻/守)",
                    "警告",
                ),
                rows,
            )
        )
    else:
        lines.append("没有可分析的 run。")
    lines.append("")

    lines.append("## 数据质量")
    if report["issues"]:
        for item in report["issues"]:
            lines.append(f"- [{item.get('severity')}] {item.get('code')}: {item.get('message')}")
    if report["warnings"]:
        for item in report["warnings"]:
            location = f"（{item['run_id']}）" if item.get("run_id") else ""
            lines.append(f"- {item['code']}{location}: {item['message']}")
    if not report["issues"] and not report["warnings"]:
        lines.append("未发现缺失或遗留格式问题。")
    lines.append("")

    lines.append("## 计时假设")
    for assumption in report["assumptions"]:
        lines.append(f"- {assumption}")
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="分析已有 Tablut 批次 / run 的逐步与整局计时。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("targets", nargs="*", help="batch ID、run ID 或 JSON 路径；省略时分析 data/batches，再退回 data/runs")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown", help="输出格式")
    parser.add_argument("--data-dir", type=Path, default=core.DEFAULT_DATA_DIR, help="data 目录")
    parser.add_argument("--slowest", type=int, default=10, help="最慢步显示条数；0 表示不显示")
    parser.add_argument("--version", action="append", dest="versions", help="只统计该机器人版本；可重复")
    parser.add_argument("--role", action="append", choices=("attacker", "defender"), dest="roles", help="只统计该攻守侧；可重复")
    parser.add_argument("--output", type=Path, help="写入文件而不是标准输出")
    parser.add_argument("--export-csv", type=Path, help="导出选中 run/侧的计时表")
    args = parser.parse_args(argv)

    if args.slowest < 0:
        parser.error("--slowest 不能为负数")

    targets = args.targets or _discover_targets(args.data_dir)
    if not targets:
        print("timer: 未指定输入，且 data/batches、data/runs 下没有 JSON。", file=sys.stderr)
        return 1

    report = _build_report(
        targets,
        args.data_dir,
        args.slowest,
        versions=args.versions,
        roles=args.roles,
    )

    input_paths = _input_paths(report)
    for label, path in (("--output", args.output), ("--export-csv", args.export_csv)):
        if path is not None and Path(path).resolve() in input_paths:
            print(f"timer: {label} 指向输入 batch/run，拒绝覆盖：{path}", file=sys.stderr)
            return 1

    if args.export_csv:
        try:
            export_csv(report, args.export_csv)
        except OSError as exc:
            print(f"timer: 无法导出 CSV：{exc}", file=sys.stderr)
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
            print(f"timer: 无法写入输出文件：{exc}", file=sys.stderr)
            return 1
    else:
        print(text)

    fatal_codes = {"input_not_found", "input_bad_json", "unsupported_json"}
    fatal = any(
        item.get("severity") == "error" and item.get("code") in fatal_codes
        for item in report["issues"]
    )
    if fatal:
        for item in report["issues"]:
            if item.get("code") in fatal_codes:
                print(f"timer: {item['code']}: {item['message']}", file=sys.stderr)
    if report["summary"]["warnings"]:
        print(f"timer: {report['summary']['warnings']} 条数据质量提示，详见输出。", file=sys.stderr)
    if report["filter"]["active"] and report["filter"]["matched_runs"] == 0:
        print("timer: --version/--role 未匹配任何 run 或攻守侧。", file=sys.stderr)
        return 1
    if fatal or not report["runs"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
