"""把 arena 批次的成绩与"深度/用时"机制指标合成一张验收表。

``arena.py --summary`` 只给比分、故障与裁判侧用时；完成深度藏在每个 run 的
``decisions`` 遥测里（``completed_depth``）。Phase 2 的门控要同时看这两类证据，
所以这里把两边读在一起，并按"版本 × 攻守"聚合。

用法（仓库根目录）::

    py -3.12 -B experiments/v5_report.py batch-v5-p2-even100-20261205 --format md
    py -3.12 -B experiments/v5_report.py batch-a batch-b --format json --out data/v5/e1.json

口径说明：

* **比分区**直接复用 ``arena.summarize``，不另算一遍，避免两处口径漂移；
* **深度区**只统计 ``decisions`` 里带 ``completed_depth`` 的决策（异常兜底步不进均值），
  并按版本聚合，所以"版本对版本"的深度比较与"整批"的深度不再混淆；
* 用时一律取**裁判侧**记录（``attacker_elapsed_seconds`` / ``defender_elapsed_seconds``），
  因为那才是 60 秒红线真正计量的东西。
"""

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
sys.path.insert(0, str(PROJECT_ROOT / "tools" / "observer"))

import arena as arena_module  # noqa: E402

BATCHES_DIR = PROJECT_ROOT / "data" / "batches"
RUNS_DIR = PROJECT_ROOT / "data" / "runs"


def percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    rank = max(1, int(round(fraction / 100.0 * len(ordered))))
    return ordered[min(rank, len(ordered)) - 1]


def load_batch(batch_id):
    path = BATCHES_DIR / (batch_id if batch_id.endswith(".json") else batch_id + ".json")
    if not path.is_file():
        raise SystemExit("找不到批次：%s" % path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_run(run_id):
    path = RUNS_DIR / (str(run_id) + ".json")
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def version_of(players, side):
    entry = (players or {}).get(side)
    if isinstance(entry, dict):
        return entry.get("id") or entry.get("version")
    return entry


def mechanism_stats(batch):
    """按"版本 × 角色"聚合深度与裁判侧用时。"""
    depth = defaultdict(list)
    elapsed = defaultdict(list)
    by_role_depth = defaultdict(list)
    for record in batch.get("results") or []:
        run = load_run(record.get("id"))
        if run is None:
            continue
        players = run.get("players") or {}
        for side_key in ("attacker", "defender"):
            version = version_of(players, side_key)
            if not version:
                continue
            value = record.get(side_key + "_elapsed_seconds")
            if isinstance(value, (int, float)):
                elapsed[version].append(float(value))
            for decision in run.get("decisions") or []:
                if decision.get("side") != side_key:
                    continue
                completed = decision.get("completed_depth")
                if isinstance(completed, int):
                    depth[version].append(completed)
                    by_role_depth[(version, side_key)].append(completed)
    summary = {}
    for version in sorted(set(depth) | set(elapsed)):
        values = depth.get(version) or []
        times = elapsed.get(version) or []
        entry = {
            "decisions": len(values),
            "depth_mean": round(statistics.fmean(values), 3) if values else None,
            "depth_p95": percentile(values, 95) if values else None,
            "depth_min": min(values) if values else None,
            "depth_max": max(values) if values else None,
            "side_elapsed_mean": round(statistics.fmean(times), 2) if times else None,
            "side_elapsed_p95": round(percentile(times, 95), 2) if times else None,
            "side_elapsed_max": round(max(times), 2) if times else None,
            "side_elapsed_over_53": sum(1 for value in times if value > 53.0),
            "side_elapsed_over_42": sum(1 for value in times if value > 42.0),
        }
        for role in ("attacker", "defender"):
            role_values = by_role_depth.get((version, role)) or []
            entry["depth_" + role] = (round(statistics.fmean(role_values), 3)
                                      if role_values else None)
        summary[version] = entry
    return summary


def collect(batch_id):
    batch = load_batch(batch_id)
    return {
        "batch_id": batch_id,
        "planned_games": len(batch.get("schedule") or []),
        "recorded_games": len(batch.get("results") or []),
        "status": batch.get("status"),
        "arena": arena_module.summarize(batch),
        "mechanism": mechanism_stats(batch),
    }


def format_markdown(report):
    lines = ["### %s" % report["batch_id"],
             "计划 %d 局 / 已记录 %d 局 / 状态 %s"
             % (report["planned_games"], report["recorded_games"], report["status"]), ""]
    scores = report["arena"]["matchups"]
    lines.append("| 版本 | 对手 | 得分率 | 配对 95% CI | 执攻 | 执守 |")
    lines.append("| --- | --- | ---: | --- | ---: | ---: |")
    for matchup in scores:
        roles = matchup["roles"]
        lines.append("| %s | %s | %.2f%% | %s | %.2f%% | %.2f%% |"
                     % (matchup["version"], matchup["opponent"],
                        100 * matchup["score_rate"],
                        "%.2f%%–%.2f%%" % (100 * matchup["paired_score_interval_95"][0],
                                           100 * matchup["paired_score_interval_95"][1]),
                        100 * roles["attacker"]["score_rate"],
                        100 * roles["defender"]["score_rate"]))
    faults = report["arena"]["faults"]
    lines.append("")
    lines.append("故障：%d 局，干净 %d，超时 %d，非法步 %d，异常 %d"
                 % (faults["games"], faults["clean"], faults["timeout"],
                    faults["illegal_move"], faults["exception"]))
    lines.append("")
    lines.append("| 版本 | 决策数 | 深度均值 | 深度 p95 | 深度 max | 执攻深度 | 执守深度 "
                 "| 每方用时均值 | p95 | max | >42s | >53s |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for version, entry in report["mechanism"].items():
        lines.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %d | %d |"
                     % (version, entry["decisions"], entry["depth_mean"], entry["depth_p95"],
                        entry["depth_max"], entry["depth_attacker"], entry["depth_defender"],
                        entry["side_elapsed_mean"], entry["side_elapsed_p95"],
                        entry["side_elapsed_max"], entry["side_elapsed_over_42"],
                        entry["side_elapsed_over_53"]))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("batches", nargs="+", help="一个或多个批次 ID")
    parser.add_argument("--format", choices=("md", "json"), default="md")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    reports = [collect(batch_id) for batch_id in args.batches]
    if args.format == "json":
        text = json.dumps(reports, ensure_ascii=False, indent=2)
    else:
        text = "\n\n".join(format_markdown(report) for report in reports)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print("written", args.out)
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
