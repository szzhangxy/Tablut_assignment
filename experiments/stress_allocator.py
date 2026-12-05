"""Phase 1 离线压力剖析：把历史最长对局逐手回放进一个新候选的 ``Player``。

问题：``arena.py`` 只能跑"完整一局"，拿不到"这一手在真实 60 秒时钟下花了多久、
还剩多少池子、停在几层"。本脚本把已记录的棋谱当作剧本，按真实顺序把一个候选
``Player`` 逐手问一遍，但**应用记录里的走法**（不采用候选自己的选择），因此：

* 局面序列与历史最长局完全一致（含 141/249 手的极端长局）；
* 每手都是真实墙钟调用，``elapsed`` 就是真实消耗；
* 决策遥测（``completed_depth`` / ``pool_seconds`` / ``soft/hard deadline``）直接
  来自候选自己的 ``decisions``，不重算。

用法（在仓库根目录）::

    py -3.12 -B experiments/stress_allocator.py --version zdh-v5-timev5 \
        --longest 1 --out data/v5/stress-timev5.json

    py -3.12 -B experiments/stress_allocator.py --version zdh-v5-timev5 \
        --run batch-xxx-00012 --run batch-xxx-00031

安全口径：脚本只读 ``data/runs``、只写 ``--out``；不启动子进程，不碰裁判，
所以不受 ``arena.py`` 的并发计时污染约束，但同一时刻仍然只跑一个。
"""

import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = PROJECT_ROOT / "data" / "runs"
VERSIONS_DIR = PROJECT_ROOT / "bots" / "versions"
BUDGET_SECONDS = 60.0


def iter_run_files():
    return sorted(RUNS_DIR.glob("*.json"))


def read_run(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def run_plies(record):
    """手数；``plies`` 缺失时退回 ``moves`` 长度（旧记录没有这个字段）。"""
    plies = record.get("plies")
    if isinstance(plies, int) and plies > 0:
        return plies
    return len(record.get("moves") or [])


def select_longest(count, minimum_plies=0, side=None):
    """按手数取最长的 ``count`` 局；``side`` 只要那一方手数够多的局。"""
    scored = []
    for path in iter_run_files():
        try:
            record = read_run(path)
        except (OSError, json.JSONDecodeError):
            continue
        plies = run_plies(record)
        if plies < minimum_plies:
            continue
        moves = record.get("moves") or []
        if side:
            side_key = "attacker" if side == "a" else "defender"
            mine = sum(1 for step in moves if step.get("side") == side_key)
            scored.append((mine, plies, path))
        else:
            scored.append((plies, plies, path))
    scored.sort(reverse=True)
    return [path for _metric, _plies, path in scored[:count]]


def load_player(version_id, seed=None):
    module_path = (VERSIONS_DIR / version_id / "TeamXX.py").resolve()
    if not module_path.is_file():
        raise SystemExit("找不到候选源码：%s" % module_path)
    name = "stress_%s_%d" % (version_id.replace("-", "_"), time.time_ns())
    spec = importlib.util.spec_from_file_location(name, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    player = module.Player()
    if seed is not None and hasattr(player, "set_seed"):
        player.set_seed(seed)
    return player, module_path


def recorded_boards(record):
    """逐手的棋盘：``boards[0]`` 是标准初始局面，``boards[i]`` 是第 i 手之后。"""
    boards = record.get("boards") or []
    if not boards:
        raise SystemExit("记录里没有 boards 快照，无法离线回放")
    return [list(board) for board in boards]


def replay(record, player, module_path, label):
    """按记录走法逐手问 ``player``；返回逐手时间线与汇总。"""
    boards = recorded_boards(record)
    moves = record.get("moves") or []
    if len(boards) != len(moves) + 1:
        raise SystemExit("%s: boards 与 moves 数量不匹配（%d vs %d）"
                         % (label, len(boards), len(moves)))
    timeline = []
    per_side = {"attacker": [], "defender": []}
    for index, step in enumerate(moves):
        side_key = step.get("side")
        if side_key not in ("attacker", "defender"):
            continue
        side = side_key == "attacker"
        board = [row[:] for row in boards[index]]
        callback = player.play_attacker if side else player.play_defender
        before = len(getattr(player, "decisions", []) or [])
        start = time.perf_counter()
        try:
            callback(board)
        except Exception as error:                      # noqa: BLE001 - 记录即证据
            timeline.append({"ply": index + 1, "side": side_key,
                             "error": "%s: %s" % (type(error).__name__, error)})
            break
        elapsed = time.perf_counter() - start
        decisions = getattr(player, "decisions", []) or []
        decision = decisions[-1] if len(decisions) > before else {}
        time_control = decision.get("time_control") or {}
        timeline.append({
            "ply": index + 1,
            "side": side_key,
            "elapsed_seconds": round(elapsed, 4),
            "completed_depth": decision.get("completed_depth"),
            "nodes": decision.get("nodes"),
            "stop_reason": decision.get("stop_reason"),
            "pool_before": time_control.get("pool_seconds"),
            "alloc_seconds": time_control.get("soft_deadline_seconds"),
            "hard_seconds": time_control.get("hard_deadline_seconds"),
            "sampling_applied": (decision.get("sampling") or {}).get("applied"),
        })
        per_side[side_key].append(elapsed)
    summary = {}
    for side_key, values in per_side.items():
        if not values:
            continue
        summary[side_key] = {
            "moves": len(values),
            "total_seconds": round(sum(values), 3),
            "mean_seconds": round(statistics.fmean(values), 3),
            "p95_seconds": round(percentile(values, 95), 3),
            "max_seconds": round(max(values), 3),
            "budget_used_pct": round(100.0 * sum(values) / BUDGET_SECONDS, 1),
        }
    depths = [row["completed_depth"] for row in timeline
              if isinstance(row.get("completed_depth"), int)]
    if depths:
        summary["depth"] = {
            "mean": round(statistics.fmean(depths), 3),
            "p95": round(percentile(depths, 95), 3),
            "min": min(depths),
            "max": max(depths),
            "samples": len(depths),
        }
    summary["version_file"] = str(module_path)
    summary["over_budget_calls"] = sum(
        1 for values in per_side.values() for value in values
        if value > BUDGET_SECONDS)
    summary["tail_pool_floor"] = min(
        [row["pool_before"] for row in timeline
         if isinstance(row.get("pool_before"), (int, float))] or [None])
    summary["errors"] = [row for row in timeline if "error" in row]
    return {"label": label, "plies": len(moves), "timeline": timeline,
            "summary": summary}


def percentile(values, fraction):
    """不带插值的最近秩百分位；样本少时也比 ``quantiles`` 稳。"""
    ordered = sorted(values)
    if not ordered:
        return 0.0
    rank = max(1, int(round(fraction / 100.0 * len(ordered))))
    return ordered[min(rank, len(ordered)) - 1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", required=True, help="bots/versions 下的版本目录名")
    parser.add_argument("--run", action="append", default=[], help="指定 run ID（可重复）")
    parser.add_argument("--longest", type=int, default=0, help="改为取最长的 N 局")
    parser.add_argument("--side", choices=("a", "d"), default=None,
                        help="配合 --longest：按某一方的手数排序")
    parser.add_argument("--min-plies", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--max-plies", type=int, default=0,
                        help="截断回放的手数（用于快速冒烟；0 表示整局）")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.run:
        paths = [(RUNS_DIR / (run if run.endswith(".json") else run + ".json"))
                 for run in args.run]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise SystemExit("找不到记录：%s" % ", ".join(missing))
    elif args.longest:
        paths = select_longest(args.longest, args.min_plies, args.side)
        if not paths:
            raise SystemExit("没有满足条件的记录")
    else:
        raise SystemExit("需要 --run 或 --longest")

    player, module_path = load_player(args.version, args.seed)
    results = []
    for path in paths:
        record = read_run(path)
        if args.max_plies:
            record = dict(record)
            record["moves"] = record["moves"][:args.max_plies]
            record["boards"] = record["boards"][:args.max_plies + 1]
        player, module_path = load_player(args.version, args.seed)
        started = time.perf_counter()
        result = replay(record, player, module_path, path.stem)
        result["wall_seconds"] = round(time.perf_counter() - started, 2)
        results.append(result)
        print("== %-34s plies=%3d wall=%6.1fs" % (path.stem, result["plies"],
                                                  result["wall_seconds"]))
        for side_key in ("attacker", "defender"):
            side_summary = result["summary"].get(side_key)
            if not side_summary:
                continue
            print("   %-9s moves=%2d total=%6.2fs mean=%5.2fs p95=%5.2fs max=%5.2fs used=%5.1f%%"
                  % (side_key, side_summary["moves"], side_summary["total_seconds"],
                     side_summary["mean_seconds"], side_summary["p95_seconds"],
                     side_summary["max_seconds"], side_summary["budget_used_pct"]))
        depth = result["summary"].get("depth")
        if depth:
            print("   depth     mean=%.2f p95=%.1f min=%d max=%d samples=%d"
                  % (depth["mean"], depth["p95"], depth["min"], depth["max"],
                     depth["samples"]))
        print("   pool_floor=%s over_budget_calls=%d errors=%d"
              % (result["summary"]["tail_pool_floor"],
                 result["summary"]["over_budget_calls"],
                 len(result["summary"]["errors"])))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": args.version, "results": results}
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        print("written", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
