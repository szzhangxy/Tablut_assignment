"""Run and summarize reproducible batches through the observer's course referee."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from math import ceil
from pathlib import Path
import random
from statistics import mean, median
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "observer"))
from records import RUNS_DIR, current_time, load_run, resolve_version, save_json
from server import TASKS, batch_path, execute_batch


def percentile(values, fraction):
    if values:
        return sorted(values)[max(0, ceil(len(values) * fraction) - 1)]
    return None


def paired_interval(values):
    if len(values) < 2:
        return None
    rng = random.Random(8311)
    samples = [mean(rng.choices(values, k=len(values))) for _ in range(4000)]
    return [percentile(samples, 0.025), percentile(samples, 0.975)]


def points(result, side):
    return 0.5 if result == "draw" else float(result == f"{side}_win")


def summarize_roles(roles):
    role_stats = {}
    for side, rows in sorted(roles.items()):
        scores = [score for score, _ in rows]
        elapsed = [seconds for _, seconds in rows if seconds is not None]
        role_stats[side] = {
            "games": len(scores), "win_draw_loss": [scores.count(value) for value in (1, 0.5, 0)],
            "points": sum(scores) * 2, "score_rate": mean(scores),
            "elapsed_mean_seconds": mean(elapsed) if elapsed else None,
            "elapsed_median_seconds": median(elapsed) if elapsed else None,
            "elapsed_p95_seconds": percentile(elapsed, 0.95),
            "elapsed_max_seconds": max(elapsed, default=None),
        }
    return role_stats


def summarize(task):
    completed = []
    for index, game in enumerate(task["schedule"], 1):
        run_id = f"{task['id']}-{index:05}"
        if (RUNS_DIR / f"{run_id}.json").is_file():
            run = load_run(run_id)
            completed.append((game, run))

    faults = Counter()
    series = defaultdict(list)
    for game, run in completed:
        faults.update([run["end_reason"]])
        if run["result"] in ("attacker_win", "defender_win", "draw"):
            versions = tuple(sorted((game["attacker"], game["defender"])))
            series[versions].append((game, run))

    matchups = []
    for (version, opponent), games in sorted(series.items()):
        overall = []
        by_pair = defaultdict(list)
        roles = defaultdict(list)
        opponent_roles = defaultdict(list)
        for game, run in games:
            side = "attacker" if game["attacker"] == version else "defender"
            other_side = "defender" if side == "attacker" else "attacker"
            score = points(run["result"], side)
            overall.append(score)
            roles[side].append((score, run.get(f"{side}_elapsed_seconds")))
            opponent_roles[other_side].append((1 - score, run.get(f"{other_side}_elapsed_seconds")))
            by_pair[(game["seed"], run["opening_id"])].append((side, score))
        pairs = [mean(score for _, score in group) for group in by_pair.values()
                 if len(group) == 2 and group[0][0] != group[1][0]]
        matchups.append({"version": version, "opponent": opponent, "score_rate": mean(overall),
                         "paired_groups": len(pairs), "paired_score_interval_95": paired_interval(pairs),
                         "roles": summarize_roles(roles), "opponent_roles": summarize_roles(opponent_roles)})

    return {"batch_id": task["id"], "planned_games": len(task["schedule"]),
            "recorded_games": len(completed), "end_reasons": dict(faults),
            "max_plies": max((run.get("plies", 0) for _, run in completed), default=0),
            "matchups": matchups}


def make_schedule(args):
    if args.single:
        return [{"attacker": args.single[0], "defender": args.single[1], "seed": args.seed}]
    return [{"attacker": first, "defender": second, "seed": seed}
            for attacker, defender in combinations(args.versions, 2)
            for seed in range(args.seed, args.seed + args.pairs)
            for first, second in ((attacker, defender), (defender, attacker))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_id", help="Unique identifier starting with batch-")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--versions", nargs="+", metavar="VERSION", help="Each pair plays both roles")
    mode.add_argument("--single", nargs=2, metavar=("ATTACKER", "DEFENDER"))
    mode.add_argument("--summary", action="store_true", help="Read results without running games")
    parser.add_argument("--seed", type=int, default=42000)
    parser.add_argument("--pairs", type=int, default=20)
    args = parser.parse_args()
    path = batch_path(args.batch_id)
    if args.summary:
        print(json.dumps(summarize(json.loads(path.read_text(encoding="utf-8"))), indent=2))
        return
    if args.versions and (len(set(args.versions)) != len(args.versions) or len(args.versions) < 2):
        parser.error("--versions requires at least two distinct version IDs")
    if args.single and args.single[0] == args.single[1]:
        parser.error("--single requires distinct version IDs for the two roles")
    if args.pairs < 1 or args.seed < 0:
        parser.error("--pairs must be positive and --seed must be nonnegative")
    schedule = make_schedule(args) if args.versions or args.single else None
    if path.exists():
        task = json.loads(path.read_text(encoding="utf-8"))
        if schedule is not None and schedule != task["schedule"]:
            parser.error("This batch ID already has a different schedule")
        if task["status"] == "running":
            parser.error("Use the observer recovery flow to resume an interrupted running batch")
    elif schedule is not None:
        version_ids = {game[side] for game in schedule for side in ("attacker", "defender")}
        task = {"id": args.batch_id, "created_at": current_time(), "schedule": schedule,
                "opening_id": "standard", "status": "queued", "results": [],
                "completed_games": 0, "total_games": len(schedule),
                "version_hashes": {version: resolve_version(version)["sha256"] for version in sorted(version_ids)}}
        save_json(path, task)
    else:
        parser.error("A new batch needs --versions or --single")
    if task["status"] != "completed":
        TASKS[args.batch_id] = task
        execute_batch(args.batch_id)
    print(json.dumps(summarize(task), indent=2))
    if task["status"] != "completed" or any(run["result"] == "error" for run in task["results"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
