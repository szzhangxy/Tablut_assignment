"""Optimize native V4 evaluation weights with terminal-reward policy search."""

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
from pathlib import Path
import random
import re

import train_selfplay as rollout


VERSION = "zdh-v4-coeff-rl"
COEFFICIENTS = (
    "PD_WEIGHT", "ADJ_ATTACKER", "ADJ_DEFENDER", "OPPOSITE_PAIR",
    "LANE_BLOCK_ATTACKER", "LANE_BLOCK_DEFENDER", "KING_MOBILITY", "NET_DEPLOY",
)
SIGMA = 0.15
LEARNING_RATE = 0.35
LOWER = math.log(0.7)
UPPER = math.log(1.3)


def original_coefficients(source):
    constants = {
        node.targets[0].id: node.value.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign) and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Constant)
    }
    return {name: constants[name] for name in COEFFICIENTS}


def weights_at(original, position):
    return {
        name: round(value * math.exp(max(LOWER, min(UPPER, offset))))
        for (name, value), offset in zip(original.items(), position)
    }


def render(source, weights):
    for name, value in weights.items():
        source, count = re.subn(rf"^({name} = )\d+\b", rf"\g<1>{value}", source, flags=re.M)
        if count != 1:
            raise ValueError(f"Expected one assignment for {name}")
    return source.replace("VERSION_ID = 'zdh-v4-search'", f"VERSION_ID = '{VERSION}'", 1)


def init_workers(source, variants):
    global WORKER_BOTS
    rollout.prepare_rollout(source, source)
    WORKER_BOTS = []
    for index, variant in enumerate(variants):
        module = type(rollout.LEARNED)(f"v4_weight_policy_{index}")
        exec(compile(variant, f"<weight_policy_{index}>", "exec"), module.__dict__)
        WORKER_BOTS.append(module)


def play(task):
    index, opening, seed, depth, cap, anchor_attacks = task
    rollout.LEARNED = WORKER_BOTS[index]
    _, _, reward, outcome, plies = rollout.play_episode(
        (opening, seed, depth, cap, anchor_attacks), collect_features=False)
    if reward is not None and anchor_attacks:
        reward = -reward
    return reward, outcome, plies


def run_games(source, variants, tasks, workers):
    with ProcessPoolExecutor(max_workers=workers, initializer=init_workers,
                             initargs=(source, variants)) as pool:
        return list(pool.map(play, tasks, chunksize=2))


def games_for(index, fixtures, depth, cap):
    return [(index, opening, seed, depth, cap, side)
            for opening, seed in fixtures for side in (True, False)]


def finished_scores(games):
    """Score complete swap pairs only. A resource cap has no terminal label."""
    scores = [(first[0] + second[0] + 2) / 4
              for first, second in zip(games[::2], games[1::2])
              if first[0] is not None and second[0] is not None]
    return {"score": sum(scores) / len(scores) if scores else None,
            "finished_pairs": len(scores), "scheduled_pairs": len(games) // 2,
            "truncated_games": sum(game[0] is None for game in games)}


def update(position, directions, games, games_per_variant):
    """Antithetic Gaussian policy gradient, using matched terminal rewards."""
    gradients = []
    matched = 0
    for i, noise in enumerate(directions):
        first = i * 2 * games_per_variant
        plus = games[first:first + games_per_variant]
        minus = games[first + games_per_variant:first + 2 * games_per_variant]
        differences = [a[0] - b[0] for a, b in zip(plus, minus)
                       if a[0] is not None and b[0] is not None]
        if differences:
            matched += len(differences)
            contrast = sum(differences) / len(differences)
            gradients.append([contrast * component / (2 * SIGMA) for component in noise])
    if not gradients:
        raise RuntimeError("No matched terminal rewards for the policy update")
    gradient = [sum(items) / len(items) for items in zip(*gradients)]
    next_position = [
        max(LOWER, min(UPPER, value + LEARNING_RATE * direction))
        for value, direction in zip(position, gradient)
    ]
    return next_position, gradient, matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--directions", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--fixtures", type=int, default=4)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--cap", type=int, default=220)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    if min(args.rounds, args.directions, args.workers, args.fixtures, args.depth, args.cap) < 1:
        parser.error("Game and training sizes must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "training.json").exists() or args.export.exists():
        parser.error("Use a new report directory and candidate path")

    baseline = rollout.BASELINE.read_bytes()
    source = baseline.decode("utf-8")
    original = original_coefficients(source)
    position = [0.0] * len(original)
    rng = random.Random(args.seed)
    book = rollout.training_openings(args.out / "openings.json", 91600)
    rng.shuffle(book)
    validation = book[:8]
    training = book[8:]
    if args.fixtures > len(training):
        parser.error("fixtures exceeds available training openings")
    validation_fixtures = [(opening, rng.getrandbits(64)) for opening in validation for _ in range(2)]
    validation_tasks = games_for(0, validation_fixtures, args.depth, args.cap)
    rounds = []
    for step in range(1, args.rounds + 1):
        fixtures = [(opening, rng.getrandbits(64)) for opening in rng.sample(training, args.fixtures)]
        directions = [[rng.gauss(0, 1) for _ in original] for _ in range(args.directions)]
        proposals = [
            weights_at(original, [x + sign * SIGMA * n for x, n in zip(position, noise)])
            for noise in directions for sign in (1, -1)
        ]
        tasks = [task for index in range(len(proposals))
                 for task in games_for(index, fixtures, args.depth, args.cap)]
        results = run_games(source, [render(source, weights) for weights in proposals], tasks, args.workers)
        position, gradient, matched = update(position, directions, results, 2 * len(fixtures))
        checkpoint = weights_at(original, position)
        comparison = finished_scores(run_games(source, [render(source, checkpoint)],
                                               validation_tasks, args.workers))
        record = {"round": step, "weights": checkpoint, "gradient": gradient,
                  "games": len(results), "truncated": sum(row[0] is None for row in results),
                  "matched_terminal_comparisons": matched, "validation": comparison}
        rounds.append(record)
        rollout.write_json(args.out / f"round-{step:02}.json", record)
        print(f"Round {step}: {matched} matched rewards, {comparison}, {checkpoint}", flush=True)

    eligible = [record for record in rounds if record["validation"]["finished_pairs"] >= 6]
    if not eligible:
        raise RuntimeError("No checkpoint with at least six completed validation pairs")
    selected = max(eligible, key=lambda record: record["validation"]["score"])
    if selected["weights"] == original:
        raise RuntimeError("The selected checkpoint did not change any coefficients")
    args.export.parent.mkdir(parents=True, exist_ok=True)
    candidate = render(source, selected["weights"]).encode("utf-8")
    temporary = args.export.with_suffix(".tmp")
    temporary.write_bytes(candidate)
    temporary.replace(args.export)
    rollout.write_json(args.out / "training.json", {
        "method": "antithetic Gaussian policy gradient on native evaluation coefficients",
        "reward": {"win": 1, "draw": 0, "loss": -1, "truncated": None},
        "seed": args.seed, "depth": args.depth, "cap": args.cap, "sigma": SIGMA, "learning_rate": LEARNING_RATE,
        "baseline_sha256": hashlib.sha256(baseline).hexdigest(),
        "evaluation_openings_sha256": hashlib.sha256(rollout.EVALUATION_BOOK.read_bytes()).hexdigest(),
        "evaluation_candidate_sha256": hashlib.sha256(candidate).hexdigest(),
        "initial_weights": original, "rounds": rounds, "selected_round": selected["round"],
        "selected_weights": selected["weights"],
        "training_openings": [item["d4_canonical_hash"] for item in training],
        "validation_openings": [item["d4_canonical_hash"] for item in validation],
    })


if __name__ == "__main__":
    main()
