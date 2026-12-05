"""Train a Tablut value function from real self-play outcomes.

Rollouts use the frozen V4 search and the official referee. Between rounds,
fit the value function on recent rollouts, then put it back into search.
Training uses PyTorch. The exported Player embeds its weights and uses only
the Python standard library.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import time
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments import openings

BASELINE = ROOT / "bots/versions/zdh-v4-search/TeamXX.py"
EVALUATION_BOOK = ROOT / "experiments/openings.json"
REWARD = {"A": 1.0, "D": -1.0, None: 0.0}

# These features use values already computed by the base evaluation. They are
# expressed from the attacker's perspective, at every depth and for either bot.
VALUE_CODE = """
RL_FEATURES = (
    'base', 'attackers', 'defenders', 'king_edge', 'adj_attackers',
    'adj_defenders', 'open_lanes', 'king_mobility', 'net',
    'escape_pressure', 'endgame_base',
)


def _rl_features(score, attackers, defenders, edge, adjacent_a, adjacent_d,
                 lanes, mobility, net):
    base = max(-2.0, min(2.0, (score - 1040) / 700.0))
    return (base, (attackers - 16) / 8.0, (defenders - 8) / 4.0,
            edge / 4.0, adjacent_a / 4.0, adjacent_d / 4.0,
            lanes / 4.0, mobility / 4.0, net / 12.0,
            (4 - edge) * lanes / 16.0, base * (24 - attackers - defenders) / 24.0)
"""


def render_bot(source, weights=None, scale=0):
    """Build the same feature calculation for rollouts and standalone deployment."""
    weights = weights or {"bias": 0.0, "weights": ()}
    constants = (
        f"\nRL_BIAS = {float(weights['bias'])!r}\n"
        f"RL_WEIGHTS = {tuple(map(float, weights['weights']))!r}\n"
        f"RL_SCALE = {int(scale)!r}\n"
    )
    evaluation_end = "        return score\n\n\n# ---------------------------------------------------------------\n# Transposition table"
    evaluation_hook = """        if training_features or RL_SCALE:
            features = _rl_features(
                score, self.a_count, self.d_count, EDGE_DIST[ks],
                adjacent_attackers, adjacent_defenders, open_lanes, king_moves, net,
            )
            if training_features:
                return features
            logit = RL_BIAS + sum(weight * value for weight, value in zip(RL_WEIGHTS, features))
            score += int(RL_SCALE * math.tanh(logit / 2.0))
"""
    replacements = (
        ("VERSION_ID = 'zdh-v4-search'", "VERSION_ID = 'zdh-v4-rl'"),
        ("class Engine:", constants + VALUE_CODE + "\n\nclass Engine:"),
        ("    def evaluate(self):", "    def evaluate(self, training_features=False):"),
        (evaluation_end, evaluation_hook + evaluation_end),
    )
    for before, after in replacements:
        if source.count(before) != 1:
            raise ValueError(f"Frozen V4 source changed near {before.splitlines()[0]!r}")
        source = source.replace(before, after, 1)
    return source


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def training_openings(path, seed):
    """Freeze a training-only book and reject overlap with the evaluation book."""
    held_out = {item["d4_canonical_hash"] for item in openings.load_openings(EVALUATION_BOOK)["openings"]}
    if path.exists():
        book = json.loads(path.read_text(encoding="utf-8"))
        if book["opening_seed"] != seed:
            raise ValueError("Existing training book was generated with a different opening seed")
    else:
        generated = openings.generate_openings(seed_base=seed)["openings"]
        records = [item for item in generated if item["d4_canonical_hash"] not in held_out]
        book = {"opening_seed": seed, "openings": records}
    records = book["openings"]
    keys = [item["d4_canonical_hash"] for item in records]
    if len(keys) < 20 or len(set(keys)) != len(keys) or set(keys) & held_out:
        raise ValueError("Training requires at least 20 unique openings disjoint from evaluation")
    if not path.exists():
        write_json(path, book)
    return records


def prepare_rollout(baseline_source, trained_source):
    global BASE, LEARNED
    BASE = ModuleType("v4_selfplay_baseline")
    LEARNED = ModuleType("v4_selfplay_value")
    exec(compile(baseline_source, str(BASELINE), "exec"), BASE.__dict__)
    exec(compile(trained_source, "<v4_selfplay_value>", "exec"), LEARNED.__dict__)


def engine_for(module, board):
    return module.Engine(module.decode_board(board), eval_attacker=False, eval_defender=False)


def rollout_move(module, engine, side, visited, depth, rng, explore):
    moves = engine.gen_moves(side)
    win, _ = module.find_immediate_win(engine, side, moves)
    if win is not None:
        return win
    search = module.AlphaBetaSearch(
        engine, float("inf"), tt=module.TranspositionTable(bits=6), use_tt=False)
    best, score, completed, candidates = search.run(side, visited, depth)
    if explore and abs(score) < module.MATE_BOUND:
        tied = [move for value, move, _, _ in candidates[1:8] if value >= score - 60]
        rng.shuffle(tied)
        for move in tied[:3]:
            value, bound = search.research_root_move(move, completed, score - 61, score + 1, float("inf"))
            if bound == "EXACT" and value >= score - 60:
                if module.is_instant_loss(engine, move, side, history=visited) is False:
                    return move
    if depth == 1 and module.is_instant_loss(engine, best, side, history=visited):
        safe = module.first_safe_move(engine, side, [row[1] for row in candidates], float("inf"), visited)
        if safe is not None:
            return safe
    return best


def play_episode(task, *, collect_features=True):
    opening, seed, depth, max_plies, anchor_side = task
    rng = random.Random(seed)
    referee = openings.new_referee()
    prefix = openings.replay_opening(referee, [openings.flat_move(move) for move in opening["moves"]])
    side = opening["side_to_move"] == "attacker"
    positions = {BASE.position_key(BASE.decode_board(rows), ply % 2 == 0)
                 for ply, rows in enumerate(prefix[:-1])}
    baseline = engine_for(BASE, referee.board)
    learned = engine_for(LEARNED, referee.board)
    samples = []
    # Draw a phase within each block so either side and each game phase can appear.
    with redirect_stdout(io.StringIO()) as messages:
        for ply in range(max_plies):
            if ply % 4 == 0:
                sample_ply = rng.randrange(4)
            if collect_features and ply % 4 == sample_ply:
                samples.append(learned.evaluate(training_features=True))
            if side == anchor_side:
                module, engine = BASE, baseline
            else:
                module, engine = LEARNED, learned
            move = rollout_move(module, engine, side, positions, depth, rng,
                                ply < 20 and rng.random() < 0.35)
            start, target = move
            if not referee.make_move(side, [list(divmod(start, 9)), list(divmod(target, 9))]):
                raise RuntimeError(f"Self-play generated illegal move at seed {seed}, ply {ply + 1}")
            # The engines still hold the pre-move position. Keep the current
            # search root out of history until that position has been played.
            positions.add(engine.key(side))
            for state in (baseline, learned):
                state.make(move)
            expected = BASE.decode_board(referee.board)
            if baseline.board != expected or learned.board != expected:
                raise RuntimeError(f"Engine and referee disagree at seed {seed}, ply {ply + 1}")
            side = not side
            if referee.check_if_game_over(side):
                score = REWARD[referee.winner]
                if referee.winner:
                    outcome = referee.winner
                else:
                    outcome = "repetition" if "Repeated position" in messages.getvalue() else "no_moves"
                return opening["d4_canonical_hash"], samples, score, outcome, ply + 1
    # The max-ply cap is a training resource limit. It carries no terminal reward.
    return opening["d4_canonical_hash"], [], None, "truncated", max_plies


def reward_targets(episodes):
    x, y = [], []
    for _, features, reward, _, _ in episodes:
        if reward is not None:
            x.extend(features)
            y.extend([(reward + 1.0) / 2.0] * len(features))
    return x, y


def fit_value(replay, validation, previous, device, seed, steps):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    train_x, train_y = reward_targets(replay)
    val_x, val_y = reward_targets(validation)
    if not train_x or not val_x:
        raise ValueError("No finished trajectories for training or validation")
    x = torch.tensor(train_x, dtype=torch.float32, device=device)
    y = torch.tensor(train_y, dtype=torch.float32, device=device)
    vx = torch.tensor(val_x, dtype=torch.float32, device=device)
    vy = torch.tensor(val_y, dtype=torch.float32, device=device)
    model = torch.nn.Linear(x.shape[1], 1, device=device)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
        if previous:
            model.weight.copy_(torch.tensor([previous["weights"]], device=device))
            model.bias.fill_(previous["bias"])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.025, weight_decay=0.003)
    for _ in range(steps):
        indices = torch.randint(x.shape[0], (min(1024, x.shape[0]),), device=device)
        optimizer.zero_grad()
        F.binary_cross_entropy_with_logits(model(x[indices]).flatten(), y[indices]).backward()
        optimizer.step()
    with torch.no_grad():
        val_logits = model(vx).flatten()
        val_loss = F.binary_cross_entropy_with_logits(val_logits, vy).item()
        val_brier = torch.mean((val_logits.sigmoid() - vy).square()).item()
        base_loss = F.binary_cross_entropy_with_logits(vx[:, 0], vy).item()
    return {
        "weights": model.weight.flatten().tolist(),
        "bias": model.bias.item(),
        "train_positions": len(train_x),
        "validation_positions": len(val_x),
        "validation_loss": val_loss,
        "validation_brier": val_brier,
        "baseline_validation_loss": base_loss,
    }


def run_rollouts(source, trained, tasks, workers):
    with ProcessPoolExecutor(max_workers=workers, initializer=prepare_rollout,
                             initargs=(source, trained)) as pool:
        return list(pool.map(play_episode, tasks))


def load_checkpoint(path, baseline_sha, evaluation_sha, scale, training_keys):
    report = json.loads(path.read_text(encoding="utf-8"))
    if (report["baseline_sha256"] != baseline_sha
            or report["evaluation_openings_sha256"] != evaluation_sha
            or report["evaluation_scale"] != scale
            or not set(report["training_openings"]) <= training_keys):
        raise ValueError("Warm-start checkpoint does not match this baseline, scale or opening split")
    # New reports explicitly preserve the weights of a retained warm start.
    if "selected_checkpoint" in report:
        selected = report["selected_checkpoint"]
        if selected is None:
            return None
    else:
        selected = next(row for row in report["rounds"] if row["round"] == report["selected_round"])
    return {"weights": selected["weights"], "bias": selected["bias"]}


def gate_score(episodes, tasks):
    """The learner plays both roles against the incumbent on the same openings."""
    points = []
    for (_, _, reward, _, _), (_, _, _, _, anchor_side) in zip(episodes, tasks):
        if reward is not None:
            learner_reward = -reward if anchor_side else reward
            points.append((learner_reward + 1.0) / 2.0)
    return sum(points) / len(points) if points else None, len(points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--games", type=int, default=120, help="Games per round")
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--max-plies", type=int, default=180)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--steps", type=int, default=200, help="Optimizer steps per round")
    parser.add_argument("--scale", type=int, default=220, help="Maximum evaluation correction")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--opening-seed", type=int, default=83000)
    parser.add_argument("--resume", type=Path, help="Previous training.json checkpoint to warm-start from")
    args = parser.parse_args()
    if min(args.rounds, args.games, args.depth, args.max_plies, args.workers, args.steps, args.scale) < 1:
        parser.error("Training options must be positive")
    if args.games < 12:
        parser.error("At least 12 games per round are required for opening-group validation")

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "training.json").exists() or args.export.exists():
        parser.error("Use a fresh output directory and export path for each training run")
    records = training_openings(args.out / "openings.json", args.opening_seed)
    rng = random.Random(args.seed)
    rng.shuffle(records)
    validation_count = max(3, len(records) // 5)
    validation = records[:validation_count]
    training = records[validation_count:]
    validation_keys = {item["d4_canonical_hash"] for item in validation}
    source = BASELINE.read_text(encoding="utf-8")
    replay = deque(maxlen=args.games * 3)
    metrics = []
    baseline_sha = hashlib.sha256(BASELINE.read_bytes()).hexdigest()
    evaluation_sha = hashlib.sha256(EVALUATION_BOOK.read_bytes()).hexdigest()
    training_keys = {item["d4_canonical_hash"] for item in training}
    checkpoint = None
    if args.resume:
        checkpoint = load_checkpoint(args.resume, baseline_sha, evaluation_sha, args.scale, training_keys)
    selected_round = 0
    # Fixed validation labels are sampled once. A separate fixed-seed schedule
    # compares the proposal against the current checkpoint in actual games.
    validation_rng = random.Random(args.seed ^ 0x4D13)
    validation_tasks = [
        (opening, validation_rng.getrandbits(64), args.depth, args.max_plies, None)
        for opening in validation for _ in range(8)
    ]
    comparison_tasks = []
    for opening in validation:
        for _ in range(3):
            paired_seed = validation_rng.getrandbits(64)
            comparison_tasks.extend(
                (opening, paired_seed, max(2, args.depth), args.max_plies, side)
                for side in (True, False)
            )
    fixed_validation = run_rollouts(source, render_bot(source), validation_tasks, args.workers)
    for round_index in range(args.rounds):
        started = time.perf_counter()
        rendered = render_bot(source, checkpoint, args.scale if checkpoint else 0)
        tasks = []
        for index in range(args.games):
            opening = training[rng.randrange(len(training))]
            anchor = (index % 4 == 1) if checkpoint and index % 2 else None
            tasks.append((opening, rng.getrandbits(64), args.depth, args.max_plies, anchor))
        episodes = run_rollouts(source, rendered, tasks, args.workers)
        rollout_seconds = time.perf_counter() - started
        replay.extend(episode for episode in episodes if episode[2] is not None)
        proposal = fit_value(replay, fixed_validation, checkpoint, device, args.seed + round_index, args.steps)
        matches = run_rollouts(rendered, render_bot(source, proposal, args.scale),
                               comparison_tasks, args.workers)
        # Count only complete swap pairs. Truncation supplies no evidence for
        # replacing the incumbent.
        complete_games = []
        complete_tasks = []
        for i in range(0, len(matches), 2):
            pair = matches[i:i + 2]
            if all(game[2] is not None for game in pair):
                complete_games.extend(pair)
                complete_tasks.extend(comparison_tasks[i:i + 2])
        score, finished = gate_score(complete_games, complete_tasks)
        accepted = finished >= 16 and score >= 0.53
        if accepted:
            checkpoint = proposal
            selected_round = round_index + 1
        round_summary = {
            "round": round_index + 1,
            "gate_games": len(matches),
            "gate_games_in_complete_pairs": finished,
            "gate_score": score,
            "accepted": accepted,
            "incumbent_after_round": selected_round,
            "outcomes": dict(Counter(episode[3] for episode in episodes)),
            "anchor_games": sum(task[4] is not None for task in tasks),
            "plies": sum(episode[4] for episode in episodes),
            "rollout_seconds": round(rollout_seconds, 3),
            "games_per_second": round(len(tasks) / rollout_seconds, 3),
            "new_labeled_positions": sum(len(episode[1]) for episode in episodes),
            **proposal,
        }
        metrics.append(round_summary)
        print(json.dumps(round_summary), flush=True)
        write_json(args.out / f"round-{round_index + 1:02d}.json", round_summary)
    args.export.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.export.with_suffix(".tmp")
    temporary.write_bytes(render_bot(source, checkpoint, args.scale if checkpoint else 0).encode("utf-8"))
    temporary.replace(args.export)
    write_json(args.out / "training.json", {
        "method": "fitted Monte Carlo value iteration with self-play",
        "train_seed": args.seed, "opening_seed": args.opening_seed,
        "baseline_sha256": baseline_sha, "evaluation_openings_sha256": evaluation_sha,
        "device": device, "torch": torch.__version__, "workers": args.workers,
        "search_depth": args.depth, "evaluation_scale": args.scale,
        "games_per_round": args.games, "max_plies": args.max_plies, "optimizer_steps": args.steps,
        "training_openings": sorted(item["d4_canonical_hash"] for item in training),
        "validation_openings": sorted(validation_keys),
        "rounds": metrics, "selected_round": selected_round, "selected_checkpoint": checkpoint,
        "warm_start": str(args.resume) if args.resume else None,
        "warm_start_sha256": hashlib.sha256(args.resume.read_bytes()).hexdigest() if args.resume else None,
        "selection_basis": "head-to-head incumbent, at least 8 completed pairs and 53% score",
        "export_sha256": hashlib.sha256(args.export.read_bytes()).hexdigest(),
    })


if __name__ == "__main__":
    main()
