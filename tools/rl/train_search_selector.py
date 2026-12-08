"""Jointly update the root policy/value network and post-search move selector."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
import random
import time
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F

from . import export_bot, paths
from .env import ACT_FROM, ACT_TO, BatchEnv
from .model import (
    SELECTOR_SCALAR_DIM, SearchMoveSelector, TablutNet, attention_time,
)


def training_distribution(logits):
    # The first eligible candidate is the search best. Keep its probability
    # floor in both sampling and the policy-gradient calculation.
    probabilities = logits.softmax(dim=-1) * 0.55
    baseline = torch.zeros_like(probabilities)
    baseline[0] = 0.45
    return torch.distributions.Categorical(probs=probabilities + baseline)


def load_bot(folder):
    spec = importlib.util.spec_from_file_location('selector_bot', folder / 'TeamXX.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def play_game(bot, sample_selector, learner_side, opening_seed, move_cap, deadline=None,
              policy_weights=None):
    env = BatchEnv(1, max_plies=160)
    rng = random.Random(opening_seed)
    opening = [bot.START_ROWS]
    for _ in range(4):
        action = rng.choice(np.flatnonzero(env.legal_mask()[0]).tolist())
        env.step([action])
        opening.append(bot.encode_board(env.engines[0].board))
    players = {side: bot.Player() for side in (True, False)}
    pending = []
    for player in players.values():
        if player.policy is None:
            raise RuntimeError('NumPy and the exported policy weights are required')
        if policy_weights is not None:
            player.policy.w = policy_weights
        player.policy.has_selector = False
        player.load_opening_history(opening, True)
        plan_budget = player.plan_budget

        def limited_budget(pool, played, plan=plan_budget):
            return min(move_cap, plan(pool, played))

        if move_cap is not None:
            player.plan_budget = limited_budget

    learner = players[learner_side]
    learner.policy.has_selector = True
    if sample_selector:
        def choose(player, eligible, features):
            with torch.inference_mode():
                logits = torch.from_numpy(player.policy.select_after_search(features))
                action = int(training_distribution(logits).sample())
            candidates = [row[1] for row in eligible]
            pending.append((candidates, features[:, :SELECTOR_SCALAR_DIM].copy(), action))
            scores = np.zeros(len(features), dtype=np.float32)
            scores[action] = 1
            return scores

        learner._select_after_search = MethodType(choose, learner)

    trajectory = []
    applied = 0
    changes = 0
    while not env.done[0]:
        if deadline is not None and time.monotonic() >= deadline:
            return None
        side = bool(env.attacker_to_move[0])
        player = players[side]
        rows = bot.encode_board(env.engines[0].board)
        mask = env.legal_mask()[0]
        planes = env.observe()[0] if sample_selector else None
        player.policy.last_pressure = None
        pending.clear()
        move = player.play_attacker(rows) if side else player.play_defender(rows)
        decision = player.decisions[-1]
        if 'exception' in decision:
            raise RuntimeError(decision['exception'])
        selection = decision.get('search_selection')
        selector_step = None
        if side == learner_side and selection and selection['used']:
            if decision['chosen_move'] != selection['network_pick']:
                raise RuntimeError('Logged selection did not reach the board')
            changes += selection['search_best'] != selection['network_pick']
            applied += 1
            if sample_selector:
                selector_step = pending[0]
        if sample_selector:
            search_action = decision.get('search_best_action')
            if search_action is None or not mask[search_action]:
                raise RuntimeError('Search best is missing or illegal')
            pressure = player.policy.last_pressure or (1.0, 1.0 / 2.2)
            trajectory.append((planes, mask, search_action, side, selector_step, pressure))
        source, target = (r * 9 + c for r, c in move)
        action = np.flatnonzero(mask & (ACT_FROM == source) & (ACT_TO == target))
        if len(action) != 1:
            raise RuntimeError('Player returned an illegal move')
        env.step(action)

    result = str(env.result[0])
    winner = 'A' if learner_side else 'D'
    outcome = 0 if bool(env.truncated[0]) or result not in ('A', 'D') else (
        1 if result == winner else -1)
    row = {'seed': opening_seed, 'side': 'attacker' if learner_side else 'defender',
           'result': result, 'reward': outcome, 'truncated': bool(env.truncated[0]),
           'plies': int(env.ply[0]), 'applied': applied, 'overrides': changes}
    if policy_weights is not None:
        row['net_weights'], row['selector_weights'] = weight_fingerprints(learner.policy.w)
    return row, trajectory


def _atomic_replace(src, dst, retries=10, delay=0.05):
    for attempt in range(retries):
        try:
            src.replace(dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(delay)


def init_worker(folder):
    global worker_bot
    torch.set_num_threads(1)
    worker_bot = load_bot(folder)


def weight_fingerprints(weights):
    net_hash, selector_hash = hashlib.sha256(), hashlib.sha256()
    for key, value in sorted(weights.items()):
        digest = selector_hash if key.startswith('selector_') else net_hash
        digest.update(value.tobytes())
    return net_hash.hexdigest()[:16], selector_hash.hexdigest()[:16]


def collect_game(job):
    weights, index, move_cap, deadline = job
    torch.manual_seed(20261206 + index)
    return play_game(worker_bot, True, index % 2 == 0,
                     7800 + index // 2, move_cap, deadline, weights)


def update_batch(net, selector, selector_optimizer, net_optimizer, batch, ref_net,
                 kl_coef=0.01, distill_coef=0.12):
    completed = [item for item in batch if not item[0]['truncated']]
    if not completed:
        return None
    rewards = torch.tensor([row['reward'] for row, _ in completed], dtype=torch.float32)
    advantages = (rewards - rewards.mean()) / rewards.std(unbiased=False).clamp_min(0.5)
    steps = []
    for advantage, (row, trajectory) in zip(advantages, completed):
        learner_side = row['side'] == 'attacker'
        steps.extend((planes, mask, search_action, row['reward'] if side == learner_side
                      else -row['reward'], selector_step, advantage, pressure)
                     for planes, mask, search_action, side, selector_step, pressure in trajectory)
    if not steps:
        return None
    selector_count = sum(step[4] is not None for step in steps)
    selector_optimizer.zero_grad()
    net_optimizer.zero_grad()
    total_loss = 0.0
    # Accumulate a single batch gradient without retaining a full game's trunk activations.
    for start in range(0, len(steps), 64):
        chunk = steps[start:start + 64]
        planes, masks, actions, targets, _, _, pressure = zip(*chunk)
        inputs = torch.from_numpy(np.stack(planes))
        pressure = inputs.new_tensor(pressure)
        times = attention_time(inputs, pressure)
        legal = torch.from_numpy(np.stack(masks))
        logits, values, trunk = net.forward_with_trunk(inputs, pressure)
        logits = net.masked_logits(logits, legal)
        with torch.no_grad():
            ref_logits, _ = ref_net(inputs, pressure)
            ref_probs = ref_net.masked_logits(ref_logits, legal).softmax(dim=-1)
        value_loss = F.mse_loss(values, values.new_tensor(targets), reduction='sum')
        distill = F.cross_entropy(logits, torch.tensor(actions), reduction='sum')
        anchor = F.kl_div(logits.log_softmax(dim=-1), ref_probs, reduction='sum')
        loss = (value_loss + distill_coef * distill + kl_coef * anchor) / len(steps)
        for i, (_, _, _, _, selector_step, advantage, _) in enumerate(chunk):
            if selector_step is None:
                continue
            moves, scalars, chosen = selector_step
            h = net.att.candidate_features(trunk[i], inputs[i], times[i], moves)
            features = torch.cat((torch.from_numpy(scalars), h), dim=1)
            dist = training_distribution(selector(features))
            loss = loss - (advantage * dist.log_prob(torch.tensor(chosen))
                           + 0.01 * dist.entropy()) / selector_count
        total_loss += float(loss.detach())
        loss.backward()
    selector_optimizer.step()
    net_optimizer.step()
    return total_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--run', required=True)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument('--pairs', type=int, default=8)
    duration.add_argument('--hours', type=float)
    parser.add_argument('--move-cap', type=float, default=0.10)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--batch-games', type=int, default=16)
    parser.add_argument('--selector-lr', type=float, default=0.006)
    parser.add_argument('--net-lr', type=float, default=6e-5)
    parser.add_argument('--att-lr', type=float, default=5e-4)
    parser.add_argument('--distill-coef', type=float, default=0.12)
    parser.add_argument('--kl-coef', type=float, default=0.01)
    args = parser.parse_args()
    if args.hours is not None and not 0 < args.hours < float('inf'):
        parser.error('--hours must be positive and finite')
    if args.pairs < 1 or args.workers < 1 or args.batch_games < 2:
        parser.error('--pairs and --workers must be positive and --batch-games must be >= 2')
    if not 0.08 <= args.move_cap <= 0.60:
        parser.error('--move-cap must be between 0.08 and 0.60 for training')
    if args.selector_lr <= 0 or args.net_lr <= 0 or args.att_lr <= 0:
        parser.error('learning rates must be positive')
    move_cap = args.move_cap
    torch.manual_seed(20261206)
    torch.set_num_threads(2)
    out = paths.OUT_ROOT / args.run
    out.mkdir()
    baseline = out / 'baseline'
    final = out / 'export'
    profile = ['--mode', 'nn+pvs', '--ckpt', args.ckpt]
    export_bot.main(profile + ['--out-dir', str(baseline)])
    payload = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    net_state = payload['model'] if 'model' in payload else payload
    net = TablutNet()
    net.load_compatible_state_dict(net_state)
    ref_net = TablutNet().eval()
    ref_net.load_compatible_state_dict(net_state)
    selector = SearchMoveSelector()
    initial_net = {key: value.detach().clone() for key, value in net.state_dict().items()}
    initial = {key: value.detach().clone() for key, value in selector.state_dict().items()}
    att_params = [param for name, param in net.named_parameters() if name.startswith('att.')]
    trunk_params = [param for name, param in net.named_parameters() if not name.startswith('att.')]
    selector_optimizer = torch.optim.Adam(selector.parameters(), lr=args.selector_lr)
    net_optimizer = torch.optim.Adam([
        {'params': trunk_params, 'lr': args.net_lr},
        {'params': att_params, 'lr': args.att_lr},
    ])
    weights = out / 'selector.pt'
    joint_weights = out / 'joint_ckpt.pt'
    samples, train, updates = [], [], []
    started = time.monotonic()
    deadline = started + args.hours * 3600 if args.hours is not None else None
    print(json.dumps({'event': 'training_started', 'hours': args.hours,
                      'move_cap': move_cap, 'base_ckpt': args.ckpt}), flush=True)
    index = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(baseline,)) as pool:
        while time.monotonic() < deadline if deadline is not None else index < 2 * args.pairs:
            size = args.batch_games if deadline is not None else min(args.batch_games, 2 * args.pairs - index)
            weights_snapshot = export_bot.numpy_weights(net.state_dict(), selector.state_dict())
            jobs = [(weights_snapshot, i, move_cap, deadline)
                    for i in range(index, index + size)]
            batch = [game for game in pool.map(collect_game, jobs) if game is not None]
            index += size
            if not batch:
                break
            loss = update_batch(net, selector, selector_optimizer, net_optimizer, batch, ref_net,
                                kl_coef=args.kl_coef, distill_coef=args.distill_coef)
            if loss is not None:
                temporary = weights.with_suffix('.pt.tmp')
                torch.save(selector.state_dict(), temporary)
                _atomic_replace(temporary, weights)
                joint_tmp = joint_weights.with_suffix('.pt.tmp')
                torch.save({**payload, 'model': net.state_dict()}, joint_tmp)
                _atomic_replace(joint_tmp, joint_weights)
            elapsed = round(time.monotonic() - started, 2)
            for row, trajectory in batch:
                row['elapsed_seconds'] = elapsed
                samples.extend(step[4] for step in trajectory if step[4] is not None)
                train.append(row)
            batch_stats = {'games': len(train), 'batch_games': len(batch), 'loss': loss,
                           'wins': sum(row['reward'] == 1 for row, _ in batch),
                           'losses': sum(row['reward'] == -1 for row, _ in batch),
                           'elapsed_seconds': elapsed}
            updates.append(batch_stats)
            print(json.dumps(batch_stats), flush=True)
            (out / 'train.json').write_text(json.dumps(train, indent=2), encoding='utf-8')
            (out / 'batches.json').write_text(json.dumps(updates, indent=2), encoding='utf-8')
    training_seconds = time.monotonic() - started

    delta = sum((value - initial[key]).square().sum().item()
                for key, value in selector.state_dict().items()) ** 0.5
    net_delta = sum((value - initial_net[key]).square().sum().item()
                    for key, value in net.state_dict().items()) ** 0.5
    if delta == 0 or net_delta == 0 or not samples:
        raise RuntimeError('No applied move received a nonzero terminal training signal')
    export_bot.main(['--mode', 'nn+pvs', '--ckpt', str(joint_weights),
                     '--out-dir', str(final), '--version-id', args.run,
                     '--search-selector', str(weights)])
    exported = load_bot(final)
    replay = []
    for index in range(4):
        row, _ = play_game(exported, False, index % 2 == 0, 9911 + index // 2, move_cap)
        replay.append(row)
        print('export', json.dumps(row), flush=True)
    report = {'training_games': len(train), 'updates': sum(row['loss'] is not None for row in updates),
              'applied_training_moves': len(samples),
              'training_overrides': sum(row['overrides'] for row in train),
              'weight_l2_change': delta, 'net_weight_l2_change': net_delta,
              'worker_net_weights': sorted(set(row['net_weights'] for row in train)),
              'worker_selector_weights': sorted(set(row['selector_weights'] for row in train)),
              'training_seconds': round(training_seconds, 2),
              'move_cap': move_cap, 'export_games': replay}
    (out / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
