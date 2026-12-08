"""Staged evaluation of an RL checkpoint.

Opponents
---------
``random``      uniform legal moves
``greedy1``     1-ply static evaluation (same v5 evaluation, depth 1)
``v5-depth1``   the frozen v5 search, fixed depth 1, transposition table off
``v5-depth2``   the frozen v5 search, fixed depth 2, transposition table off
``soft-greedy1`` 1-ply with Boltzmann noise

Every pairing is played both ways: half the games the model is the attacker,
half the defender, and each pair shares one opening so the colour split is
comparable.  Score rate counts a draw as 0.5.

Example
-------
    python -m tools.rl.eval_gate --ckpt base_ckpt.pt --opponents random,greedy1 --games 80
"""

import argparse
import json
import os
import random
import time
from collections import Counter

import numpy as np
import torch

from . import paths, rules
from .env import BatchEnv
from .model import TablutNet
from .opponents import make_bot

FAR = 1e18          # the fixed-depth reference search must never time out


class NetBot(object):
    name = 'net'

    def __init__(self, net, device, greedy=True, temperature=1.0, encoder=None,
                 use_profile=False):
        self.net = net
        self.device = device
        self.greedy = greedy
        self.temperature = temperature
        self.encoder = encoder
        self.use_profile = bool(use_profile and encoder is not None)

    def act(self, env):
        profile = None
        if self.use_profile:
            from .profile import style_features
            feat = torch.from_numpy(style_features(env)).to(self.device)
            with torch.no_grad():
                profile = torch.softmax(self.encoder(feat), dim=1).cpu().numpy()
        obs = torch.from_numpy(env.observe(profile=profile)).to(self.device)
        mask = torch.from_numpy(env.legal_mask()).to(self.device)
        with torch.no_grad():
            action, _, _, _ = self.net.act(obs, mask, temperature=self.temperature,
                                           greedy=self.greedy)
        return int(action[0])


class SearchBot(object):
    """Fixed-depth v5 search used as the reference upper bound."""

    def __init__(self, depth, use_tt=False):
        self.depth = depth
        self.use_tt = use_tt
        self.name = 'v5-depth%d' % depth

    def act(self, engine, side, history_keys):
        search = rules.v5.AlphaBetaSearch(engine, deadline=FAR, use_tt=self.use_tt)
        move, _score, _depth, _scored = search.run(side, history_keys, self.depth)
        return move


class EngineBot(object):
    """Wraps a rule bot so it shares the ``act(engine, side)`` protocol."""

    def __init__(self, bot):
        self.bot = bot
        self.name = bot.name
        self.rng = random.Random(0)

    def act(self, engine, side, history_keys=None):
        return self.bot.act(engine, side, self.rng)


def build_openings(count, seed, plies=2):
    """Distinct short opening sequences, played before either bot takes over."""
    rng = random.Random(seed)
    out = []
    seen = set()
    guard = 0
    while len(out) < count and guard < count * 50:
        guard += 1
        env = BatchEnv(1)
        seq = []
        for _ in range(plies):
            mask = env.legal_mask()[0]
            acts = np.flatnonzero(mask)
            a = int(acts[rng.randrange(len(acts))])
            seq.append(a)
            env.step([a])
        key = tuple(seq)
        if key in seen:
            continue
        seen.add(key)
        out.append(seq)
    return out


def play(env, model_attacker, model_act, opp_act, opening, max_plies=400):
    """One game; ``model_act()`` / ``opp_act()`` both take ``(engine, side)``."""
    env.reset()
    for a in opening:
        env.step([a])
    history = list(env.hist_list[0])
    king_track = []

    plies = 0
    while True:
        side = bool(env.attacker_to_move[0])
        engine = env.engines[0]
        if engine.king_sq >= 0:
            king_track.append(engine.king_sq)
        if side == model_attacker:
            action = model_act(side)
        else:
            action = opp_act(side)
        if action is None:
            return {'result': 'fault', 'reason': 'no-move', 'plies': plies,
                    'captures': 0, 'king_moves': 0}
        env.step([int(action)])
        plies += 1
        if env.truncated[0]:
            # the environment reports a truncated game as result 'draw' too, so
            # this has to be checked first or a step-limit cut is scored as 0.5
            return {'result': 'truncated', 'reason': 'max-plies', 'plies': plies,
                    'captures': 0, 'king_moves': 0}
        if env.done[0]:
            result = env.result[0]
            engine = env.engines[0]
            captures = 24 - (engine.a_count + engine.d_count)
            king_moves = sum(1 for i in range(1, len(king_track))
                             if king_track[i] != king_track[i - 1])
            return {'result': result, 'reason': 'draw' if result == rules.DRAW else 'win',
                    'plies': plies, 'captures': captures, 'king_moves': king_moves,
                    'truncated': bool(env.truncated[0])}
        if plies >= max_plies:
            return {'result': 'truncated', 'reason': 'max-plies', 'plies': plies,
                    'captures': 0, 'king_moves': 0}


def score_of(result, model_attacker):
    if result == 'fault' or result == 'truncated':
        return None
    if result == rules.DRAW:
        return 0.5
    model_side = rules.WIN_ATTACKER if model_attacker else rules.WIN_DEFENDER
    return 1.0 if result == model_side else 0.0


def evaluate(net, device, opponent_name, games, seed, greedy=True, encoder=None,
             use_profile=False):
    env = BatchEnv(1, max_plies=400, use_hot_planes=bool(use_profile))
    model_bot = NetBot(net, device, greedy=greedy, encoder=encoder,
                       use_profile=use_profile)

    if opponent_name.startswith('v5-depth'):
        sb = SearchBot(int(opponent_name.split('depth')[1]))
        opp_act = lambda side: _search_action(env, sb, side)
        env_opp = None
    elif opponent_name.startswith('model:'):
        # another trained checkpoint: a blind model-vs-model match
        opp_net, _payload, _enc = load_net(opponent_name.split(':', 1)[1], device)
        opp_bot = NetBot(opp_net, device, greedy=greedy)
        opp_act = lambda side: opp_bot.act(env)
        env_opp = None
    else:
        env_opp = EngineBot(make_bot(opponent_name))
        opp_act = lambda side: env_opp.act(env.engines[0], side)

    def model_act(side):
        return model_bot.act(env)

    pairs = max(1, games // 2)
    openings = build_openings(pairs, seed)
    rows = []
    t0 = time.time()
    for i in range(games):
        opening = openings[i // 2] if i // 2 < len(openings) else openings[-1]
        model_attacker = (i % 2 == 0)
        row = play(env, model_attacker, model_act, opp_act, opening)
        s = score_of(row['result'], model_attacker)
        row.update({'opponent': opponent_name, 'model_attacker': model_attacker,
                    'score': s})
        rows.append(row)
    elapsed = time.time() - t0

    scored = [r for r in rows if r['score'] is not None]
    atk = [r for r in scored if r['model_attacker']]
    dfd = [r for r in scored if not r['model_attacker']]
    faults = [r for r in rows if r['result'] in ('fault', 'truncated')]
    out = {
        'opponent': opponent_name,
        'games': len(rows),
        'scored': len(scored),
        'score_rate': round(np.mean([r['score'] for r in scored]), 4) if scored else None,
        'attack_rate': round(np.mean([r['score'] for r in atk]), 4) if atk else None,
        'defend_rate': round(np.mean([r['score'] for r in dfd]), 4) if dfd else None,
        'attack_games': len(atk),
        'defend_games': len(dfd),
        'avg_plies': round(np.mean([r['plies'] for r in rows]), 1) if rows else 0,
        'draw_rate': round(np.mean([r['result'] == rules.DRAW for r in scored]), 4) if scored else None,
        'avg_captures': round(np.mean([r['captures'] for r in rows]), 2) if rows else 0,
        'avg_king_moves': round(np.mean([r['king_moves'] for r in rows]), 2) if rows else 0,
        'faults': len(faults),
        'results': dict(Counter(str(r['result']) for r in rows)),
        'elapsed_sec': round(elapsed, 1),
    }
    return out, rows


def _search_action(env, bot, side):
    engine = env.engines[0]
    snapshot = bytes(engine.board)
    move = bot.act(engine, side, list(env.hist_list[0]))
    if bytes(engine.board) != snapshot:              # the search must restore
        raise RuntimeError('reference search left the engine mutated')
    from .env import move_to_action
    return move_to_action(move[0], move[1])


def load_net(path, device):
    net = TablutNet().to(device)
    payload = torch.load(path, map_location=device)
    state = payload['model'] if 'model' in payload else payload
    net.load_compatible_state_dict(state)
    net.eval()
    encoder = None
    if payload.get('encoder') is not None:
        from .model import OpponentEncoder
        from .profile import FEATURE_DIM
        encoder = OpponentEncoder(FEATURE_DIM).to(device)
        encoder.load_state_dict(payload['encoder'])
        encoder.eval()
    return net, payload, encoder


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', default=None, help='checkpoint; omit for an untrained net')
    ap.add_argument('--opponents', default='random,greedy1')
    ap.add_argument('--games', type=int, default=80, help='total games per opponent')
    ap.add_argument('--seed', type=int, default=777)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--sample', action='store_true', help='sample instead of argmax')
    ap.add_argument('--use-profile', action='store_true',
                    help='feed planes 8..15 (hot moves + encoder posterior) at inference')
    ap.add_argument('--tag', default='eval')
    ap.add_argument('--report', default=None)
    args = ap.parse_args(argv)

    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available())
                          else ('cpu' if args.device == 'auto' else args.device))
    encoder = None
    if args.ckpt:
        net, payload, encoder = load_net(args.ckpt, device)
        meta = {'ckpt': args.ckpt, 'iteration': payload.get('iteration'),
                'games_finished': payload.get('games_finished'),
                'has_encoder': encoder is not None}
    else:
        torch.manual_seed(args.seed)
        net = TablutNet().to(device).eval()
        meta = {'ckpt': None, 'iteration': 0, 'games_finished': 0}

    report = {'meta': meta, 'seed': args.seed, 'greedy': not args.sample,
              'use_profile': bool(args.use_profile), 'opponents': {}}
    for name in [x.strip() for x in args.opponents.split(',') if x.strip()]:
        summary, _rows = evaluate(net, device, name, args.games, args.seed,
                                  greedy=not args.sample, encoder=encoder,
                                  use_profile=args.use_profile)
        report['opponents'][name] = summary
        print(json.dumps(summary, ensure_ascii=False), flush=True)

    path = args.report or paths.out('eval', '%s.json' % args.tag)
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print('report -> %s' % path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
