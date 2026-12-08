"""Stage-3 check: how well does the OpponentEncoder identify a style?

Plays the counter-play policy against each stage-2 style net, and asks the
encoder to name the opponent from behaviour alone at every ply.  Reports overall
accuracy and accuracy over the first ten plies, which is the number the plan
asks for.  The encoder never sees the opponent's identity, so this is a genuine
test of the observable-behaviour hypothesis.

    python -m tools.rl.eval_profile --ckpt <counter>/ckpt_final.pt \
        --style-ckpts <aggressive> <conservative> <tactical> --games 8
"""

import argparse
import json
import os

import numpy as np
import torch

from . import paths
from .env import BatchEnv
from .eval_gate import NetBot, build_openings
from .model import OpponentEncoder, TablutNet
from .profile import FEATURE_DIM, style_features


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--style-ckpts', nargs='+', required=True)
    ap.add_argument('--games', type=int, default=8, help='games per style')
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--first-plies', type=int, default=10)
    ap.add_argument('--report', default=str(paths.OUT_ROOT / 'eval' / 'profile-accuracy.json'))
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    payload = torch.load(args.ckpt, map_location=device)
    net = TablutNet().to(device)
    net.load_compatible_state_dict(payload['model'])
    net.eval()
    encoder = OpponentEncoder(FEATURE_DIM).to(device)
    if payload.get('encoder') is None:
        raise SystemExit('checkpoint has no encoder; run train_counter first')
    encoder.load_state_dict(payload['encoder'])
    encoder.eval()

    bots = NetBot(net, device, greedy=True)
    opp = TablutNet().to(device)
    opp.eval()

    openings = build_openings(args.games, args.seed)
    env = BatchEnv(1, max_plies=400, use_hot_planes=True)

    rows = []
    for label, path in enumerate(args.style_ckpts):
        state = torch.load(path, map_location=device)
        opp.load_compatible_state_dict(state['model'] if 'model' in state else state)
        for g in range(args.games):
            env.reset()
            for a in openings[g % len(openings)]:
                env.step([a])
            model_attacker = (g % 2 == 0)
            for _ply in range(200):
                if env.done[0]:
                    break
                feat = torch.from_numpy(style_features(env)).to(device)
                with torch.no_grad():
                    pred = int(encoder(feat).argmax(dim=1)[0])
                rows.append({'label': label, 'pred': pred, 'ply': int(env.ply[0])})
                side = bool(env.attacker_to_move[0])
                if side == model_attacker:
                    action = bots.act(env)
                else:
                    action = NetBot(opp, device, greedy=True).act(env)
                env.step([int(action)])

    if not rows:
        raise SystemExit('no positions collected')

    def acc(subset):
        return round(float(np.mean([r['pred'] == r['label'] for r in subset])), 4) if subset else None

    early = [r for r in rows if r['ply'] <= args.first_plies]
    report = {
        'checkpoint': os.path.basename(args.ckpt),
        'styles': [os.path.basename(os.path.dirname(p)) for p in args.style_ckpts],
        'positions': len(rows),
        'chance': round(1.0 / len(args.style_ckpts), 4),
        'accuracy_overall': acc(rows),
        'accuracy_first_plies': acc(early) if early else None,
        'first_plies_positions': len(early),
        'per_style': {
            str(i): acc([r for r in rows if r['label'] == i])
            for i in range(len(args.style_ckpts))
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print('report -> %s' % args.report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
