"""Stage 2: reward-shaping fine-tune that splits the base model into styles.

Each style starts from ``base_ckpt.pt`` (weights only, fresh optimiser) and
differs *only* in the shaping term, so behavioural differences cannot come from
a different network or a different opponent pool.

The shaping vector is ``(capture, step, king_pressure, king_escape, draw)`` in
mover units; see :func:`tools.rl.train_ppo._style_reward` for the exact maths.
``king_pressure`` rewards attackers closing on the king, ``king_escape`` rewards
the king moving toward an edge, and both flip sign with the side to move, so one
vector describes a *style* rather than a role.

    python -m tools.rl.train_styles --style aggressive \
        --init <rl-work>/ppo-base/ckpt_final.pt --iters 200 --run style-aggressive
"""

import argparse

from . import train_ppo

#: name -> (capture, step, king_pressure, king_escape, draw)
STYLES = {
    'base':         (0.00, 0.000, 0.000, 0.000, 0.00),
    'aggressive':   (0.05, -0.002, 0.020, 0.000, -0.20),
    'conservative': (0.00, 0.000, -0.005, 0.020, 0.00),
    'tactical':     (0.02, 0.001, 0.010, 0.000, 0.05),
}

DESCRIPTION = {
    'base': 'unchanged stage-1 reward (control)',
    'aggressive': 'captures +0.05, draws -0.2, -0.002/ply, +0.02 attacker pressure',
    'conservative': 'no capture bonus, +0.02 king escape, -0.005 attacker pressure',
    'tactical': 'captures +0.02, +0.001/ply, draws +0.05, mild pressure',
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    train_ppo.add_common_args(ap)
    ap.add_argument('--style', choices=sorted(STYLES), default='aggressive')
    args = ap.parse_args(argv)
    if args.iters == 600:                      # the shared default, override it
        args.iters = 250
    if args.lr == 3e-4:                        # fine-tuning starts slower
        args.lr = 1e-4

    if not args.init:
        raise SystemExit('--init <base checkpoint> is required for a style run')
    if not args.run or args.run == 'ppo-base':
        args.run = 'style-' + args.style
    args.style_weights = STYLES[args.style]
    print('style=%s  weights=%s\n  %s'
          % (args.style, STYLES[args.style], DESCRIPTION[args.style]), flush=True)
    return train_ppo.run(args)


if __name__ == '__main__':
    raise SystemExit(main())
