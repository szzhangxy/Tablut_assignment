"""Stage 3: opponent profiling and counter-play.

Switches on the input planes that stages 1-2 keep at zero:

* ``8..11`` - the last four opponent moves (hot-map planes)
* ``12..15`` - the 4-way style posterior produced by ``OpponentEncoder``

The encoder only ever sees :func:`tools.rl.profile.style_features` (behaviour),
never the opponent's identity; the true style label is used **only** to supervise
that encoder with a cross-entropy term.  The posterior is detached before it is
written into the observation planes, so the policy cannot back-propagate into
the encoder and the encoder stays an honest predictor.

Opponent pool: stage-2 style nets (60%) + rule opponents (random / 1-ply /
soft-1-ply), while the snapshot pool keeps supplying self-play history.

    python -m tools.rl.train_counter --init <base> \
        --style-ckpts <style-aggressive>/ckpt_final.pt <style-tactical>/ckpt_final.pt \
        --use-encoder 1 --hot-planes 1 --zero-planes 8-15 --iters 300
"""

import argparse
import glob
import os

from . import train_ppo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    train_ppo.add_common_args(ap)
    ap.add_argument('--style-glob', default=None,
                    help='glob for stage-2 checkpoints (alternative to --style-ckpts)')
    args = ap.parse_args(argv)
    if args.iters == 600:
        args.iters = 300
    if args.lr == 3e-4:
        args.lr = 1e-4

    if not args.style_ckpts and args.style_glob:
        args.style_ckpts = sorted(glob.glob(args.style_glob))
    if not args.style_ckpts:
        raise SystemExit('stage 3 needs at least one stage-2 checkpoint (--style-ckpts)')
    if not args.use_encoder:
        args.use_encoder = 1
        args.hot_planes = 1
        if not args.zero_planes:
            args.zero_planes = '8-15'
    if not args.init:
        raise SystemExit('--init <base checkpoint> is required for stage 3')
    if args.run == 'ppo-base':
        args.run = 'counter-v1'
    print('style opponents: %s' % ', '.join(os.path.basename(p) for p in args.style_ckpts),
          flush=True)
    return train_ppo.run(args)


if __name__ == '__main__':
    raise SystemExit(main())
