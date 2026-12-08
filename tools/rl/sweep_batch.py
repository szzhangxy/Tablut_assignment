"""Sweep batch size to find where the time saving flattens out.

Two curves are measured:

* pure collection cost per half-move (forward + mask + engine) - this shows
  where amortising the fixed per-call GPU overhead stops helping;
* whole-iteration cost with the update included, scaling ``minibatch`` with the
  batch so the number of gradient steps per iteration stays sane.

    set PYTHONPATH=<repo>\\.pylibs
    python -m tools.rl.sweep_batch
"""

import argparse
import time

import numpy as np
import torch

from .env import BatchEnv, _fast_mask
from .model import TablutNet
from .train_ppo import PPOTrainer, add_common_args


def bench(fn, env, reps=40):
    for _ in range(8):
        fn(env)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(env)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2]


def collect_cost(envs, steps=40):
    """Per half-move cost of one collection step."""
    env = BatchEnv(envs)
    rng = np.random.default_rng(3)
    for _ in range(6):                      # leave the opening position
        m = env.legal_mask()
        env.step([int(rng.choice(np.flatnonzero(r))) for r in m])
        d = np.flatnonzero(env.done)
        if d.size:
            env.reset(d)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = TablutNet().to(device).eval()
    obs = torch.randn(envs, 16, 9, 9, device=device)
    mask = torch.ones(envs, 2592, dtype=torch.bool, device=device)

    def forward(_):
        with torch.no_grad():
            net(obs)
        torch.cuda.synchronize() if device.type == 'cuda' else None

    fwd = bench(forward, None, reps=steps)
    msk = bench(lambda e: e.legal_mask(), env, reps=steps)

    def step(_):
        m = env.legal_mask()
        env.step([int(x) for x in np.argmax(m, axis=1)])
        d = np.flatnonzero(env.done)
        if d.size:
            env.reset(d)
    eng = bench(step, None, reps=steps) - msk
    total = fwd + msk + max(eng, 0)
    return fwd, msk, eng, total


def iteration_cost(envs, minibatch, epochs, rollout=64, iters=3):
    from argparse import ArgumentParser
    args = add_common_args(ArgumentParser()).parse_args(
        ['--envs', str(envs), '--rollout', str(rollout), '--minibatch', str(minibatch),
         '--epochs', str(epochs), '--device', 'auto'])
    tr = PPOTrainer(type('C', (), {k: v for k, v in vars(args).items()})())
    tr.collect()
    tr.update(tr.collect())
    cs, us = [], []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        buf = tr.collect()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        tr.update(buf)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        cs.append(t1 - t0)
        us.append(t2 - t1)
    return sum(cs) / len(cs), sum(us) / len(us)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--envs', type=int, nargs='+',
                    default=[64, 128, 192, 256, 384, 512, 768, 1024])
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--skip-iteration', action='store_true')
    args = ap.parse_args(argv)

    print('mask implementation:', 'numba' if _fast_mask() is not None else 'python')
    print('\n--- collection step: cost per half-move vs batch ---')
    print('%6s %9s %9s %9s %10s %12s %8s' %
          ('envs', 'fwd ms', 'mask ms', 'engine ms', 'total ms', 'us/half-move', 'vs prev'))
    prev = None
    base = None
    for n in args.envs:
        fwd, msk, eng, tot = collect_cost(n)
        per = tot * 1e6 / n
        if base is None:
            base = per
        gain = '' if prev is None else '%+6.1f%%' % ((per / prev - 1) * 100)
        print('%6d %9.2f %9.3f %9.2f %10.2f %12.1f %8s'
              % (n, fwd * 1e3, msk * 1e3, eng * 1e3, tot * 1e3, per, gain))
        prev = per

    if args.skip_iteration:
        return 0

    print('\n--- whole iteration (minibatch = envs*8, epochs=%d) ---' % args.epochs)
    print('%6s %10s %9s %9s %11s %12s %8s' %
          ('envs', 'minibatch', 'collect s', 'update s', 'half-moves', 'us/half-move', 'vs prev'))
    prev = None
    for n in args.envs:
        mb = max(512, min(2048, n * 8))
        c, u = iteration_cost(n, mb, args.epochs)
        half = n * 64
        per = (c + u) * 1e6 / half
        gain = '' if prev is None else '%+6.1f%%' % ((per / prev - 1) * 100)
        print('%6d %10d %9.2f %9.2f %11d %12.1f %8s'
              % (n, mb, c, u, half, per, gain))
        prev = per
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
