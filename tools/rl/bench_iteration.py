"""End-to-end iteration cost under four configurations.

    set PYTHONPATH=<repo>\\.pylibs
    python -m tools.rl.bench_iteration
"""

import argparse
import time

import torch

from .env import BatchEnv
from .train_ppo import PPOTrainer, add_common_args


def measure(envs, rollout, minibatch, epochs, iters=4, label=''):
    from argparse import ArgumentParser
    args = add_common_args(ArgumentParser()).parse_args(
        ['--envs', str(envs), '--rollout', str(rollout),
         '--minibatch', str(minibatch), '--epochs', str(epochs), '--device', 'auto'])
    trainer = PPOTrainer(type('C', (), {k: v for k, v in vars(args).items()})())
    from .env import _fast_mask
    mask_impl = 'numba' if _fast_mask() is not None else 'python'

    trainer.collect()                                     # warm up allocator + cudnn
    trainer.update(trainer.collect())

    cs, us = [], []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        buf = trainer.collect()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        trainer.update(buf)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        cs.append(t1 - t0)
        us.append(t2 - t1)
    c, u = sum(cs) / len(cs), sum(us) / len(us)
    half = envs * rollout
    print('%-22s envs=%-4d mb=%-5d epochs=%d  mask=%-6s  collect %.2fs  update %.2fs  '
          'total %.2fs  %d half-moves  %.1f us/hm  %.0f hm/s'
          % (label, envs, minibatch, epochs, mask_impl, c, u, c + u, half,
             (c + u) * 1e6 / half, half / (c + u)))
    return c + u


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--iters', type=int, default=4)
    args = ap.parse_args(argv)

    print('device:', 'cuda' if torch.cuda.is_available() else 'cpu')
    measure(64, 64, 512, 4, args.iters, 'current')
    measure(128, 64, 1024, 4, args.iters, 'bigger batch')
    measure(256, 64, 2048, 4, args.iters, 'bigger still')
    measure(256, 64, 2048, 2, args.iters, 'fewer epochs')
    measure(512, 64, 2048, 2, args.iters, 'max batch')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
