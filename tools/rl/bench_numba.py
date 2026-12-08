"""Benchmark: numba-compiled move generation vs the shipped Python version.

    set PYTHONPATH=<repo>\\.pylibs
    python -m tools.rl.bench_numba --envs 64 128 256
"""

import argparse
import time

import numpy as np

from .bench_mask import make_env
from .env import BatchEnv
from .mask_numba import legal_mask_numba, warmup


def check(env, trials=30, seed=11):
    rng = np.random.default_rng(seed)
    for t in range(trials):
        old = env.legal_mask()
        new = legal_mask_numba(env)
        if not np.array_equal(old, new):
            diff = np.argwhere(old != new)[0]
            b, a = int(diff[0]), int(diff[1])
            return 'mismatch: trial %d env %d action %d old=%s new=%s' % (
                t, b, a, bool(old[b, a]), bool(new[b, a]))
        env.step([int(rng.choice(np.flatnonzero(row))) for row in old])
        done = np.flatnonzero(env.done)
        if done.size:
            env.reset(done)
    return None


def bench(fn, env, reps=80):
    for _ in range(10):
        fn(env)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(env)
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return times[len(times) // 2]


def python_mask(env):
    """``env.legal_mask`` with the compiled kernel forced off.

    ``BatchEnv.legal_mask`` picks the numba path as soon as it is importable, so
    calling it directly would compare numba against itself.
    """
    from . import env as env_mod
    saved = env_mod._FAST_MASK
    env_mod._FAST_MASK = None
    try:
        return env.legal_mask()
    finally:
        env_mod._FAST_MASK = saved


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--envs', type=int, nargs='+', default=[64, 128, 256])
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    warmup()
    print('JIT compile (one-off per process): %.1f s' % (time.perf_counter() - t0))

    print('\n--- correctness ---')
    for n in args.envs:
        err = check(make_env(n, 12))
        print('  envs=%-4d %s' % (n, 'identical to shipped version' if err is None else err))
        if err:
            raise SystemExit('mismatch')

    print('\n--- speed (median of 80 calls) ---')
    print('%6s %13s %13s %9s %16s' % ('envs', 'python ms', 'numba ms', 'speedup', 'us/game py->nb'))
    for n in args.envs:
        env = make_env(n, 12)
        a = bench(python_mask, env)
        b = bench(legal_mask_numba, env)
        print('%6d %13.2f %13.2f %8.1fx %7.1f -> %5.1f'
              % (n, a, b, a / b, a * 1e3 / n, b * 1e3 / n))

    print('\n--- projected collection step (forward + mask + engine) ---')
    print('%6s %11s %11s %11s %11s %13s' %
          ('envs', 'fwd ms', 'py mask', 'nb mask', 'engine', 'us/half-move nb'))
    import torch
    from .model import TablutNet
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    from .batch_scaling import measure_forward
    for n in args.envs:
        fwd = measure_forward(TablutNet().to(dev).eval(), dev, n)
        env = make_env(n, 12)
        a = bench(python_mask, env)
        b = bench(legal_mask_numba, env)
        engine = 0.87 * n / 64.0
        tot = fwd + b + engine
        print('%6d %11.2f %11.2f %11.2f %11.2f %13.1f' %
              (n, fwd, a, b, engine, tot * 1e3 / n))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
