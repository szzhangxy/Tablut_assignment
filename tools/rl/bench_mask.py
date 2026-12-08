"""Vectorised ``legal_mask``: prototype, correctness check and speed comparison.

The shipped implementation walks every piece in Python and maps each reachable
square through a lookup table.  This version pre-computes, for each of the four
directions, the ray targets as a dense ``[81, 8]`` array, then evaluates every
game at once: sliding is a prefix-AND along the ray, stopping requires an empty
target, and the action index is a pre-computed lookup.

    python -m tools.rl.bench_mask --envs 64 256
"""

import argparse
import time

import numpy as np

from . import rules
from .env import ACTION_N, ACT_PER_SQ, BatchEnv, N_SQUARES

#: RAY_TGT[d][sq][k] = square reached by sliding k+1 steps from sq in direction d
#: ACT_OF[d][sq][k]  = the 2592-way action index for that move (-1 if out of board)
RAY_TGT = np.full((4, N_SQUARES, 8), -1, dtype=np.int32)
ACT_OF = np.full((4, N_SQUARES, 8), -1, dtype=np.int32)
for _d in range(4):
    for _sq in range(N_SQUARES):
        for _k, _t in enumerate(rules.RAYS[_sq][_d]):
            RAY_TGT[_d, _sq, _k] = _t
            ACT_OF[_d, _sq, _k] = _sq * ACT_PER_SQ + _d * 8 + _k

RAY_VALID = RAY_TGT >= 0
RAY_SAFE = np.where(RAY_VALID, RAY_TGT, 0)


def legal_mask_fast(env):
    """Same result as ``BatchEnv.legal_mask``, evaluated for all games at once."""
    n = env.n_envs
    boards = env.piece_grid()                                  # [n, 81] uint8
    own = np.where(env.attacker_to_move[:, None],
                   boards == rules.ATTACKER,
                   (boards == rules.DEFENDER) | (boards == rules.KING))
    live = ~env.done

    mask = np.zeros((n, ACTION_N), dtype=bool)
    for d in range(4):
        v = boards[:, RAY_SAFE[d]]                             # [n, 81, 8]
        passable = (v == rules.EMPTY) | (v == rules.CASTLE)
        stop = (v == rules.EMPTY) & RAY_VALID[d]
        slide = np.ones_like(passable)
        slide[:, :, 1:] = np.logical_and.accumulate(passable[:, :, :-1], axis=2)
        legal = slide & stop & own[:, :, None] & live[:, None, None]
        if not legal.any():
            continue
        b, sq, k = np.nonzero(legal)
        mask[b, ACT_OF[d][sq, k]] = True
    return mask


def make_env(envs, steps, seed=7):
    """A batch advanced a few steps so positions are not all the start position."""
    env = BatchEnv(envs)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        m = env.legal_mask()
        env.step([int(rng.choice(np.flatnonzero(row))) for row in m])
        done = np.flatnonzero(env.done)
        if done.size:
            env.reset(done)
    return env


def check(env, trials=30):
    """Compare against the shipped implementation, position by position."""
    rng = np.random.default_rng(11)
    for t in range(trials):
        old = env.legal_mask()
        new = legal_mask_fast(env)
        if not np.array_equal(old, new):
            diff = np.argwhere(old != new)
            b, a = diff[0]
            return 'mismatch at trial %d, env %d, action %d (old=%s new=%s)' % (
                t, b, a, old[b, a], new[b, a])
        m = old
        env.step([int(rng.choice(np.flatnonzero(row))) for row in m])
        done = np.flatnonzero(env.done)
        if done.size:
            env.reset(done)
    return None


def bench(fn, env, reps=60):
    for _ in range(10):
        fn(env)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(env)
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--envs', type=int, nargs='+', default=[64, 128, 256])
    args = ap.parse_args(argv)

    print('--- correctness (30 random positions per size) ---')
    ok = True
    for n in args.envs:
        err = check(make_env(n, 12))
        print('  envs=%-4d %s' % (n, 'identical' if err is None else err))
        ok = ok and err is None
    if not ok:
        raise SystemExit('mask mismatch - not safe to use')

    print('\n--- speed (median of 60 calls) ---')
    print('%6s %12s %12s %10s %12s' % ('envs', 'current ms', 'vectorised ms', 'speedup', 'us/game now->new'))
    for n in args.envs:
        env = make_env(n, 12)
        a = bench(lambda e: e.legal_mask(), env)
        b = bench(legal_mask_fast, env)
        print('%6d %12.2f %12.2f %9.1fx %6.1f -> %5.1f'
              % (n, a, b, a / b, a * 1e3 / n, b * 1e3 / n))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
