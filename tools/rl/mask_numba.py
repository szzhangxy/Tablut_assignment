"""numba-compiled move generation, benchmarked against the pure-Python engine.

The shipped ``BatchEnv.legal_mask`` walks 128 pieces per game in Python and maps
every reachable square through a lookup table.  This module does the same work in
one compiled function over a dense board array.

Design notes
------------
The 2592-way action index is ``sq * 32 + dir * 8 + step``.  For a fixed direction
the ray of a square is a contiguous run of squares, so the whole mask can be
produced by, for each direction, walking outward until a blocker is met.

The board is passed as ``uint8 [n, 81]`` and the result as ``bool [n, 2592]``;
nothing is allocated per game.

This file is a benchmark, not the shipped path: whether it replaces
``legal_mask`` depends on the measured numbers.
"""

import numpy as np

try:
    from numba import njit
except Exception:                                    # pragma: no cover
    njit = None

from . import rules
from .env import ACT_PER_SQ, ACTION_N, N_SQUARES

EMPTY = rules.EMPTY
CASTLE = rules.CASTLE
ATTACKER = rules.ATTACKER
DEFENDER = rules.DEFENDER
KING = rules.KING

#: flat ray tables for the compiled kernel: RAY[sq * 4 + d, k] and RAY_LEN[sq * 4 + d]
RAY = np.full((N_SQUARES * 4, 8), -1, dtype=np.int32)
RAY_LEN = np.zeros(N_SQUARES * 4, dtype=np.int32)
for _sq in range(N_SQUARES):
    for _d in range(4):
        _ray = rules.RAYS[_sq][_d]
        RAY_LEN[_sq * 4 + _d] = len(_ray)
        for _k, _t in enumerate(_ray):
            RAY[_sq * 4 + _d, _k] = _t


if njit is not None:
    @njit(cache=False, fastmath=False)
    def _mask_kernel(boards, attacker_to_move, done, ray, ray_len, out):
        n = boards.shape[0]
        for i in range(n):
            if done[i]:
                continue
            att = attacker_to_move[i]
            for sq in range(N_SQUARES):
                code = boards[i, sq]
                if att:
                    if code != ATTACKER:
                        continue
                else:
                    if code != DEFENDER and code != KING:
                        continue
                for d in range(4):
                    key = sq * 4 + d
                    length = ray_len[key]
                    for k in range(length):
                        t = ray[key, k]
                        v = boards[i, t]
                        if v == EMPTY:
                            # out is 2-D: a flat index here would be read as a row
                            # index and walk off the array
                            out[i, sq * ACT_PER_SQ + d * 8 + k] = True
                        elif v == CASTLE:
                            continue
                        else:
                            break
else:                                                # pragma: no cover
    def _mask_kernel(*args, **kwargs):
        raise RuntimeError('numba is not available')


def warmup():
    """Compile the kernel once (first call would otherwise pay JIT time)."""
    boards = np.zeros((1, N_SQUARES), dtype=np.uint8)
    att = np.zeros(1, dtype=np.bool_)
    done = np.zeros(1, dtype=np.bool_)
    out = np.zeros((1, ACTION_N), dtype=np.bool_)
    _mask_kernel(boards, att, done, RAY, RAY_LEN, out)
    return out


def legal_mask_numba(env):
    """Drop-in replacement for ``BatchEnv.legal_mask`` using the compiled kernel."""
    boards = env.piece_grid()
    out = np.zeros((env.n_envs, ACTION_N), dtype=np.bool_)
    _mask_kernel(boards, env.attacker_to_move, env.done, RAY, RAY_LEN, out)
    return out
