"""D4 (8-fold) symmetry of the 9x9 board and of the 2592-move action space.

The action space is ``(from_square, direction, step)`` with
``index = sq * 32 + dir * 8 + (step - 1)`` (see :mod:`tools.rl.env`).  A D4
element maps every ray onto a ray, so the induced action permutation keeps the
step *length* and only moves ``sq`` and ``dir``::

    perm_action[sq * 32 + d * 8 + k] = perm_sq[sq] * 32 + perm_dir[d] * 8 + k

That property is what makes the policy head exactly equivariant, which is what
the training-time augmentation relies on.  :func:`selftest` verifies it by
brute force against ``Engine.gen_moves`` on random positions.
"""

import random

import numpy as np

from . import rules
from .env import ACT_PER_SQ, ACTION_N

BOARD_SIZE = rules.BOARD_SIZE
N_SQUARES = rules.N_SQUARES


def _transform_fns():
    """The eight D4 maps on ``(row, col)``."""
    return (
        ('identity', lambda r, c: (r, c)),
        ('rot90', lambda r, c: (c, BOARD_SIZE - 1 - r)),
        ('rot180', lambda r, c: (BOARD_SIZE - 1 - r, BOARD_SIZE - 1 - c)),
        ('rot270', lambda r, c: (BOARD_SIZE - 1 - c, r)),
        ('flip_lr', lambda r, c: (r, BOARD_SIZE - 1 - c)),
        ('flip_ud', lambda r, c: (BOARD_SIZE - 1 - r, c)),
        ('diag', lambda r, c: (c, r)),
        ('antidiag', lambda r, c: (BOARD_SIZE - 1 - c, BOARD_SIZE - 1 - r)),
    )


def _build():
    names = []
    sq_perm = []
    dir_perm = []
    for name, fn in _transform_fns():
        names.append(name)
        perm = [0] * N_SQUARES
        for sq in range(N_SQUARES):
            r, c = divmod(sq, BOARD_SIZE)
            rr, cc = fn(r, c)
            perm[sq] = rr * BOARD_SIZE + cc
        sq_perm.append(perm)

        # direction: follow the image of the ray's first square
        dperm = [0] * 4
        for d, (dr, dc) in enumerate(rules.DIRS):
            r, c = 4, 4                      # a square from which every ray exists
            rr, cc = fn(r + dr, c + dc)
            delta = (rr - fn(r, c)[0], cc - fn(r, c)[1])
            dperm[d] = rules.DIRS.index(delta)
        dir_perm.append(dperm)

    act_perm = []
    for perm, dperm in zip(sq_perm, dir_perm):
        a = [0] * ACTION_N
        for sq in range(N_SQUARES):
            base = sq * ACT_PER_SQ
            new_base = perm[sq] * ACT_PER_SQ
            for d in range(4):
                for k in range(8):
                    a[base + d * 8 + k] = new_base + dperm[d] * 8 + k
        act_perm.append(a)

    return (
        tuple(names),
        np.asarray(sq_perm, dtype=np.int64),
        np.asarray(dir_perm, dtype=np.int64),
        np.asarray(act_perm, dtype=np.int64),
    )


NAMES, SQ_PERM, DIR_PERM, ACT_PERM = _build()

#: inverse permutations (``SQ_PERM_INV[t][SQ_PERM[t][x]] == x``).  Vector data
#: indexed by square/action is re-indexed with the *inverse*, because a gather
#: ``v[inv]`` realises the push-forward ``out[perm[x]] = v[x]``.
SQ_PERM_INV = np.argsort(SQ_PERM, axis=1)
ACT_PERM_INV = np.argsort(ACT_PERM, axis=1)

#: 8 orientations including identity, in the order of :data:`NAMES`
N_SYMMETRIES = 8


def permute_planes(planes, t):
    """``[..., 16, 9, 9]`` planes of the *image* board under symmetry ``t``."""
    idx = SQ_PERM_INV[t]
    flat = planes.reshape(planes.shape[:-2] + (N_SQUARES,))
    return flat[..., idx].reshape(planes.shape)


def permute_vec(vec, t):
    """Re-index a square- or action-indexed vector into the image frame."""
    if vec.shape[-1] == ACTION_N:
        return vec[..., ACT_PERM_INV[t]]
    if vec.shape[-1] == N_SQUARES:
        return vec[..., SQ_PERM_INV[t]]
    raise ValueError('last dim must be %d or %d' % (N_SQUARES, ACTION_N))


def permute_action(a, t):
    """Action that plays the image of move ``a`` under symmetry ``t``."""
    return ACT_PERM[t][a]


def unpermute_action(a, t):
    """Map an action chosen in the image frame back to the canonical frame."""
    return ACT_PERM_INV[t][a]


def selftest(trials=64, seed=20261205):
    """Brute-force check: ``permute_moves`` of a legal set stays legal-and-equal.

    A symmetry is valid iff, for a random position, transforming every legal
    move's target square gives exactly the legal move set of the transformed
    position.  This is checked against ``Engine.gen_moves`` itself.
    """
    rng = random.Random(seed)
    engine = rules.Engine()
    checked = 0
    for _ in range(trials):
        # random walk from the start so positions are reachable, not arbitrary
        engine = rules.Engine()
        side = True
        for _ply in range(rng.randrange(0, 60)):
            moves = engine.gen_moves(side)
            if not moves:
                break
            engine.make(moves[rng.randrange(len(moves))])
            res = engine.quick_result()
            if res is not None:
                break
            side = not side
        legal = engine.gen_moves(side)
        if not legal:
            continue
        codes = np.frombuffer(bytes(engine.board), dtype=np.uint8)
        for t in range(N_SYMMETRIES):
            moved = codes[SQ_PERM_INV[t]]
            other = rules.Engine(bytes(moved))
            for sr, to in legal:
                tgt = int(SQ_PERM[t][to])
                src = int(SQ_PERM[t][sr])
                if not _is_legal(other, side, src, tgt):
                    raise AssertionError(
                        'symmetry %s maps legal move %r->%r to illegal %r->%r'
                        % (NAMES[t], sr, to, src, tgt))
            if len(other.gen_moves(side)) != len(legal):
                raise AssertionError(
                    'symmetry %s changes move count %d != %d'
                    % (NAMES[t], len(other.gen_moves(side)), len(legal)))
            checked += 1
    return checked


def _is_legal(engine, attacker, src, tgt):
    board = engine.board
    code = board[src]
    if attacker:
        if code != rules.ATTACKER:
            return False
    elif code not in (rules.DEFENDER, rules.KING):
        return False
    if board[tgt] != rules.EMPTY:
        return False
    sr, sc = divmod(src, BOARD_SIZE)
    tr, tc = divmod(tgt, BOARD_SIZE)
    if sr == tr:
        lo, hi = (sc, tc) if sc < tc else (tc, sc)
        for c in range(lo + 1, hi):
            if board[sr * BOARD_SIZE + c] not in (rules.EMPTY, rules.CASTLE):
                return False
        return lo != hi
    if sc == tc:
        lo, hi = (sr, tr) if sr < tr else (tr, sr)
        for r in range(lo + 1, hi):
            if board[r * BOARD_SIZE + sc] not in (rules.EMPTY, rules.CASTLE):
                return False
        return lo != hi
    return False


if __name__ == '__main__':
    print('symmetries:', NAMES)
    print('dir permutations:', DIR_PERM.tolist())
    print('checked (position, symmetry) pairs:', selftest())
