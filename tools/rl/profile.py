"""Observable behaviour features for the stage-3 opponent encoder.

The encoder never sees the opponent's identity - only what the opponent has
actually been doing.  Every quantity is derived from the last ``window`` moves
that the *opponent* played (the engine records per-move piece deltas and the
king square, so no extra bookkeeping is needed).

``0`` mean slide length / 8          long slides = mobile, restless play
``1`` share of moves landing next to the king    pressure on the king
``2`` captures per opponent move     aggression
``3`` lost pieces per opponent move  willingness to trade
``4`` share of moves that undo the previous move repetition / probing
``5`` king relocation per move       how much the king is being walked
``6`` share of moves inside the castle box       defensive cohesion
``7`` ply progress (0..1)            phase of the game

The vector is the encoder's whole input; it is deliberately small and
role-symmetric so that a style label means the same thing for either side.
"""

import numpy as np

from . import rules
from .env import MAX_PLIES

FEATURE_DIM = 8


def style_features(env, window=8):
    """``[n, FEATURE_DIM]`` float32 behaviour summary for every game."""
    n = env.n_envs
    out = np.zeros((n, FEATURE_DIM), dtype=np.float32)
    for i in range(n):
        side = bool(env.attacker_to_move[i])
        own = [mv for mv in env.move_trace[i] if mv[0] != side][-window:]
        out[i, 7] = min(1.0, env.ply[i] / float(MAX_PLIES))
        if not own:
            continue

        step_sum = 0
        near_king = 0
        captures = 0
        losses = 0
        undo = 0
        king_moves = 0
        castle_box = 0
        prev_src = None
        for is_att, src, tgt, da, dd, k0, k1 in own:
            sr, sc = divmod(src, rules.BOARD_SIZE)
            tr, tc = divmod(tgt, rules.BOARD_SIZE)
            step_sum += abs(tr - sr) + abs(tc - sc)
            if k1 >= 0:
                kr, kc = divmod(k1, rules.BOARD_SIZE)
                if abs(kr - tr) + abs(kc - tc) == 1:
                    near_king += 1
            if k0 >= 0 and k1 >= 0 and k0 != k1:
                king_moves += 1
            if is_att:
                captures += dd
                losses += da
            else:
                captures += da
                losses += dd
            if prev_src is not None and tgt == prev_src:
                undo += 1
            prev_src = src
            if abs(4 - tr) + abs(4 - tc) <= 2:
                castle_box += 1

        m = float(len(own))
        out[i, 0] = step_sum / m / 8.0
        out[i, 1] = near_king / m
        out[i, 2] = captures / m
        out[i, 3] = losses / m
        out[i, 4] = undo / m
        out[i, 5] = king_moves / m
        out[i, 6] = castle_box / m
    return out


__all__ = ['style_features', 'FEATURE_DIM']
