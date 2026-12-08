"""Where the vectorised mask actually spends its time."""

import time

import numpy as np

from . import rules
from .bench_mask import ACT_OF, RAY_SAFE, RAY_VALID, bench, legal_mask_fast, make_env


def main():
    env = make_env(64, 12)
    print('piece_grid          %.3f ms' % bench(lambda e: e.piece_grid(), env))
    print('legal_mask (current)%.3f ms' % bench(lambda e: e.legal_mask(), env))
    print('legal_mask (vector) %.3f ms' % bench(legal_mask_fast, env))

    def grid_only(e):
        return e.piece_grid()

    def without_grid(e):
        boards = e.piece_grid()
        own = np.where(e.attacker_to_move[:, None], boards == rules.ATTACKER,
                       (boards == rules.DEFENDER) | (boards == rules.KING))
        for d in range(4):
            v = boards[:, RAY_SAFE[d]]
            passable = (v == rules.EMPTY) | (v == rules.CASTLE)
            stop = (v == rules.EMPTY) & RAY_VALID[d]
            slide = np.ones_like(passable)
            slide[:, :, 1:] = np.logical_and.accumulate(passable[:, :, :-1], axis=2)
            legal = slide & stop & own[:, :, None]
            b, sq, k = np.nonzero(legal)

    def prebuilt(boards, e):
        own = np.where(e.attacker_to_move[:, None], boards == rules.ATTACKER,
                       (boards == rules.DEFENDER) | (boards == rules.KING))
        for d in range(4):
            v = boards[:, RAY_SAFE[d]]
            passable = (v == rules.EMPTY) | (v == rules.CASTLE)
            stop = (v == rules.EMPTY) & RAY_VALID[d]
            slide = np.ones_like(passable)
            slide[:, :, 1:] = np.logical_and.accumulate(passable[:, :, :-1], axis=2)
            legal = slide & stop & own[:, :, None]
            b, sq, k = np.nonzero(legal)

    boards = env.piece_grid()
    print('vector, with grid   %.3f ms' % bench(without_grid, env))
    print('vector, no grid     %.3f ms' % bench(lambda e: prebuilt(boards, e), env))


if __name__ == '__main__':
    main()
