"""Fixed-size context shared by the sandbox and standalone bot export."""

import numpy as np

from .rules import NEIGH


class BoardContext:
    def __init__(self):
        self.ambush = np.zeros((2, 81), dtype=np.float32)
        self.traffic = np.zeros(81, dtype=np.float32)

    def update(self, mover, src, tgt, captured):
        ours = self.ambush[int(mover)]
        theirs = self.ambush[int(not mover)]
        ours[src] = 0.0
        ours[tgt] = 0.0
        self.traffic *= 0.80
        self.traffic[src] = min(1.0, self.traffic[src] + 0.4)
        self.traffic[tgt] = min(1.0, self.traffic[tgt] + 0.8)
        for sq, _ in captured:
            self.ambush[:, sq] = 0.0
            self.traffic[sq] = 1.0
        for sq in NEIGH[tgt]:
            if sq >= 0 and theirs[sq] > 0:
                theirs[sq] *= 0.30
        self.ambush *= 0.92
        self.ambush[self.ambush < 0.05] = 0.0
        if not captured:
            ours[tgt] = 1.0

    def write(self, planes, engine, side, history, moves=None):
        planes[0] = self.ambush[int(side)]
        planes[1] = self.ambush[int(not side)]
        planes[2] = self.traffic
        warning = planes[3]
        warning.fill(0.0)
        if not history or (len(history) == 1 and engine.key(side) in history):
            return
        for src, tgt in engine.gen_moves(side) if moves is None else moves:
            if warning[tgt]:
                continue
            engine.make((src, tgt))
            try:
                if (engine.key(not side) in history and engine.quick_result() is None
                        and engine.has_any_move(not side)):
                    warning[tgt] = 1.0
            finally:
                engine.unmake()
