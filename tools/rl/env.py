"""Lock-step batched Tablut sandbox for RL.

One process owns ``B`` independent games and advances them all by one half-move
per :meth:`BatchEnv.step`.  Rules come from the frozen release engine
(:mod:`tools.rl.rules`), never from a re-implementation, and the whole class is
cross-checked against ``required_files/Tablut.py`` by
``tools/rl/check_referee.py``.

Action space (2592)::

    a = sq * 32 + dir * 8 + (step - 1)          sq in 0..80, dir in 0..3, step 1..8

``dir`` follows ``rules.DIRS`` = (up, down, left, right) and ``step`` is the
slide length, so the action *is* the move: ``(sq -> RAYS[sq][dir][step-1])``.
A padded 32-wide block per origin square keeps the layout dense enough for a
conv-style policy head and lets D4 symmetries act as pure index permutations
(:mod:`tools.rl.symmetry`).

Observation: 16 planes of 9x9, float32, ``[B, 16, 9, 9]``::

    0..2    A / D / K one-hot
    3       castle square (4,4) - see note below
    4       edge squares (king escape line)
    5       side to move: all 1.0 = attacker, all 0.0 = defender
    6       (a_count + d_count) / 24.0
    7       ply / MAX_PLIES
    8..11   mover/opponent ambush, decayed traffic, repetition destinations
    12..15  opponent style posterior broadcast, zero in stages 1-2

Note on plane 3: the castle square is a *constant* mask.  The engine stores the
vacated-castle marker ``'X'`` only on square 40, and no piece can ever land
there again (``gen_moves`` slides over ``CASTLE`` and never stops on it), so for
every non-terminal position "centre is empty" and "centre holds ``'X'``" are the
same statement.  The one exception, a king captured while on the castle, leaves
``'.'`` and ends the game immediately (``k_count == 0`` -> attacker win), so no
such position is ever observed.
"""

import numpy as np

from . import rules
from .context import BoardContext

BOARD_SIZE = rules.BOARD_SIZE
N_SQUARES = rules.N_SQUARES

ACT_PER_SQ = 32
N_DIRS = 4
MAX_STEP = 8
ACTION_N = N_SQUARES * ACT_PER_SQ          # 2592

C_IN = 16
MAX_PLIES = 160

# plane indices
P_A, P_D, P_K = 0, 1, 2
P_CASTLE, P_EDGE, P_SIDE = 3, 4, 5
P_PIECES, P_PLY = 6, 7
P_HOT = 8                                   # 8..11
P_PROFILE = 12                              # 12..15


def _build_tables():
    pair_to_act = np.full(N_SQUARES * N_SQUARES, -1, dtype=np.int32)
    act_from = np.full(ACTION_N, -1, dtype=np.int32)
    act_to = np.full(ACTION_N, -1, dtype=np.int32)
    for sq in range(N_SQUARES):
        for d in range(N_DIRS):
            for i, t in enumerate(rules.RAYS[sq][d]):
                a = sq * ACT_PER_SQ + d * 8 + i
                pair_to_act[sq * N_SQUARES + t] = a
                act_from[a] = sq
                act_to[a] = t
    return pair_to_act, act_from, act_to


PAIR_TO_ACT, ACT_FROM, ACT_TO = _build_tables()

#: number of (from, to) pairs realised by the action space (rest are padding)
N_REAL_ACTIONS = int((PAIR_TO_ACT >= 0).sum())

CASTLE_MASK = np.zeros(N_SQUARES, dtype=np.float32)
CASTLE_MASK[rules.CENTER] = 1.0
EDGE_MASK = np.asarray(rules.EDGE, dtype=np.float32)


def action_to_move(a):
    """``2592`` action index -> ``(from_square, to_square)``."""
    return int(ACT_FROM[a]), int(ACT_TO[a])


def move_to_action(sr, t):
    """``(from_square, to_square)`` -> action index, or ``-1`` if not a ray move."""
    return int(PAIR_TO_ACT[sr * N_SQUARES + t])


_FAST_MASK = None
_FAST_MASK_TRIED = False


def _fast_mask():
    """The numba-compiled mask function, or ``None`` if it cannot be used.

    Resolved once: a missing numba (it lives in the workspace ``.pylibs`` and is
    only visible with ``PYTHONPATH`` set) must not break the pure-Python path.
    """
    global _FAST_MASK, _FAST_MASK_TRIED
    if not _FAST_MASK_TRIED:
        _FAST_MASK_TRIED = True
        try:
            from .mask_numba import legal_mask_numba, warmup
            warmup()
            _FAST_MASK = legal_mask_numba
        except Exception:
            _FAST_MASK = None
    return _FAST_MASK


class BatchEnv(object):
    """``n_envs`` independent games advanced in lock-step.

    Parameters
    ----------
    n_envs : int
        Number of parallel games.
    max_plies : int
        Half-move cap.  Reaching it ends the game with ``truncated=True`` and
        reward 0 so the trainer bootstraps with the value head.
    use_hot_planes : bool
        Fill planes 8..11 with spatial context.
    """

    def __init__(self, n_envs=64, max_plies=MAX_PLIES, use_hot_planes=True):
        self.n_envs = int(n_envs)
        self.max_plies = int(max_plies)
        self.use_hot_planes = bool(use_hot_planes)

        self.engines = [rules.Engine() for _ in range(self.n_envs)]
        self.attacker_to_move = np.ones(self.n_envs, dtype=bool)
        self.ply = np.zeros(self.n_envs, dtype=np.int32)
        self.done = np.zeros(self.n_envs, dtype=bool)
        self.truncated = np.zeros(self.n_envs, dtype=bool)
        self.result = np.empty(self.n_envs, dtype=object)
        self.end_reason = np.empty(self.n_envs, dtype=object)
        self.hist_list = [[] for _ in range(self.n_envs)]
        self.hist_set = [set() for _ in range(self.n_envs)]
        self.contexts = [None] * self.n_envs
        #: most recent half-moves as ``(mover_was_attacker, from_sq, to_sq)``
        self.move_trace = [[] for _ in range(self.n_envs)]
        #: opponent move trace: list of (origin, target) per env, newest last
        self.opp_trace = [[] for _ in range(self.n_envs)]
        #: shaping coefficient applied to captures (positive = reward the capturer)
        self.shaping = 0.0
        self._last_caps = np.zeros(self.n_envs, dtype=np.float32)
        self.reset()

    # -- lifecycle ----------------------------------------------------
    def reset(self, idx=None, codes=None, attacker_to_move=True):
        """Restart all games (``idx=None``) or the listed subset."""
        indices = range(self.n_envs) if idx is None else idx
        for i in indices:
            if codes is None:
                engine = rules.Engine()
            else:
                engine = rules.Engine(bytes(codes))
            self.engines[i] = engine
            self.attacker_to_move[i] = bool(attacker_to_move)
            self.ply[i] = 0
            self.done[i] = False
            self.truncated[i] = False
            self.result[i] = rules.ONGOING
            self.end_reason[i] = None
            hist = [engine.key(bool(attacker_to_move))]
            self.hist_list[i] = hist
            self.hist_set[i] = set(hist)
            self.contexts[i] = BoardContext() if self.use_hot_planes else None
            self.opp_trace[i] = []
            self.move_trace[i] = []
            self._last_caps[i] = 0.0

    # -- observation --------------------------------------------------
    def piece_grid(self):
        """``[n, 81]`` uint8 of raw engine codes."""
        return np.stack([np.frombuffer(e.board, dtype=np.uint8) for e in self.engines])

    def observe(self, profile=None, out=None):
        """Return ``[n, 16, 9, 9]`` float32 planes (and optionally ``out``)."""
        n = self.n_envs
        grid = self.piece_grid()
        if out is None:
            planes = np.zeros((n, C_IN, N_SQUARES), dtype=np.float32)
        else:
            planes = out.reshape(n, C_IN, N_SQUARES)
            planes.fill(0.0)

        planes[:, P_A] = (grid == rules.ATTACKER)
        planes[:, P_D] = (grid == rules.DEFENDER)
        planes[:, P_K] = (grid == rules.KING)
        planes[:, P_CASTLE] = CASTLE_MASK
        planes[:, P_EDGE] = EDGE_MASK
        planes[:, P_SIDE] = self.attacker_to_move[:, None]

        pieces = (grid == rules.ATTACKER).sum(1) + (grid == rules.DEFENDER).sum(1)
        planes[:, P_PIECES] = (pieces / 24.0)[:, None]
        planes[:, P_PLY] = (self.ply / float(self.max_plies))[:, None]

        if self.use_hot_planes:
            for i in range(n):
                self.contexts[i].write(planes[i, P_HOT:P_PROFILE], self.engines[i],
                                       bool(self.attacker_to_move[i]), self.hist_set[i],
                                       () if self.done[i] else None)

        if profile is not None:
            prof = np.asarray(profile, dtype=np.float32).reshape(n, 4)
            planes[:, P_PROFILE:P_PROFILE + 4] = prof[:, :, None]

        return planes.reshape(n, C_IN, BOARD_SIZE, BOARD_SIZE)

    def legal_mask(self):
        """``[n, 2592]`` bool legal-action mask.

        Uses the numba-compiled kernel when it is importable (2.5 us/game vs
        86 us/game for the pure-Python walk).  The Python path stays as the
        fallback and as the reference the compiled version is checked against.
        """
        kernel = _fast_mask()
        if kernel is not None:
            return kernel(self)
        mask = np.zeros((self.n_envs, ACTION_N), dtype=bool)
        for i in range(self.n_envs):
            if self.done[i]:
                continue
            row = mask[i]
            engine = self.engines[i]
            attacker = bool(self.attacker_to_move[i])
            for sr, t in engine.gen_moves(attacker):
                row[PAIR_TO_ACT[sr * N_SQUARES + t]] = True
        return mask

    # -- transition ---------------------------------------------------
    def step(self, actions):
        """Advance every live game by one half-move.

        Returns ``(reward, done)`` as float32 / bool arrays of length ``n``.
        ``reward`` is from the perspective of the side that just moved.  Games
        already finished are left untouched (zero reward).
        """
        n = self.n_envs
        reward = np.zeros(n, dtype=np.float32)
        for i in range(n):
            if self.done[i]:
                continue
            engine = self.engines[i]
            mover_attacker = bool(self.attacker_to_move[i])
            sr, t = action_to_move(int(actions[i]))
            # reject anything the mask would not have offered: a padding index
            # decodes to (-1, -1), which move_is_legal would index as board[-1]
            if sr < 0 or t < 0 or not rules.v5.move_is_legal(
                    engine, mover_attacker, (sr, t)):
                raise ValueError(
                    'illegal action %d for env %d: %r is not a legal %s move'
                    % (actions[i], i, (sr, t),
                       'attacker' if mover_attacker else 'defender'))

            a0, d0 = engine.a_count, engine.d_count
            k0 = engine.king_sq
            engine.make((sr, t))
            if self.use_hot_planes:
                self.contexts[i].update(mover_attacker, sr, t, engine.undo[-1][3])
            caps = (a0 - engine.a_count) + (d0 - engine.d_count)
            trace = self.move_trace[i]
            # (mover_is_attacker, from, to, a_delta, d_delta, king_from, king_to)
            trace.append((mover_attacker, sr, t,
                          a0 - engine.a_count, d0 - engine.d_count, k0, engine.king_sq))
            if len(trace) > 32:
                del trace[0]

            self.ply[i] += 1
            self.attacker_to_move[i] = not mover_attacker

            res = engine.quick_result()
            reason = None
            if res == rules.WIN_ATTACKER:
                reason = 'king_captured'
            elif res == rules.WIN_DEFENDER:
                reason = 'king_escaped' if rules.EDGE[engine.king_sq] else 'too_few_attackers'
            elif not engine.has_any_move(self.attacker_to_move[i]):
                res, reason = rules.DRAW, 'no-move'
            if res is None:
                key = engine.key(bool(self.attacker_to_move[i]))
                if key in self.hist_set[i]:
                    res, reason = rules.DRAW, 'repetition'
                else:
                    self.hist_set[i].add(key)
                    self.hist_list[i].append(key)

            if res is None and self.ply[i] >= self.max_plies:
                self.done[i] = True
                self.truncated[i] = True
                self.result[i] = rules.DRAW
                self.end_reason[i] = 'max-plies'
                continue

            if self.shaping and caps:
                # Bounded material shaping, always positive for the capturer:
                # an attacker move can only remove D/K and a defender move can
                # only remove A, so ``caps`` is already the mover's gain.
                reward[i] += self.shaping * 0.02 * min(caps, 2)

            if res is not None:
                self.done[i] = True
                self.result[i] = res
                self.end_reason[i] = reason
                # Wins and losses are the usual +-1.  A draw pays exactly 0:
                # the value head is negamax-style (one head, negated for the
                # other side), so a non-zero draw payoff cannot be symmetric --
                # it would be -x for whoever moved last and +x for the other,
                # with the roles set only by move parity.
                if res == rules.WIN_ATTACKER:
                    reward[i] += 1.0 if mover_attacker else -1.0
                elif res == rules.WIN_DEFENDER:
                    reward[i] += -1.0 if mover_attacker else 1.0
            self._last_caps[i] = caps

        return reward, self.done.copy()

    # -- convenience --------------------------------------------------
    def features(self):
        """``[n, 4]`` float32: king edge distance, attackers around the king,
        attacker count, defender count.

        Used by the stage-2 reward shaping; every column is a cheap O(4) read
        off the engine's incremental state.
        """
        n = self.n_envs
        out = np.zeros((n, 4), dtype=np.float32)
        for i in range(n):
            engine = self.engines[i]
            ks = engine.king_sq
            if ks < 0:
                out[i, 0] = 0.0
                out[i, 1] = 0.0
            else:
                out[i, 0] = rules.EDGE_DIST[ks]
                board = engine.board
                adj = 0
                for nb in rules.NEIGH[ks]:
                    if nb >= 0 and board[nb] == rules.ATTACKER:
                        adj += 1
                out[i, 1] = adj
            out[i, 2] = engine.a_count
            out[i, 3] = engine.d_count
        return out

    def set_shaping(self, value):
        self.shaping = float(value)

    def boards(self):
        """Human-readable board rows per env (list of 9 strings)."""
        return [rules.encode_board(e.board) for e in self.engines]


if __name__ == '__main__':
    env = BatchEnv(4)
    obs = env.observe()
    print('obs', obs.shape, obs.dtype, 'legal', env.legal_mask().sum(1))
    mask = env.legal_mask()
    rng = np.random.default_rng(0)
    for step in range(200):
        mask = env.legal_mask()
        actions = np.array([rng.choice(np.flatnonzero(mask[i])) for i in range(env.n_envs)])
        reward, done = env.step(actions)
        if done.all():
            break
    print('plies', env.ply.tolist())
    print('results', env.result.tolist())
