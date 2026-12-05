# ================================================================
# JC4004 Tablut bot - TeamXX
#
# Candidate version id: zdh-v4-search  (VERSION_ID below).
# Single file, standard library only, no service or data-file dependency.
#
# Stage 0 (frozen as v2-p0-budget) provides:
#   * a rule-faithful, compact engine (make/unmake, incremental piece
#     counts / king square / two-sided Zobrist, pre-computed rays),
#   * whole-game dynamic time control on perf_counter with a hard
#     safety margin below the course 60 s budget,
#   * one unified iterative-deepening alpha-beta used by BOTH sides.
#
# The rules below are a port of the course referee
# (required_files/Tablut.py).  Where the referee behaves unusually the
# port keeps the referee behaviour rather than "standard" Tablut:
#
#   1. the vacated castle marker 'X' can be slid over but never landed
#      on (make_move: intermediate squares may be '.', 'X'; the target
#      must be '.');
#   2. 'X' supports a defender-side sandwich capture and counts as a
#      blocker of the king (test_captures);
#   3. an attacker sandwiching a defender against the king while the
#      king stands on the castle captures that defender once three
#      attackers touch the castle;
#   4. a king captured while standing on the castle leaves '.' behind
#      (test_captures writes '.', not 'X');
#   5. a king on ANY edge square is already a defender win; win
#      conditions are decided before the no-move and repetition draws.
#
# Repetition model: the referee appends every position it has checked,
# including the side to move, and ends the game on the first repeat.  The
# player therefore records, for its own side, both the board it receives
# (its turn) and the board its move produces (opponent's turn), so the
# search can score a return to any real game position as a draw.
#
#   Because that draw depends on the game and on the search path, a value is a
#   function of the position *and* of the set of positions visited above it.
#   Transposition keys therefore mix the position key with a 64-bit digest of
#   that set (XOR, so set semantics and incremental enter/leave), entries are
#   only read back under the same context, and the table is additionally opened
#   once per move so no entry can outlive the history that produced it.
#
# Stage 1 adds a classical search baseline on top of that engine:
# a capacity-bounded, key-verified Zobrist transposition table, killer and
# history ordering, and a single asymmetric-positional but
# attacker-normalised evaluation.  Structures borrowed from the public
# Kyndill / Gionnino 9000 write-ups were re-derived for THIS rule set and
# what could not be transferred is listed here on purpose:
#   * no corner-rush or corner-only escape play (any edge square wins here);
#   * no "pin the piece against the rim" capture patterns: our referee
#     needs an in-bounds supporting piece (D/K/X), the rim itself never
#     supports a capture;
#   * no "occupy the throne to block lines" tricks: the vacated castle is
#     passable for every mover and only blocks landing;
#   * no sacrifice-for-position plans that ignore the attacker count:
#     fewer than two attackers is an immediate defender win here;
#   * no stalemate/immobilise-the-defender plans: a side without a legal
#     move is a DRAW in this referee, and a single repetition is a draw, so
#     "safe repetition" endgame technique is not available either.
#
# The search itself stays deterministic on purpose, so that game records are
# reproducible.  The Zobrist table is built from a private xorshift stream, so
# nothing the match runner does to a module level ``random`` can perturb it.
#
# Stage 1 of the V4 plan (docs/zdh-v4-plan.md §3.2, §7) adds *telemetry and
# integration only*; the chosen move must stay identical to
# zdh-v3-context-search on the same position, depth and budget:
#
#   1. every root candidate now carries ``bound`` = EXACT / UPPER / LOWER from
#      the actual alpha-beta window it was searched with.  A candidate that
#      failed low (value <= alpha) is an UPPER bound, never an EXACT score, so
#      "three candidates tie at +68" can no longer be an artifact of pruning;
#   2. each candidate also records the ``depth`` that produced it, and the
#      candidate list is only ever taken from the last *completed* iteration, so
#      telemetry and ``completed_depth`` describe the same search;
#   3. optional ``set_seed`` / ``load_opening_history`` hooks let the arena give
#      this bot its own seed stream and the real pre-game history.  Neither hook
#      changes move selection in Stage 1: ``set_seed`` only installs the private
#      RNG that later stages will sample from, and the opening history only
#      completes the repetition set.
#
# Stage 2 (this file, zdh-v4-order-time) changes *how* the same tree is searched
# and how long it is searched - not what is evaluated and not how the move is
# chosen among equal scores:
#
#   1. ``MovePicker`` is a lazy, staged generator: TT move, then a move that
#      decides the game now, then captures (largest gain first), then killers,
#      and only then the sorted quiet moves.  A beta cutoff in an early stage
#      means the later stages are never built, so the quiet list is often never
#      sorted at all.  Every legal move is produced exactly once, and the move
#      list is generated exactly once per node.
#   2. The capture model behind the ordering is cached per *target square*.
#      Contributions are computed against the pre-move board, and one correction
#      is applied per move: if the origin square was the support square of a
#      capture, that capture no longer exists afterwards (a vacated castle
#      becomes 'X' and keeps supporting).  This keeps the ordering exact
#      without recomputing the whole neighbourhood for every move.
#   3. Time control is dynamic: after each completed depth the next depth is
#      predicted from the last depth's time, the node growth and whether the
#      best move just changed.  All comparisons use absolute deadlines computed
#      once from the move's start; the hard deadline is capped by the remaining
#      whole-game pool, and a timeout keeps the last completed depth.
#      ``depth_stats``/``stop_reason`` report what happened without reading the
#      clock per leaf.
#   4. PVS is an independent, default-off switch: later moves are proved with a
#      zero window and only a fail-high pays for the real window (root included).
#      A root candidate is only labelled EXACT when the *wide* window was
#      searched, never from the narrow probe.
#   5. The transposition table now keys entries by the pair (position key,
#      context digest) instead of their XOR.  The XOR is not injective: two nodes
#      that visited the same *set* of positions but sit at different members of
#      it (the two orders of one pair of moves) hash to the same value, so a
#      stored score and move could be reused at a different position.  The mixed
#      low bits stay the slot index; both full-width values are verified, and a
#      hit whose move is not legal on the current board is dropped entirely
#      (score and move) before anything is made.
#
# Stage 3 (this file, zdh-v4-phase) adds two *independently switchable* pieces on
# top of that search; with all three switches off the play is Stage 2's:
#
#   1. Root sampling (plan §3.2).  Only in the opening / early middlegame, only
#      with enough pool left, only at depth >= 3, only when the position is not
#      decided and is level *after normalising the material base away*.  At most
#      three root candidates that were labelled UPPER at the boundary are
#      re-searched with the window (best - delta - 1, best + 1) - that window is
#      what turns a true tie (value == best, previously UPPER) back into EXACT,
#      because alpha now sits below the band.  Candidates that are truly EXACT,
#      within delta of the best, tactically safe (1-ply exact, 2-ply bounded) and
#      not an immediate repetition while leading go into a temperature softmax.
#      A check that runs out of time keeps the reliable search move.
#   2. Phase evaluation (plan §3.3.1), one attacker-perspective score with a
#      continuous phase ratio.  Attacker terms fade from ring deployment to tight
#      closing as the king gets constrained; defender terms add the double escape
#      lane and the escorted / castle-shielded king.  Every new term is bounded
#      work per evaluation (four lanes, four neighbours), and the old terms are
#      computed unchanged when the switches are off.
#   3. The balance / lead gates are expressed relative to the *material* part of
#      this evaluation (PA_WEIGHT per attacker), because the raw score starts at
#      ~+840 for the attacker: an absolute threshold would call every opening
#      position "leading" or "unbalanced".
#
# Stage 4A (this file, zdh-v4-ml) adds a *supervised root ordering* that is
# deliberately small and optional:
#
#   1. A linear scorer over 14 hand features, exported by
#      ``tools/ml/train_ordering.py`` as plain JSON (no pickle, no torch).  This
#      file has no torch and no numpy: it reads the JSON with the standard
#      library, validates the feature contract, and falls back to pure search
#      ordering when the file is missing, unreadable, foreign or non-finite.
#   2. The model may only *re-order the root move list* (a pure permutation, so
#      the legal set, the scores, the tactics and the time budget are untouched)
#      and, when root sampling did not fire, break a tie between candidates whose
#      completed-depth score is exactly equal.
#   3. Every decision records whether the model was active, why not, how long the
#      ordering took and whether it broke a tie.
#
# The opponent-profile experiment lives in zdh-v4-profile and is not mixed in here.
#
# ``random`` is imported under a private name on purpose: the legacy match
# runner seeds bots by replacing a module attribute called ``random``, and that
# injection must not reseed the stream this bot now owns.
# ================================================================

import json
import math
import os
import random as _random
import time

perf_counter = time.perf_counter

# Version tag only (no attribution inside the file); the observer manifest
# carries the maintainer/provenance metadata for this candidate.
VERSION_ID = 'zdh-v4-ml'

# ---------------------------------------------------------------
# Board constants
# ---------------------------------------------------------------

BOARD_SIZE = 9
N_SQUARES = 81
CENTER = 40                       # (4, 4)

EMPTY = 0
CASTLE = 1                        # the vacated-castle marker 'X'
ATTACKER = 2
DEFENDER = 3
KING = 4

CHAR_TO_CODE = {'.': EMPTY, 'X': CASTLE, 'A': ATTACKER, 'D': DEFENDER, 'K': KING}
CODE_TO_CHAR = ('.', 'X', 'A', 'D', 'K')

DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))

ROWS = tuple(i // BOARD_SIZE for i in range(N_SQUARES))
COLS = tuple(i % BOARD_SIZE for i in range(N_SQUARES))
EDGE = tuple(
    ROWS[i] == 0 or ROWS[i] == BOARD_SIZE - 1 or COLS[i] == 0 or COLS[i] == BOARD_SIZE - 1
    for i in range(N_SQUARES)
)
EDGE_DIST = tuple(min(ROWS[i], COLS[i], BOARD_SIZE - 1 - ROWS[i], BOARD_SIZE - 1 - COLS[i])
                  for i in range(N_SQUARES))
# Referee: "king is in the castle or besides it" -> row 4 with 2 < col < 6, or
# col 4 with 2 < row < 6.  (The castle itself qualifies as well.)
NEAR_CASTLE = tuple(
    (ROWS[i] == 4 and 2 < COLS[i] < 6) or (COLS[i] == 4 and 2 < ROWS[i] < 6)
    for i in range(N_SQUARES)
)

# Pre-computed rays: RAYS[sq][dir] is the tuple of squares along that
# direction in walking order, stopping at the board edge.
NEIGH = []
NEIGH2 = []
RAYS = []
for _sq in range(N_SQUARES):
    _r = _sq // BOARD_SIZE
    _c = _sq % BOARD_SIZE
    _n = []
    _n2 = []
    _rays = []
    for _dr, _dc in DIRS:
        _r1, _c1 = _r + _dr, _c + _dc
        _n.append(_r1 * BOARD_SIZE + _c1 if 0 <= _r1 < BOARD_SIZE and 0 <= _c1 < BOARD_SIZE else -1)
        _r2, _c2 = _r + 2 * _dr, _c + 2 * _dc
        _n2.append(_r2 * BOARD_SIZE + _c2 if 0 <= _r2 < BOARD_SIZE and 0 <= _c2 < BOARD_SIZE else -1)
        _ray = []
        _rr, _cc = _r + _dr, _c + _dc
        while 0 <= _rr < BOARD_SIZE and 0 <= _cc < BOARD_SIZE:
            _ray.append(_rr * BOARD_SIZE + _cc)
            _rr += _dr
            _cc += _dc
        _rays.append(tuple(_ray))
    NEIGH.append(tuple(_n))
    NEIGH2.append(tuple(_n2))
    RAYS.append(tuple(_rays))
NEIGH = tuple(NEIGH)
NEIGH2 = tuple(NEIGH2)
RAYS = tuple(RAYS)

# RING2[sq]: the squares at Chebyshev distance exactly 2 from ``sq``.
_RING2 = []
for _sq in range(N_SQUARES):
    _r = _sq // BOARD_SIZE
    _c = _sq % BOARD_SIZE
    _ring = []
    for _dr in range(-2, 3):
        for _dc in range(-2, 3):
            if max(abs(_dr), abs(_dc)) != 2:
                continue
            _rr = _r + _dr
            _cc = _c + _dc
            if 0 <= _rr < BOARD_SIZE and 0 <= _cc < BOARD_SIZE:
                _ring.append(_rr * BOARD_SIZE + _cc)
    _RING2.append(tuple(_ring))
RING2 = tuple(_RING2)

# Standard course starting position (identical to Tablut.Tablut.__init__).
START_ROWS = (
    '...AAA...',
    '....A....',
    '....D....',
    'A...D...A',
    'AADDKDDAA',
    'A...D...A',
    '....D....',
    '....A....',
    '...AAA...',
)

# ---------------------------------------------------------------
# Zobrist keys (deterministic xorshift64; no dependency on `random`)
# ---------------------------------------------------------------

_MASK64 = (1 << 64) - 1


def _build_zobrist(seed=0x5EED1A11C0FFEE):
    state = seed & _MASK64
    if state == 0:
        state = 0x9E3779B97F4A7C15

    def nxt():
        nonlocal state
        x = state
        x ^= (x << 13) & _MASK64
        x ^= x >> 7
        x ^= (x << 17) & _MASK64
        state = x & _MASK64
        return state

    table = [[0] * 5 for _ in range(N_SQUARES)]
    for sq in range(N_SQUARES):
        for code in range(1, 5):
            value = nxt()
            table[sq][code] = value if value else (0x9E3779B97F4A7C15 + sq * 5 + code)
    side_keys = (nxt(), nxt())
    if not side_keys[0]:
        side_keys = (1, side_keys[1])
    if not side_keys[1] or side_keys[1] == side_keys[0]:
        side_keys = (side_keys[0], side_keys[0] ^ 0x9E3779B97F4A7C15)
    return table, side_keys


ZOBRIST, SIDE_KEYS = _build_zobrist()
ZOBRIST = tuple(tuple(row) for row in ZOBRIST)
SIDE_KEY_ATTACKER, SIDE_KEY_DEFENDER = SIDE_KEYS

# ---------------------------------------------------------------
# Search constants
# ---------------------------------------------------------------

INF = 10 ** 9
MATE = 10 ** 6
MATE_BOUND = MATE - 200          # |score| above this means "mate proven"
TIME_CHECK_MASK = 63             # deadline test every 64 nodes

# Transposition table: fixed size, key verified, strict worst-case memory.
TT_BITS = 15                     # 32768 slots (~6 MiB worst case)
TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2

MAX_PLY = 64
HISTORY_KEYS = N_SQUARES * N_SQUARES
HISTORY_CAP = 1 << 20

# Ordering bonuses (strict priority: TT move > win now > captures > killer > history)
TT_MOVE_BONUS = 1 << 40
WIN_NOW_BONUS = 1 << 36
CAPTURE_BONUS = 1 << 28
KILLER_BONUS = 1 << 24

# Stage 2: dynamic time control and PVS (plan §3.3.3).
SOFT_DEADLINE_SHARE = 0.85       # soft stop: do not start a depth the clock cannot finish
HARD_DEADLINE_SHARE = 1.35       # borrowed only when the best move just changed / score dropped
BORROW_SCORE_DROP = 40           # "score dropped a lot", side-to-move units
PVS_MIN_DEPTH = 2                # a zero-window re-search is pointless at depth 1

# Stage 3: bounded root sampling (plan §3.2).  All values are in evaluation
# points; one attacker is PA_WEIGHT = 100, so delta 12 is ~0.12 of a piece.
SAMPLE_DELTA = 12                # only candidates within this band may be sampled
SAMPLE_RESEARCH = 3              # K: at most this many UPPER candidates are re-searched
SAMPLE_TEMPERATURE = 6.0         # softmax temperature over (score - best)
SAMPLE_POOL_MAX = 4              # hard cap on the sampled pool
SAMPLE_MIN_DEPTH = 3             # no sampling below a completed depth of 3
SAMPLE_MAX_PLY = 12              # opening / early middlegame only (real ply)
SAMPLE_MIN_POOL_SECONDS = 15.0   # gate on the whole-game remaining pool
SAMPLE_TWO_PLY_WIDTH = 4         # opponent replies inspected by the 2-ply check
SAMPLE_TWO_PLY_DROP = 250        # 2-ply "no disaster" allowance, evaluation points
# Balance gates, normalised against the material part of this evaluation: the
# raw score starts at PA_WEIGHT*16 - PD_WEIGHT*8 = 1040 for the attacker.
BALANCE_POSITIONAL_LIMIT = 600   # |score - material| beyond this is "unbalanced"
LEAD_POSITIONAL_LIMIT = 200      # |positional| beyond this counts as "leading"

# ---------------------------------------------------------------
# Evaluation weights - attacker perspective, tunable, not claimed verified.
# The two roles use separate weight groups but every value is reported in
# attacker units, so the search can negate it for the defender.
# ---------------------------------------------------------------
PA_WEIGHT = 100                  # per attacker
PD_WEIGHT = 70                   # per defender
ADJ_ATTACKER = 26                # attacker touching the king
ADJ_DEFENDER = 12                # defender shielding the king
OPPOSITE_PAIR = 90               # attackers on opposite sides: capture threat
LANE_OPEN = (0, 9000, 3000, 1300, 620, 330, 190, 110, 70)   # index = steps to the edge
LANE_DENY = 60                   # an attacker can step onto this lane's rim square
LANE_BLOCK_ATTACKER = 24         # attacker standing in a lane
LANE_BLOCK_DEFENDER = 8          # defender blocking its own escape
KING_MOBILITY = 34               # per legal king step
NET_DEPLOY = 14                  # attacker on the Chebyshev-2 ring around the king

# Stage 3 phase terms (only used when the corresponding evaluation switch is on).
NET_CLOSE = 34                   # per adjacent attacker once the king is boxed in
SUPPORTED_BLOCKER = 26           # lane blocker that a second attacker supports
DOUBLE_LANE = 70                 # every short escape lane beyond the first
KING_ESCORT = 18                 # defender next to the king and protected itself
CASTLE_SHELTER = 45              # near-castle king needs four attackers, not two
PHASE_PIECES_MAX = 22            # a_count + d_count at the standard start
PHASE_PIECES_MIN = 4             # fully collapsed endgame anchor


# ---------------------------------------------------------------
# Board encoding helpers
# ---------------------------------------------------------------

def decode_board(board):
    """``list[list[str]]`` or ``list[str]`` -> ``bytearray(81)`` piece codes."""
    if board is None or len(board) != BOARD_SIZE:
        raise ValueError('board must have %d rows' % BOARD_SIZE)
    codes = bytearray(N_SQUARES)
    for r in range(BOARD_SIZE):
        row = board[r]
        if len(row) != BOARD_SIZE:
            raise ValueError('row %d must have %d squares' % (r, BOARD_SIZE))
        base = r * BOARD_SIZE
        for c in range(BOARD_SIZE):
            codes[base + c] = CHAR_TO_CODE[row[c]]
    return codes


def encode_board(codes):
    """``bytearray(81)`` piece codes -> ``list[str]`` of nine 9-char rows."""
    return [''.join(CODE_TO_CHAR[codes[r * BOARD_SIZE + c]] for c in range(BOARD_SIZE))
            for r in range(BOARD_SIZE)]


def _flat_move(sr, t):
    return [sr // BOARD_SIZE, sr % BOARD_SIZE, t // BOARD_SIZE, t % BOARD_SIZE]


def _safe_rows(board):
    """Best-effort nine string rows for telemetry; ``[]`` if unreadable."""
    try:
        rows = [''.join(row) for row in board]
    except (TypeError, ValueError):
        return []
    return rows if len(rows) == BOARD_SIZE else []


def _placement_hash(codes):
    h = 0
    zob = ZOBRIST
    for sq in range(N_SQUARES):
        code = codes[sq]
        if code:
            h ^= zob[sq][code]
    return h


# ---------------------------------------------------------------
# Supervised root ordering (Stage 4A)
# ---------------------------------------------------------------
#
# The weights come from tools/ml/train_ordering.py: a linear scorer over the 14
# features below, exported as plain JSON.  The names and the formula are a
# contract - the trainer writes them, this file checks them - so a foreign or
# stale weight file can never silently re-order the root.

FEATURE_NAMES = (
    'cap', 'cap_king', 'from_edge', 'to_edge', 'edge_delta',
    'from_king', 'to_king', 'king_delta', 'support', 'enemy_adj',
    'rim', 'near_castle', 'is_king', 'is_defender',
)

MODEL_SCHEMA = 1
MODEL_ENV = 'TEAMXX_WEIGHTS'
MODEL_FILE = 'teamxx_weights.json'


def model_features(board, side, king_sq, move):
    """Feature vector for one (position, move).

    Must stay identical to ``features()`` in tools/ml/train_ordering.py: the
    capture term is the same ordering estimate the search uses, the distance
    terms are scaled by 8/16 so the exported weights have comparable size, and
    every value is bounded - the cost is a handful of neighbour lookups.
    """
    start, target = move
    code = board[start]
    cap = _capture_potential(board, target, code)
    if king_sq >= 0:
        king_row, king_col = ROWS[king_sq], COLS[king_sq]
        from_king = abs(ROWS[start] - king_row) + abs(COLS[start] - king_col)
        to_king = abs(ROWS[target] - king_row) + abs(COLS[target] - king_col)
    else:
        from_king = to_king = 0
    support = 0
    enemy = 0
    for nb in NEIGH[target]:
        if nb < 0:
            continue
        cell = board[nb]
        if cell == EMPTY or cell == CASTLE:
            continue
        if (cell == ATTACKER) == side:
            support += 1
        else:
            enemy += 1
    return (
        cap / 3.0,
        1.0 if cap >= 3 else 0.0,
        EDGE_DIST[start] / 8.0,
        EDGE_DIST[target] / 8.0,
        (EDGE_DIST[start] - EDGE_DIST[target]) / 8.0,
        from_king / 16.0,
        to_king / 16.0,
        (from_king - to_king) / 16.0,
        support / 4.0,
        enemy / 4.0,
        1.0 if EDGE[target] else 0.0,
        1.0 if NEAR_CASTLE[target] else 0.0,
        1.0 if code == KING else 0.0,
        1.0 if code == DEFENDER else 0.0,
    )


class MoveOrderModel:
    """Plain-JSON linear scorer; any defect disables it instead of raising."""

    def __init__(self, path):
        self.path = path
        self.weights = None
        self.bias = 0.0
        self.reason = None
        self.meta = {}

    def load(self):
        try:
            with open(self.path, 'r', encoding='utf-8') as stream:
                payload = json.load(stream)
        except FileNotFoundError:
            self.reason = 'missing'
            return self
        except (OSError, ValueError):
            self.reason = 'unreadable'
            return self
        if not isinstance(payload, dict) or payload.get('schema') != MODEL_SCHEMA:
            self.reason = 'bad_schema'
            return self
        if list(payload.get('feature_names') or ()) != list(FEATURE_NAMES):
            self.reason = 'feature_mismatch'
            return self
        weights = payload.get('weights')
        bias = payload.get('bias')
        if (not isinstance(weights, list) or len(weights) != len(FEATURE_NAMES)
                or isinstance(bias, bool) or not isinstance(bias, (int, float))):
            self.reason = 'bad_weights'
            return self
        try:
            clean = [float(value) for value in weights]
        except (TypeError, ValueError):
            self.reason = 'bad_weights'
            return self
        if any(not math.isfinite(value) for value in clean) or not math.isfinite(float(bias)):
            self.reason = 'non_finite'
            return self
        self.weights = clean
        self.bias = float(bias)
        self.meta = payload.get('meta') or {}
        self.reason = 'ok'
        return self

    @property
    def active(self):
        return self.weights is not None

    def score(self, board, side, king_sq, move):
        values = model_features(board, side, king_sq, move)
        total = self.bias
        for weight, value in zip(self.weights, values):
            total += weight * value
        return total

    def order(self, board, side, king_sq, moves):
        """Stable permutation of ``moves`` by descending model score.

        Only the order changes: the same moves come out, so legality, scores and
        the tactical filters downstream see exactly the same set.
        """
        if not self.active or len(moves) < 2:
            return moves
        scored = [(-self.score(board, side, king_sq, mv), index, mv)
                  for index, mv in enumerate(moves)]
        scored.sort()
        return [mv for _score, _index, mv in scored]


def position_key(codes, attacker_to_move):
    """Key of a position *including* the side to move (referee hashes turn too)."""
    return _placement_hash(codes) ^ (SIDE_KEY_ATTACKER if attacker_to_move else SIDE_KEY_DEFENDER)


START_CODES = bytes(decode_board(START_ROWS))
START_KEY_ATTACKER = position_key(START_CODES, True)


# ---------------------------------------------------------------
# Engine: compact board + make/unmake + incremental state
# ---------------------------------------------------------------

class Engine:
    """Mutable 9x9 Tablut position with make/unmake and incremental hash.

    ``board`` is a ``bytearray`` of 81 piece codes; ``hash`` is the
    Zobrist hash of the placement (castle marker included); the piece
    counts and the king square are maintained incrementally.
    """

    __slots__ = ('board', 'hash', 'a_count', 'd_count', 'k_count', 'king_sq',
                 'undo', 'eval_attacker', 'eval_defender')

    def __init__(self, codes=None, eval_attacker=True, eval_defender=True):
        self.board = bytearray(N_SQUARES)
        self.undo = []
        self.hash = 0
        self.a_count = 0
        self.d_count = 0
        self.k_count = 0
        self.king_sq = -1
        # Stage 3 evaluation switches; off means "Stage 2 score exactly".
        self.eval_attacker = bool(eval_attacker)
        self.eval_defender = bool(eval_defender)
        self._load(START_CODES if codes is None else codes)

    # -- construction -------------------------------------------------

    def _load(self, codes):
        board = self.board
        zob = ZOBRIST
        h = 0
        a = d = k = 0
        ks = -1
        for sq in range(N_SQUARES):
            code = codes[sq]
            board[sq] = code
            if code:
                h ^= zob[sq][code]
                if code == ATTACKER:
                    a += 1
                elif code == DEFENDER:
                    d += 1
                elif code == KING:
                    k += 1
                    ks = sq
        self.hash = h
        self.a_count = a
        self.d_count = d
        self.k_count = k
        self.king_sq = ks
        del self.undo[:]

    # -- hashing ------------------------------------------------------

    def key(self, attacker_to_move):
        return self.hash ^ (SIDE_KEY_ATTACKER if attacker_to_move else SIDE_KEY_DEFENDER)

    # -- move generation ----------------------------------------------

    def gen_moves(self, attacker):
        """Legal moves as ``(from_square, to_square)`` tuples.

        Mirrors the referee scan: a ray slides while the square is empty,
        slides *over* the castle marker 'X' without ever stopping on it,
        and stops at any piece.
        """
        board = self.board
        rays = RAYS
        moves = []
        append = moves.append
        if attacker:
            for sq in range(N_SQUARES):
                if board[sq] != ATTACKER:
                    continue
                for ray in rays[sq]:
                    for t in ray:
                        v = board[t]
                        if v == EMPTY:
                            append((sq, t))
                        elif v == CASTLE:
                            continue
                        else:
                            break
        else:
            for sq in range(N_SQUARES):
                code = board[sq]
                if code != DEFENDER and code != KING:
                    continue
                for ray in rays[sq]:
                    for t in ray:
                        v = board[t]
                        if v == EMPTY:
                            append((sq, t))
                        elif v == CASTLE:
                            continue
                        else:
                            break
        return moves

    def has_any_move(self, attacker):
        """Referee's "has at least one legal move" test (side to move)."""
        board = self.board
        for sq in range(N_SQUARES):
            code = board[sq]
            if attacker:
                if code != ATTACKER:
                    continue
            elif code != DEFENDER and code != KING:
                continue
            for d in range(4):
                n = NEIGH[sq][d]
                if n < 0:
                    continue
                v = board[n]
                if v == EMPTY:
                    return True
                if v == CASTLE:
                    n2 = NEIGH2[sq][d]
                    if n2 >= 0 and board[n2] == EMPTY:
                        return True
        return False

    # -- captures -----------------------------------------------------

    def _apply_captures(self, t, code, captured):
        """Remove pieces captured by the piece that just landed on ``t``."""
        board = self.board
        zob = ZOBRIST
        h = self.hash
        for d in range(4):
            n = NEIGH[t][d]
            if n < 0:
                continue
            n2 = NEIGH2[t][d]
            if n2 < 0:
                continue
            v = board[n]
            if code == ATTACKER:
                if v == DEFENDER:
                    v2 = board[n2]
                    if v2 == ATTACKER or v2 == CASTLE:
                        board[n] = EMPTY
                        h ^= zob[n][DEFENDER]
                        self.d_count -= 1
                        captured.append((n, DEFENDER))
                    elif v2 == KING and n2 == CENTER:
                        # Defender shielded by the king on the castle:
                        # captured once three attackers touch the castle.
                        count = 0
                        for nd in NEIGH[CENTER]:
                            if nd >= 0 and board[nd] == ATTACKER:
                                count += 1
                        if count >= 3:
                            board[n] = EMPTY
                            h ^= zob[n][DEFENDER]
                            self.d_count -= 1
                            captured.append((n, DEFENDER))
                elif v == KING:
                    if not NEAR_CASTLE[n]:
                        if board[n2] == ATTACKER:
                            board[n] = EMPTY
                            h ^= zob[n][KING]
                            self.k_count -= 1
                            self.king_sq = -1
                            captured.append((n, KING))
                    else:
                        count = 0
                        for nd in NEIGH[n]:
                            if nd >= 0 and board[nd] in (ATTACKER, CASTLE):
                                count += 1
                        if count >= 4:
                            board[n] = EMPTY
                            h ^= zob[n][KING]
                            self.k_count -= 1
                            self.king_sq = -1
                            captured.append((n, KING))
            else:                                  # DEFENDER or KING moved
                if v == ATTACKER:
                    v2 = board[n2]
                    if v2 == DEFENDER or v2 == KING or v2 == CASTLE:
                        board[n] = EMPTY
                        h ^= zob[n][ATTACKER]
                        self.a_count -= 1
                        captured.append((n, ATTACKER))
        self.hash = h

    # -- make / unmake ------------------------------------------------

    def make(self, mv):
        """Apply ``(from_square, to_square)``; returns True."""
        sr, t = mv
        board = self.board
        zob = ZOBRIST
        code = board[sr]
        previous = (self.hash, self.a_count, self.d_count, self.k_count, self.king_sq)
        h = self.hash

        # lift (the vacated castle becomes the 'X' marker)
        h ^= zob[sr][code]
        if sr == CENTER:
            board[sr] = CASTLE
            h ^= zob[CENTER][CASTLE]
        else:
            board[sr] = EMPTY

        # land
        board[t] = code
        h ^= zob[t][code]
        if code == KING:
            self.king_sq = t

        self.hash = h
        captured = []
        self._apply_captures(t, code, captured)
        self.undo.append((sr, t, code, captured, previous))
        return True

    def unmake(self):
        """Undo the most recent ``make`` exactly (board, hash, counts)."""
        sr, t, code, captured, previous = self.undo.pop()
        board = self.board
        for sq, cap_code in reversed(captured):
            board[sq] = cap_code
        board[t] = EMPTY
        board[sr] = code
        self.hash, self.a_count, self.d_count, self.k_count, self.king_sq = previous

    # -- terminal conditions ------------------------------------------

    def quick_result(self):
        """Piece/escape wins only (O(1)); the referee's first three tests."""
        if self.k_count == 0:
            return 'A'
        if EDGE[self.king_sq]:
            return 'D'
        if self.a_count < 2:
            return 'D'
        return None

    def game_result(self, attacker_to_move):
        """``'A'``/``'D'``/``'draw'``/``None`` with the referee's precedence."""
        result = self.quick_result()
        if result is not None:
            return result
        if not self.has_any_move(attacker_to_move):
            return 'draw'
        return None

    # -- evaluation ---------------------------------------------------

    def attacker_can_step(self, target):
        """True if some attacker can legally move onto ``target`` in one move."""
        board = self.board
        for ray in RAYS[target]:
            for sq in ray:
                code = board[sq]
                if code == EMPTY or code == CASTLE:
                    continue
                if code == ATTACKER:
                    return True
                break
        return False

    def evaluate(self):
        """Static score, attacker perspective (positive = good for the attackers).

        One value per position, so the search can negate it for the defender.
        Attacker and defender terms keep separate weight groups but the result
        is always expressed in attacker units.  Every lane term is measured
        against *any* edge square, which is this referee's escape rule: a king
        standing on any edge already won, so a lane of length 1 is almost a
        lost position and the penalty rises steeply with shorter lanes.

        Stage 3 adds a continuous phase ratio and two optional term groups.  With
        both switches off every added statement is skipped and the value is
        exactly the Stage 2 score.  The added work stays bounded: the four king
        lanes are scanned once (as before) and only squares that already appeared
        in that scan are inspected again (at most four lane blockers and four
        king neighbours), so there is no second pass over the board.
        """
        board = self.board
        if self.k_count == 0:
            return MATE - 900
        ks = self.king_sq
        if EDGE[ks]:
            return -(MATE - 900)

        score = PA_WEIGHT * self.a_count - PD_WEIGHT * self.d_count

        # Continuous phase: 100 with all 22 pieces on the board, 0 in a bare
        # endgame.  Integer maths keeps the evaluation deterministic.
        if self.eval_attacker or self.eval_defender:
            pieces = self.a_count + self.d_count
            phase = ((pieces - PHASE_PIECES_MIN) * 100
                     // (PHASE_PIECES_MAX - PHASE_PIECES_MIN))
            if phase > 100:
                phase = 100
            elif phase < 0:
                phase = 0
        else:
            phase = 0

        king_moves = 0
        adjacent_attackers = 0
        adjacent_defenders = 0
        sides = [0, 0, 0, 0]
        open_lanes = 0
        open_steps = []
        for d in range(4):
            ray = RAYS[ks][d]
            if board[ray[0]] == EMPTY:
                king_moves += 1
            neighbour = NEIGH[ks][d]
            if neighbour >= 0:
                code = board[neighbour]
                if code == ATTACKER:
                    adjacent_attackers += 1
                    sides[d] = 1
                elif code == DEFENDER:
                    adjacent_defenders += 1
                    if self.eval_defender:
                        # 王护卫：贴王守方自身有友军保护，吃掉它要付更大代价
                        for nb in NEIGH[neighbour]:
                            if nb >= 0 and board[nb] in (DEFENDER, KING):
                                score -= KING_ESCORT
                                break
            steps = 0
            blocker = EMPTY
            blocker_sq = -1
            for sq in ray:
                code = board[sq]
                if code == EMPTY or code == CASTLE:
                    steps += 1
                else:
                    blocker = code
                    blocker_sq = sq
                    break
            if blocker:
                if blocker == ATTACKER:
                    score += LANE_BLOCK_ATTACKER
                    if self.eval_attacker:
                        # 封路子支援：堵在射线上的攻方若有友军相邻，更难被赶走
                        for nb in NEIGH[blocker_sq]:
                            if nb >= 0 and board[nb] == ATTACKER:
                                score += SUPPORTED_BLOCKER
                                break
                else:
                    score += LANE_BLOCK_DEFENDER
            elif steps:
                open_lanes += 1
                score -= LANE_OPEN[steps if steps <= 8 else 8]
                if self.attacker_can_step(ray[-1]):
                    score += LANE_DENY
                if self.eval_defender:
                    open_steps.append(steps)

        score += ADJ_ATTACKER * adjacent_attackers
        score -= ADJ_DEFENDER * adjacent_defenders
        score += OPPOSITE_PAIR * ((sides[0] and sides[1]) + (sides[2] and sides[3]))
        score -= KING_MOBILITY * king_moves

        net = 0
        for sq in RING2[ks]:
            if board[sq] == ATTACKER:
                net += 1
        if self.eval_attacker:
            # 围网 -> 收网：开局按外围布阵计分，王被压住后过渡到贴身围杀
            score += NET_DEPLOY * net * phase // 100
            if open_lanes <= 2 or EDGE_DIST[ks] <= 2:
                score += NET_CLOSE * adjacent_attackers * (100 - phase) // 100
        else:
            score += NET_DEPLOY * net

        if self.eval_defender:
            # 双逃路：两条以上短逃路（<=3 步）时，单个攻方着法无法同时封堵
            # 两条不同方向的射线，守方可以强行从其中一条出去。
            short_lanes = 0
            for steps in open_steps:
                if steps <= 3:
                    short_lanes += 1
            if short_lanes >= 2:
                score -= DOUBLE_LANE * (short_lanes - 1)
            # 城堡庇护：贴城堡的王要四面围杀，不是两面（任意边线仍是逃路，
            # 这里只奖励"在城堡圈内"这一个规则事实）。
            if NEAR_CASTLE[ks]:
                score -= CASTLE_SHELTER
        return score


# ---------------------------------------------------------------
# Transposition table (fixed size, key verified, depth preferred)
# ---------------------------------------------------------------

def _tt_store_score(score, ply):
    """Mate distance is stored relative to the position, not to the root."""
    if score > MATE_BOUND:
        return score + ply
    if score < -MATE_BOUND:
        return score - ply
    return score


def _tt_probe_score(score, ply):
    """Inverse of ``_tt_store_score``: back to a root-relative mate distance."""
    if score > MATE_BOUND:
        return score - ply
    if score < -MATE_BOUND:
        return score + ply
    return score


def _context_digest(keys):
    """Stable 64-bit digest of a set of position keys (order independent).

    The single-repetition rule makes a node's value a function of the position
    *and* of the set of positions already visited above it, so the transposition
    key has to carry that set.  XOR is the right digest here: it is commutative
    (set semantics, no ordering), incremental (XOR a key in on enter, XOR it out
    on leave) and its own inverse.  It is exact for distinct members; a member
    appearing twice would cancel, which cannot happen because a position that
    repeats an already visited one returns before it can be pushed onto the
    path, so path members are pairwise distinct.  The residual error is the
    usual 64-bit hash collision, the same class of risk as Zobrist itself.

    The digest does not identify which member of the set is the current node, so
    it must never be folded into the stored key: the table keeps the position
    key and this digest side by side (see ``TranspositionTable``).
    """
    digest = 0
    for key in keys:
        digest ^= key
    return digest


class TranspositionTable:
    """Fixed-slot table keyed by the *pair* ``(position key, context digest)``.

    Slots never grow: the array is allocated once and reused, so the worst
    case is ``size`` entries no matter how long a game or a search runs.

    The slot index is the mixed low bits of ``key ^ context``, but the entry
    keeps both full-width integers and a probe requires both to match.  Storing
    only the mixed value would not be injective: the context is itself an XOR of
    position keys, so two nodes that visited the same *set* of positions but sit
    at different members of it - the two orders of the same pair of moves, for
    example - produce exactly the same ``key ^ context``.  That aliasing let a
    stored move and score be reused at a different position, which is exactly the
    illegal transposition move this stage hit.  Verifying both fields leaves only
    a 64-bit collision on both at once, the same risk class as Zobrist itself.

    Validity rules:

    * a probe only hits when the stored position key and context both match;
    * a probe only hits inside the generation it was written in.  The player
      calls ``new_search()`` once per move, because the single-repetition rule
      makes a score depend on the game history, and that history grows with
      every played move.  Entries from earlier moves simply become unreachable
      instead of being reused under a different history - the storage bound is
      unchanged.

    Replacement keeps the deeper entry when another position of the same
    generation wants the slot.
    """

    __slots__ = ('size', 'mask', 'slots', 'stores', 'probes', 'hits', 'generation')

    def __init__(self, bits=TT_BITS):
        bits = max(4, min(int(bits), 20))
        self.size = 1 << bits
        self.mask = self.size - 1
        self.slots = [None] * self.size
        self.stores = 0
        self.probes = 0
        self.hits = 0
        self.generation = 0

    def clear(self):
        self.slots = [None] * self.size
        self.stores = 0
        self.probes = 0
        self.hits = 0
        self.generation = 0

    def new_search(self):
        """Invalidate every entry; nothing older may survive a history change."""
        self.generation += 1
        if self.generation >= (1 << 62):
            self.clear()

    def probe(self, key, context):
        """``(depth, flag, score, move)`` for this position *and* context."""
        self.probes += 1
        entry = self.slots[(key ^ context) & self.mask]
        if (entry is None or entry[0] != key or entry[1] != context
                or entry[2] != self.generation):
            return None
        self.hits += 1
        move_code = entry[6]
        move = None if move_code < 0 else (move_code // N_SQUARES, move_code % N_SQUARES)
        return entry[3], entry[4], entry[5], move

    def store(self, key, context, depth, flag, score, move):
        slot = (key ^ context) & self.mask
        entry = self.slots[slot]
        if (entry is not None and (entry[0] != key or entry[1] != context)
                and entry[2] == self.generation and entry[3] > depth):
            return                              # keep the deeper entry of this search
        move_code = -1 if move is None else move[0] * N_SQUARES + move[1]
        self.slots[slot] = (key, context, self.generation, depth, flag, score, move_code)
        self.stores += 1


# ---------------------------------------------------------------
# Move ordering
# ---------------------------------------------------------------

def _capture_potential(board, t, code):
    count = 0
    for d in range(4):
        n = NEIGH[t][d]
        if n < 0:
            continue
        n2 = NEIGH2[t][d]
        if n2 < 0:
            continue
        v = board[n]
        if code == ATTACKER:
            if v == DEFENDER:
                v2 = board[n2]
                if v2 == ATTACKER or v2 == CASTLE or (v2 == KING and n2 == CENTER):
                    count += 1
            elif v == KING:
                count += 3
        elif v == ATTACKER:
            v2 = board[n2]
            if v2 == DEFENDER or v2 == KING or v2 == CASTLE:
                count += 1
    return count


def order_moves(engine, moves, side, ply=0, tt_move=None, killers=(), history=None):
    """Sort moves by the required priority chain.

    TT best move first, then a move that wins on the spot (the defender's king
    stepping onto an edge), then captures, then killers, then history, and
    finally the positional prior (approach the king / push it outward).
    Ordering only: legality always comes from ``Engine.gen_moves``.
    """
    board = engine.board
    ks = engine.king_sq
    krow = ROWS[ks] if ks >= 0 else -1
    kcol = COLS[ks] if ks >= 0 else -1
    scored = []
    for sr, t in moves:
        code = board[sr]
        pri = 0
        if tt_move is not None and (sr, t) == tt_move:
            pri += TT_MOVE_BONUS
        elif code == KING and EDGE[t]:
            pri += WIN_NOW_BONUS
        potential = _capture_potential(board, t, code)
        if potential:
            pri += CAPTURE_BONUS * potential
        if killers and (sr, t) in killers:
            pri += KILLER_BONUS
        if history is not None:
            pri += history[sr * N_SQUARES + t]
        if ks >= 0:
            if code == KING:
                pri += 25 * (EDGE_DIST[ks] - EDGE_DIST[t])
                if EDGE_DIST[t] == 1:
                    pri += 100
            else:
                before = abs(ROWS[sr] - krow) + abs(COLS[sr] - kcol)
                after = abs(ROWS[t] - krow) + abs(COLS[t] - kcol)
                pri += 5 * (before - after)
        scored.append((pri, sr, t))
    scored.sort(reverse=True)
    return [(sr, t) for _pri, sr, t in scored]


# ---------------------------------------------------------------
# Transposition-move sanity check
# ---------------------------------------------------------------

def move_is_legal(engine, side, mv):
    """O(ray length): is ``mv`` legal for ``side`` on ``engine``'s board?

    The only move that reaches ``make`` without coming from ``gen_moves`` is the
    one stored in the transposition table.  The table now keys entries by the
    (position, context) pair, so a hit should already prove the move belongs
    here; this check is the cheap tripwire for the residual digest-collision
    case, and an entry that fails it is dropped entirely (its score is not used
    either).  The rules are the referee's move rules, nothing else: own piece,
    empty target, clear ray, and the vacated castle is passable but not landable.
    """
    start, target = mv
    board = engine.board
    if start == target:
        return False
    piece = board[start]
    if piece == EMPTY or piece == CASTLE:
        return False
    if side:
        if piece != ATTACKER:
            return False
    elif piece != DEFENDER and piece != KING:
        return False
    if board[target] != EMPTY:
        return False
    start_row, start_col = ROWS[start], COLS[start]
    target_row, target_col = ROWS[target], COLS[target]
    if start_row == target_row:
        step = 1 if target_col > start_col else -1
        for column in range(start_col + step, target_col, step):
            cell = board[start_row * BOARD_SIZE + column]
            if cell != EMPTY and cell != CASTLE:
                return False
        return True
    if start_col == target_col:
        step = 1 if target_row > start_row else -1
        for row in range(start_row + step, target_row, step):
            cell = board[row * BOARD_SIZE + start_col]
            if cell != EMPTY and cell != CASTLE:
                return False
        return True
    return False


# ---------------------------------------------------------------
# Lazy, staged move picker (plan §3.3.2)
# ---------------------------------------------------------------
#
# Stages, cheapest first: TT move (O(1)), a move that decides the game now, the
# captures (largest gain first), the two killers, and finally the sorted quiet
# moves.  A beta cutoff in an early stage means the later stages are never
# built, so the quiet list is often never sorted at all.  Every legal move is
# produced exactly once and the move list is generated exactly once per node.


class MovePicker:
    """Yield legal moves in stages; every legal move is produced exactly once."""

    __slots__ = ('engine', 'side', 'tt_move', 'killers', 'history', 'stats',
                 '_seen', '_moves', '_legal', '_gains')

    def __init__(self, engine, side, tt_move, killers, history, stats):
        self.engine = engine
        self.side = side
        self.tt_move = tt_move
        self.killers = killers
        self.history = history
        self.stats = stats
        self._seen = bytearray(N_SQUARES * N_SQUARES)
        self._moves = None
        self._legal = None
        self._gains = {}

    # -- bookkeeping --------------------------------------------------

    def _take(self, mv):
        code = mv[0] * N_SQUARES + mv[1]
        if self._seen[code]:
            return False
        self._seen[code] = 1
        return True

    def _prepare(self):
        """Generate the legal move list exactly once per node."""
        if self._moves is None:
            self._moves = self.engine.gen_moves(self.side)
            self._legal = set(self._moves)
            self.stats['prepares'] += 1
        return self._moves

    # -- capture model (cached per target square) ----------------------
    #
    # A capture at target ``t`` is decided by the neighbour ``n = t + d`` and the
    # support behind it ``n2 = t + 2d``.  Because the mover is the same side for
    # every candidate in this node, the four per-direction contributions can be
    # cached by target and reused by every origin that can reach it.
    #
    # One correction is required per move: the mover vacates its origin, so a
    # contribution whose support square *is* that origin disappears; a vacated
    # castle becomes 'X', which supports both colours, so it is kept.

    def _contributions(self, target):
        cached = self._gains.get(target)
        if cached is not None:
            self.stats['gain_cache_hits'] += 1
            return cached
        board = self.engine.board
        attacker = self.side
        out = []
        for d in range(4):
            n = NEIGH[target][d]
            n2 = NEIGH2[target][d]
            count = 0
            if n >= 0 and n2 >= 0:
                victim = board[n]
                if attacker:
                    if victim == DEFENDER:
                        support = board[n2]
                        if (support == ATTACKER or support == CASTLE
                                or (support == KING and n2 == CENTER)):
                            count = 1
                    elif victim == KING:
                        count = 3
                elif victim == ATTACKER:
                    support = board[n2]
                    if support == DEFENDER or support == KING or support == CASTLE:
                        count = 1
            out.append(count)
        self.stats['gain_queries'] += 1
        result = tuple(out)
        self._gains[target] = result
        return result

    def capture_gain(self, mv):
        """Capture potential of this move (ordering only).

        Identical to the Stage 1 ``_capture_potential`` model, except that the
        target's contributions are cached and the vacated support square is
        discounted.  Like Stage 1 it is an *ordering* estimate: the referee's
        three-attacker castle rule is not re-checked, and capture legality is
        never derived from this number.
        """
        start, target = mv
        contributions = self._contributions(target)
        total = 0
        for d in range(4):
            count = contributions[d]
            if not count:
                continue
            if NEIGH2[target][d] == start and start != CENTER:
                continue                    # the origin was the support; now empty
            total += count
        return total

    # -- win test ------------------------------------------------------
    #
    # A move only wins now if it lands on one of the king's four neighbours
    # (attacker) or walks the king onto an edge / drops the last-but-one attacker
    # (defender).  Everything else is rejected with one comparison, so the win
    # stage stays cheaper than the capture stage it precedes.

    def _king_capture(self, mv):
        """Exact: does landing on ``mv[1]`` capture the king this move?"""
        start, target = mv
        engine = self.engine
        board = engine.board
        king_sq = engine.king_sq
        if king_sq < 0 or board[start] != ATTACKER:
            return False
        for d in range(4):
            if NEIGH[target][d] != king_sq:
                continue
            if NEAR_CASTLE[king_sq]:
                count = 0
                for nd in NEIGH[king_sq]:
                    if nd < 0:
                        continue
                    if nd == target:
                        count += 1                  # the mover lands here
                    elif nd == start:
                        if start == CENTER:         # vacated castle -> 'X'
                            count += 1
                    elif board[nd] == ATTACKER or board[nd] == CASTLE:
                        count += 1
                return count >= 4
            support = NEIGH2[target][d]
            if support < 0 or support == start:
                return False                        # support vacated by this move
            return board[support] == ATTACKER
        return False

    # -- staged generation ---------------------------------------------

    def __iter__(self):
        return self._generate()

    def _timed_sort(self, scored):
        started = perf_counter()
        scored.sort(key=lambda item: -item[0])
        self.stats['sorts'] += 1
        self.stats['sort_seconds'] += perf_counter() - started
        return scored

    def _generate(self):
        if self.tt_move is not None and self._take(self.tt_move):
            yield self.tt_move

        moves = self._prepare()
        if not moves:
            return

        board = self.engine.board
        engine = self.engine
        king_sq = engine.king_sq
        if self.side and king_sq >= 0:
            king_neighbours = frozenset(n for n in NEIGH[king_sq] if n >= 0)
        else:
            king_neighbours = frozenset()
        last_attacker = engine.a_count == 2

        for mv in moves:
            if self._seen[mv[0] * N_SQUARES + mv[1]]:
                continue
            if self.side:
                if mv[1] not in king_neighbours or not self._king_capture(mv):
                    continue
            else:
                piece = board[mv[0]]
                if piece == KING:
                    if not EDGE[mv[1]]:
                        continue
                elif piece == DEFENDER:
                    # dropping the attackers to one is a defender win
                    if not last_attacker or not self.capture_gain(mv):
                        continue
                else:
                    continue
            if self._take(mv):
                yield mv

        captures = []
        for mv in moves:
            if self._seen[mv[0] * N_SQUARES + mv[1]]:
                continue
            gain = self.capture_gain(mv)
            if gain:
                captures.append((gain, mv))
        if captures:
            self._timed_sort(captures)
        for _gain, mv in captures:
            if self._take(mv):
                yield mv

        for killer in self.killers:
            if killer is not None and killer in self._legal and self._take(killer):
                yield killer

        ks = engine.king_sq
        krow = ROWS[ks] if ks >= 0 else -1
        kcol = COLS[ks] if ks >= 0 else -1
        history = self.history
        quiet = []
        for mv in moves:
            if self._seen[mv[0] * N_SQUARES + mv[1]]:
                continue
            start, target = mv
            pri = 0
            if history is not None:
                pri += history[start * N_SQUARES + target]
            if ks >= 0:
                if board[start] == KING:
                    pri += 25 * (EDGE_DIST[ks] - EDGE_DIST[target])
                    if EDGE_DIST[target] == 1:
                        pri += 100
                else:
                    before = abs(ROWS[start] - krow) + abs(COLS[start] - kcol)
                    after = abs(ROWS[target] - krow) + abs(COLS[target] - kcol)
                    pri += 5 * (before - after)
            quiet.append((pri, mv))
        if quiet:
            self._timed_sort(quiet)
        for _pri, mv in quiet:
            if self._take(mv):
                yield mv


# ---------------------------------------------------------------
# Tactical helpers (used at every budget, including the floor)
# ---------------------------------------------------------------

TACTICAL_CHECK_EVERY = 16


def find_immediate_win(engine, side, moves, deadline=None):
    """``(move, nodes_scanned)`` for the first outright win, else ``(None, n)``.

    Bounded by ``deadline`` and by the supplied move list.  The win test is the
    referee's own result test, so it covers capturing the king, walking the
    king onto an edge and dropping the opponent below two attackers.
    """
    wanted = 'A' if side else 'D'
    make = engine.make
    unmake = engine.unmake
    quick = engine.quick_result
    scanned = 0
    for mv in moves:
        if deadline is not None and not (scanned & (TACTICAL_CHECK_EVERY - 1)):
            if perf_counter() >= deadline:
                return None, scanned
        make(mv)
        result = quick()
        unmake()
        scanned += 1
        if result == wanted:
            return mv, scanned
    return None, scanned


def is_instant_loss(engine, mv, side, deadline=None, history=None):
    """``True`` if ``mv`` loses at once, ``False`` if verifiably it does not, else ``None``.

    ``None`` means the clock ran out before every opponent reply was refuted:
    callers must never read that as "verified safe".  The order of the tests is
    the referee's: a decided result wins over the repetition draw, a move that
    the referee would already end as a draw (repetition against the real game
    history, or an opponent without a legal move) is not a loss and needs no
    reply simulation.
    """
    opponent = not side
    lost_to = 'A' if opponent else 'D'
    if deadline is not None and perf_counter() >= deadline:
        return None
    make = engine.make
    unmake = engine.unmake
    quick = engine.quick_result
    make(mv)
    try:
        # Referee order: decided results come before the draw rules, so a legal
        # repeat that is also an edge escape / a king capture / a dropped
        # attacker count must not be reported as a draw.
        result = quick()
        if result is not None:
            return result == lost_to            # decided by the referee
        if history is not None and engine.key(opponent) in history:
            return False                        # referee: repetition draw
        if not engine.has_any_move(opponent):
            return False                        # referee: no legal move -> draw
        seen = 0
        for reply in engine.gen_moves(opponent):
            make(reply)
            outcome = quick()
            unmake()
            seen += 1
            if outcome == lost_to:
                return True
            if deadline is not None and not (seen & (TACTICAL_CHECK_EVERY - 1)):
                if perf_counter() >= deadline:
                    return None
        return False
    finally:
        unmake()


def first_safe_move(engine, side, moves, deadline, history=None):
    """First move in order proven not to lose at once, else ``None``.

    ``None`` also covers "not proven": the clock ran out, or every candidate was
    refuted.  Callers keep their own choice in that case.
    """
    for mv in moves:
        if deadline is not None and perf_counter() >= deadline:
            return None
        verdict = is_instant_loss(engine, mv, side, deadline, history)
        if verdict is None:
            return None
        if verdict is False:
            return mv
    return None


# ---------------------------------------------------------------
# Repetition / history helpers
# ---------------------------------------------------------------

def _is_piece_of(code, attacker):
    if attacker:
        return code == ATTACKER
    return code == DEFENDER or code == KING


def _is_successor(prev, cur, attacker):
    """Exact test: is ``cur`` the position after one legal move by ``attacker``?

    Locates the single square the moving side left and the single square it
    newly occupies, then replays that move through the engine: it must be one
    of the generated legal moves and the resulting board must equal ``cur``
    exactly.  A position that merely *looks* like one move - for instance an
    unrelated piece vanishing at the same time - is therefore rejected.
    """
    src = -1
    dst = -1
    for i in range(N_SQUARES):
        before = prev[i]
        now = cur[i]
        if before == now:
            continue
        if before == EMPTY:
            if now == CASTLE or not _is_piece_of(now, attacker):
                return False
            if dst >= 0:
                return False
            dst = i
        elif _is_piece_of(before, attacker):
            if src >= 0:
                return False
            src = i
        # otherwise an opponent piece disappeared: legal only as a capture,
        # which the replay below verifies.
    if src < 0 or dst < 0:
        return False
    engine = Engine(prev)
    if (src, dst) not in set(engine.gen_moves(attacker)):
        return False
    engine.make((src, dst))
    return bytes(engine.board) == bytes(cur)


def _is_opening_reply(codes):
    """True if ``codes`` is the standard start after exactly one *legal* attacker move.

    This is the precise fingerprint of a defender's first call in a new game:
    only an attacker's opening move can produce it.  The move itself is
    verified (one attacker square emptied, one empty square filled, collinear
    with a clear path in the start position), so a merely similar long-game
    position cannot match.
    """
    src = -1
    dst = -1
    for i in range(N_SQUARES):
        before = START_CODES[i]
        now = codes[i]
        if before == now:
            continue
        if before == ATTACKER and now == EMPTY:
            if src >= 0:
                return False
            src = i
        elif before == EMPTY and now == ATTACKER:
            if dst >= 0:
                return False
            dst = i
        else:
            return False                    # any other change is not an opening move
    if src < 0 or dst < 0:
        return False
    if src == dst:
        return False
    same_row = ROWS[src] == ROWS[dst]
    same_col = COLS[src] == COLS[dst]
    if not same_row and not same_col:
        return False
    if same_row:
        low, high = (COLS[src], COLS[dst]) if COLS[src] < COLS[dst] else (COLS[dst], COLS[src])
        row = ROWS[src]
        path = [(row, c) for c in range(low + 1, high)]
    else:
        low, high = (ROWS[src], ROWS[dst]) if ROWS[src] < ROWS[dst] else (ROWS[dst], ROWS[src])
        col = COLS[src]
        path = [(r, col) for r in range(low + 1, high)]
    for r, c in path:
        if START_CODES[r * BOARD_SIZE + c] != EMPTY:
            return False
    return True


# ---------------------------------------------------------------
# Alpha-beta search
# ---------------------------------------------------------------

def _root_bound(value, alpha_before, beta):
    """Classify a root candidate by the window it was actually searched with.

    The root searches its first move with ``(-INF, INF)``.  Every later move is
    searched with ``(-INF, -alpha)`` - or, with PVS, first with a zero window and
    then with ``(-INF, -alpha)`` once the probe failed high, which is the child
    window ``(alpha_before, beta)``.  A value that fails low is only an upper
    bound on the true value: it must never be reported as an EXACT score, or
    pruning artifacts look like real ties.  With a full-width root beta a
    fail-high cannot occur, so ``LOWER`` is unreachable here, but it is still
    produced by the same three-way rule so the label is a property of the window
    rather than a special case.
    """
    if value <= alpha_before:
        return 'UPPER'
    if value >= beta:
        return 'LOWER'
    return 'EXACT'


class SearchTimeout(Exception):
    pass


class AlphaBetaSearch:
    """Iterative-deepening negamax with alpha-beta, TT, killers and history.

    One kernel for both roles.  Scores are from the side-to-move perspective;
    the static evaluation is attacker-normalised and negated here.  Decided wins
    are judged before the repetition draw, exactly as the referee does.

    The referee ends the game on the first repeated position, so a value depends
    on the position *and* on the set of positions already visited (game history
    plus the current path): any descendant may repeat one of them.  A table entry
    therefore carries the position key and the set digest as two separate
    full-width values and both must match on a probe; folding them into one XOR
    is not injective and would let a score or a move leak across contexts.
    """

    def __init__(self, engine, deadline, tt=None, use_picker=True, use_pvs=False,
                 use_tt=True):
        self.engine = engine
        self.deadline = deadline
        self.tt = tt if tt is not None else TranspositionTable()
        self.nodes = 0
        self.cutoffs = 0
        self.path = set()
        self.context = 0                # digest of self.path, kept incrementally
        self.aborted = False
        # Killers are per search (a ply index), history is per search and side.
        self.killers = [[None, None] for _ in range(MAX_PLY)]
        self.history = ([0] * HISTORY_KEYS, [0] * HISTORY_KEYS)
        # Stage 2 switches.  ``use_picker`` off restores the Stage 1 ordering so
        # the two code paths can be compared on the same position and depth;
        # ``use_tt`` off gives the fixed-depth oracle used by profile_v4.
        self.use_picker = bool(use_picker)
        self.use_pvs = bool(use_pvs)
        self.use_tt = bool(use_tt)
        # Stage 4A hook: a pure permutation of the root move list (model or any
        # other ordering prior).  It cannot add or drop moves.
        self.pre_order = None
        # Absolute time points, computed once from the move's start.
        self.soft_deadline = deadline
        self.hard_deadline = deadline
        self.root_side = None
        self.depth_stats = []
        self.stop_reason = 'max_depth'
        self.partial_depth_nodes = 0
        self.picker_stats = {
            'prepares': 0, 'sorts': 0, 'sort_seconds': 0.0,
            'gain_queries': 0, 'gain_cache_hits': 0, 'pick_nodes': 0,
        }

    def _remember_cutoff(self, mv, side, depth, ply):
        if ply < MAX_PLY:
            slot = self.killers[ply]
            if slot[0] != mv:
                slot[1] = slot[0]
                slot[0] = mv
        hist = self.history[0 if side else 1]
        index = mv[0] * N_SQUARES + mv[1]
        value = hist[index] + depth * depth
        hist[index] = HISTORY_CAP if value > HISTORY_CAP else value

    def _negamax(self, depth, alpha, beta, side, ply):
        """Negamax value, exact for this position *and* for its visited set.

        ``self.path`` holds the positions already visited (game history plus the
        current path) and answers the repetition question; ``self.context`` is
        the digest of the same set and enters the transposition key, so an entry
        written under one context can never be read under another.
        """
        engine = self.engine
        self.nodes += 1
        if not (self.nodes & TIME_CHECK_MASK):
            if perf_counter() >= self.deadline:
                raise SearchTimeout

        key = engine.key(side)

        # Referee precedence: decided wins first, then the repetition draw.
        result = engine.quick_result()
        if result is not None:
            if (result == 'A') == side:
                return MATE - ply
            return -(MATE - ply)

        if key in self.path:
            return 0                            # repetition: decided by the context

        if depth <= 0:
            # The referee also ends a game in a draw when the side to move has
            # no legal move, so a leaf must not fall back to the static score
            # for a stalemated position.
            if not engine.has_any_move(side):
                return 0
            value = engine.evaluate()
            return value if side else -value

        alpha_orig = alpha
        tt_move = None
        if self.use_tt:
            entry = self.tt.probe(key, self.context)
            if entry is not None and entry[3] is not None and not move_is_legal(
                    engine, side, entry[3]):
                # A digest collision slipped past the pair check: the entry does
                # not belong to this position, so neither its move nor its score
                # may be used.  This is the "validate the TT move before make"
                # point; nothing else in the search plays a non-generated move.
                entry = None
            if entry is not None:
                entry_depth, entry_flag, entry_score, entry_move = entry
                tt_move = entry_move
                if entry_depth >= depth:
                    score = _tt_probe_score(entry_score, ply)
                    if entry_flag == TT_EXACT:
                        return score
                    if entry_flag == TT_LOWER:
                        if score >= beta:
                            return score
                    elif score <= alpha:
                        return score

        hist = self.history[0 if side else 1]
        killers = self.killers[ply] if ply < MAX_PLY else (None, None)
        if self.use_picker:
            # The picker generates the move list itself (exactly once), so no
            # list is built here: a TT cutoff above never pays for generation.
            self.picker_stats['pick_nodes'] += 1
            moves_iter = MovePicker(engine, side, tt_move, killers, hist,
                                    self.picker_stats)
        else:
            moves = engine.gen_moves(side)
            if not moves:
                return 0                        # referee: no legal move -> draw
            moves_iter = order_moves(engine, moves, side, ply, tt_move, killers, hist)

        make = engine.make
        unmake = engine.unmake
        best = -INF
        best_move = None
        searched = 0
        pvs = self.use_pvs and depth >= PVS_MIN_DEPTH
        self.path.add(key)
        self.context ^= key                     # descendants see this position above
        try:
            first = True
            for mv in moves_iter:
                make(mv)
                captured = engine.undo[-1][3]       # exact, from the undo record
                try:
                    if first or not pvs:
                        value = -self._negamax(depth - 1, -beta, -alpha,
                                               not side, ply + 1)
                    else:
                        # PVS: the zero window only proves "not better than
                        # alpha"; a fail-high pays for the real window re-search.
                        value = -self._negamax(depth - 1, -alpha - 1, -alpha,
                                               not side, ply + 1)
                        if alpha < value < beta:
                            value = -self._negamax(depth - 1, -beta, -alpha,
                                                   not side, ply + 1)
                finally:
                    unmake()
                first = False
                searched += 1
                if value > best:
                    best = value
                    best_move = mv
                    if best > alpha:
                        alpha = best
                        if alpha >= beta:
                            self.cutoffs += 1
                            if not captured:
                                self._remember_cutoff(mv, side, depth, ply)
                            break
        finally:
            self.context ^= key
            self.path.discard(key)

        if not searched:
            return 0                            # referee: no legal move -> draw

        flag = TT_EXACT
        if best <= alpha_orig:
            flag = TT_UPPER
        elif best >= beta:
            flag = TT_LOWER
        if self.use_tt:
            self.tt.store(key, self.context, depth, flag,
                          _tt_store_score(best, ply), best_move)
        return best

    def _next_depth_deadline(self, now):
        """Predict the next depth; ``None`` means "do not start it".

        The prediction uses the last completed depth only: its wall time times
        the observed node growth (clamped to the textbook 1.8..4.5 band), measured
        against the soft deadline.  The hard deadline is borrowed only when the
        last iteration changed the best move or the score dropped a lot, so a
        shock (a lost piece, a forced mate) still gets searched.
        """
        if not self.depth_stats:
            return self.soft_deadline
        last = self.depth_stats[-1]
        previous = self.depth_stats[-2] if len(self.depth_stats) > 1 else None
        growth = 4.5
        if previous is not None and previous['nodes'] > 0:
            growth = last['nodes'] / float(previous['nodes'])
            if growth < 1.8:
                growth = 1.8
            elif growth > 4.5:
                growth = 4.5
        estimate = last['seconds'] * growth
        if now + estimate <= self.soft_deadline:
            return self.soft_deadline
        borrowed = bool(last['best_changed'])
        if (not borrowed and previous is not None
                and previous['score'] is not None and last['score'] is not None
                and last['score'] < previous['score'] - BORROW_SCORE_DROP):
            borrowed = True
        if borrowed and now + estimate <= self.hard_deadline:
            return self.hard_deadline
        return None

    def run(self, side, history_keys, max_depth, soft_deadline=None,
            hard_deadline=None):
        """Return ``(best_move, score, completed_depth, scored_root_moves)``.

        ``scored_root_moves`` holds ``(value, move, bound, depth)`` and is only
        ever replaced after an iteration completes, so the telemetry and
        ``completed_depth`` always describe the same search.  See
        ``_root_bound`` for the EXACT / UPPER / LOWER rule.

        ``soft_deadline`` / ``hard_deadline`` are absolute time points: the
        caller derives them once from the move's start.  A depth is only started
        when it is predicted to fit before the soft deadline; the hard deadline
        is borrowed only for an unstable best move, and a timeout keeps the last
        completed depth.
        """
        engine = self.engine
        history = set(history_keys)
        root_key = engine.key(side)
        root_beta = INF
        self.aborted = False
        self.stop_reason = 'max_depth'
        self.depth_stats = []
        self.partial_depth_nodes = 0
        if soft_deadline is None:
            soft_deadline = self.deadline
        if hard_deadline is None or hard_deadline < soft_deadline:
            hard_deadline = soft_deadline
        self.soft_deadline = soft_deadline
        self.hard_deadline = hard_deadline
        self.root_side = side

        # The root's own context is the real game history; the root position is
        # only added on top once its children are searched.
        self.context = _context_digest(history)
        root_move = None
        if self.use_tt:
            root_entry = self.tt.probe(root_key, self.context)   # ordering hint only
            root_move = root_entry[3] if root_entry is not None else None

        self.path = set(history)
        self.path.add(root_key)
        self.context ^= root_key

        hist = self.history[0 if side else 1]
        moves = order_moves(engine, engine.gen_moves(side), side, 0, root_move, (), hist)
        if self.pre_order is not None:
            moves = self.pre_order(moves)
        best_move = moves[0]
        best_score = None
        depth_done = 0
        best_scored = []
        previous_best = None
        make = engine.make
        unmake = engine.unmake
        root_pvs = self.use_pvs

        for depth in range(1, max_depth + 1):
            now = perf_counter()
            if depth == 1:
                # At least one layer is searched if any hard budget is left; the
                # node counter below still aborts it cleanly if the clock dies.
                if now >= hard_deadline:
                    self.aborted = True
                    self.stop_reason = 'hard_timeout'
                    break
                self.deadline = hard_deadline
            else:
                limit = self._next_depth_deadline(now)
                if limit is None:
                    self.stop_reason = 'soft_timeout'
                    break
                self.deadline = limit

            iteration_started = now
            iteration_nodes = self.nodes
            sorts_before = self.picker_stats['sorts']
            picker_seconds_before = self.picker_stats['sort_seconds']
            scored = []
            alpha = -INF
            local_best = None
            local_best_score = -INF
            try:
                index = 0
                for mv in moves:
                    alpha_before = alpha
                    make(mv)
                    try:
                        if root_pvs and index and depth >= PVS_MIN_DEPTH:
                            value = -self._negamax(depth - 1, -alpha - 1, -alpha,
                                                   not side, 1)
                            if alpha < value < root_beta:
                                # the narrow probe failed high: only this wider
                                # search may claim an EXACT root candidate
                                value = -self._negamax(depth - 1, -root_beta, -alpha,
                                                       not side, 1)
                        else:
                            value = -self._negamax(depth - 1, -root_beta, -alpha,
                                                   not side, 1)
                    finally:
                        unmake()
                    index += 1
                    scored.append((value, mv, _root_bound(value, alpha_before, root_beta), depth))
                    if value > local_best_score:
                        local_best_score = value
                        local_best = mv
                    if value > alpha:
                        alpha = value
            except SearchTimeout:
                self.aborted = True
                self.partial_depth_nodes = self.nodes - iteration_nodes
                self.stop_reason = ('hard_timeout' if self.deadline >= hard_deadline
                                    else 'soft_timeout')
                break
            best_score = local_best_score
            best_move = local_best
            depth_done = depth
            scored.sort(key=lambda item: -item[0])
            best_scored = scored
            moves = [mv for _value, mv, _bound, _depth in scored]
            self.depth_stats.append({
                'depth': depth,
                'seconds': perf_counter() - iteration_started,
                'nodes': self.nodes - iteration_nodes,
                'best_move': _flat_move(*local_best) if local_best is not None else None,
                'best_changed': local_best != previous_best,
                'score': local_best_score,
                'sorts': self.picker_stats['sorts'] - sorts_before,
                'picker_seconds': (self.picker_stats['sort_seconds']
                                   - picker_seconds_before),
            })
            previous_best = local_best
            if best_score >= MATE_BOUND or best_score <= -MATE_BOUND:
                self.stop_reason = 'mate_found'
                break
        return best_move, best_score, depth_done, best_scored


    def research_root_move(self, move, depth, alpha, beta, deadline):
        """One bounded re-search of a root move with an explicit window.

        ``bound`` is decided by the window actually used, exactly like a root
        candidate inside :meth:`run`.  A timeout propagates as ``SearchTimeout``:
        the engine is left untouched (the move is unmade in ``finally`` and
        ``_negamax`` restores its own path/context), and nothing is stored for a
        node that did not finish, so the caller can keep the completed layer.
        """
        engine = self.engine
        if self.root_side is None:
            raise RuntimeError('research_root_move() requires a completed run()')
        self.deadline = deadline
        engine.make(move)
        try:
            value = -self._negamax(depth - 1, -beta, -alpha, not self.root_side, 1)
        finally:
            engine.unmake()
        return value, _root_bound(value, alpha, beta)


# ---------------------------------------------------------------
# Player (public interface used by the course referee)
# ---------------------------------------------------------------

def _opening_move_list(opening):
    """Normalise an opening payload into ``[(from_square, to_square), ...]``.

    Accepts the arena's dict (``{"moves": ...}``) or a bare move list, and both
    the referee's ``[[r, c], [r, c]]`` form and a flat ``[sr, sc, er, ec]``.
    """
    if opening is None:
        return []
    if isinstance(opening, dict):
        raw = opening.get('moves')
        if raw is None:
            return []
    else:
        raw = opening
    return [_square_move(move) for move in raw]


def _square_move(move):
    """One move as ``(from_square, to_square)``; raises ``ValueError`` otherwise."""
    if not isinstance(move, (list, tuple)):
        raise ValueError('invalid move: %r' % (move,))
    if len(move) == 4 and all(type(value) is int for value in move):
        return (move[0] * BOARD_SIZE + move[1], move[2] * BOARD_SIZE + move[3])
    if len(move) == 2:
        start, end = move
        if len(start) != 2 or len(end) != 2:
            raise ValueError('invalid move: %r' % (move,))
        return (start[0] * BOARD_SIZE + start[1], end[0] * BOARD_SIZE + end[1])
    raise ValueError('invalid move: %r' % (move,))


class Player:
    """Tablut player for both roles.

    Time model: the referee gives 60 s per side per game.  This class keeps
    its own ``perf_counter`` accounting and never plans beyond
    ``total_budget - safety_margin`` seconds, so wall-clock overhead in the
    referee (board copies, telemetry) cannot push the game over the limit.
    """

    TOTAL_BUDGET = 60.0
    SAFETY_MARGIN = 6.0
    MAX_MOVE_BUDGET = 2.5
    MAX_DEPTH = 8
    EST_MOVES_PER_SIDE = 80.0       # planning horizon: supports 150+ ply games
    MAX_POOL_SHARE = 0.20           # never spend more than 20 % of what is left
    OPENING_MOVES = 6
    OPENING_CAP = 1.5
    MIN_SEARCH_BUDGET = 0.008
    SAFETY_EXTRA = 0.010         # slice reserved for the 1-ply safety filter
    TACTICAL_SLICE = 0.006       # bound for the immediate-win scan
    DEFAULT_SEED = 0x5EED2026    # deterministic private stream, never the global one
    USE_MOVE_PICKER = True       # Stage 2 staged ordering; off restores Stage 1
    USE_PVS = False              # plain alpha-beta by default; PVS is an A/B switch
    # Stage 3 switches.  All three off means the play is exactly Stage 2's.
    USE_ROOT_SAMPLING = True
    USE_ATTACKER_PHASE_EVAL = True
    USE_DEFENDER_PHASE_EVAL = True
    # Stage 4A: supervised root ordering from a plain-JSON weight file.
    USE_MODEL_ORDERING = True

    def __init__(self, total_budget=None, safety_margin=None, max_move_budget=None,
                 max_depth=None, use_picker=None, use_pvs=None,
                 use_root_sampling=None, use_attacker_eval=None,
                 use_defender_eval=None, use_model_ordering=None,
                 weights_path=None):
        self.total_budget = float(self.TOTAL_BUDGET if total_budget is None else total_budget)
        self.safety_margin = float(self.SAFETY_MARGIN if safety_margin is None else safety_margin)
        self.max_move_budget = float(self.MAX_MOVE_BUDGET if max_move_budget is None
                                     else max_move_budget)
        self.max_depth = int(self.MAX_DEPTH if max_depth is None else max_depth)
        self.use_picker = bool(self.USE_MOVE_PICKER if use_picker is None else use_picker)
        self.use_pvs = bool(self.USE_PVS if use_pvs is None else use_pvs)
        self.use_root_sampling = bool(
            self.USE_ROOT_SAMPLING if use_root_sampling is None else use_root_sampling)
        self.use_attacker_eval = bool(
            self.USE_ATTACKER_PHASE_EVAL if use_attacker_eval is None else use_attacker_eval)
        self.use_defender_eval = bool(
            self.USE_DEFENDER_PHASE_EVAL if use_defender_eval is None else use_defender_eval)
        self.use_model_ordering = bool(
            self.USE_MODEL_ORDERING if use_model_ordering is None else use_model_ordering)
        self._model = MoveOrderModel(weights_path or self._default_weights_path())
        if self.use_model_ordering:
            self._model.load()
        self.sample_delta = int(SAMPLE_DELTA)
        self.sample_research = int(SAMPLE_RESEARCH)
        self.sample_temperature = float(SAMPLE_TEMPERATURE)
        self.sample_pool_max = int(SAMPLE_POOL_MAX)
        self.sample_min_depth = int(SAMPLE_MIN_DEPTH)
        self.sample_max_ply = int(SAMPLE_MAX_PLY)
        self.sample_min_pool_seconds = float(SAMPLE_MIN_POOL_SECONDS)
        self.sample_two_ply_width = int(SAMPLE_TWO_PLY_WIDTH)
        self.sample_two_ply_drop = int(SAMPLE_TWO_PLY_DROP)
        self.balance_positional_limit = int(BALANCE_POSITIONAL_LIMIT)
        self.lead_positional_limit = int(LEAD_POSITIONAL_LIMIT)
        self.soft_deadline_share = float(SOFT_DEADLINE_SHARE)
        self.hard_deadline_share = float(HARD_DEADLINE_SHARE)
        self.est_moves_per_side = float(self.EST_MOVES_PER_SIDE)
        self.max_pool_share = float(self.MAX_POOL_SHARE)
        self.opening_moves = int(self.OPENING_MOVES)
        self.opening_cap = float(self.OPENING_CAP)
        self.min_search_budget = float(self.MIN_SEARCH_BUDGET)
        self.decisions = []
        self._history = {True: set(), False: set()}
        self._spent = {True: 0.0, False: 0.0}
        self._moves = {True: 0, False: 0}
        self._last_board = None
        self._tt = TranspositionTable()
        self._resets = 0
        self._opening_plies = 0
        self.seed = self.DEFAULT_SEED
        self._rng = _random.Random(self.seed)
        self._start_new_game()

    # -- bookkeeping --------------------------------------------------

    @property
    def usable_budget(self):
        margin = self.safety_margin
        if margin >= self.total_budget:
            margin = 0.0
        return self.total_budget - margin

    def _start_new_game(self):
        """Fresh clocks, fresh repetition history and a fresh cache."""
        self._spent = {True: 0.0, False: 0.0}
        self._moves = {True: 0, False: 0}
        self._last_board = None
        self._opening_plies = 0
        self._history = {True: {START_KEY_ATTACKER}, False: {START_KEY_ATTACKER}}
        self._tt.clear()
        self._resets += 1

    def _clear_history(self):
        start = START_KEY_ATTACKER
        self._history = {True: {start}, False: {start}}

    def _sync_game(self, codes, side):
        """Decide, from the position chain, whether a new game started here.

        Continuity wins: if the received board is exactly our last post-move
        board (one instance playing both sides) or a legal successor of it, the
        game simply continues and both the repetition history and the clock are
        kept.  Only a *discontinuous* board that also carries a strong opening
        fingerprint resets the clock; when the chain is broken but the shape is
        not conclusive, only stale history is dropped and the clock is kept,
        because a wrong clock reset can burn the referee's 60 s allowance.
        """
        last = self._last_board
        if last is not None and (codes == last or _is_successor(last, codes, not side)):
            return
        if (last is None and not self._moves[True] and not self._moves[False]
                and self._spent[True] == 0.0 and self._spent[False] == 0.0):
            return                              # already fresh, nothing to reset
        if codes == START_CODES or (not side and _is_opening_reply(codes)):
            self._start_new_game()
            return
        self._clear_history()

    def plan_budget(self, pool_remaining, moves_played):
        """Per-move thinking budget from the remaining pool (pure function)."""
        pool = pool_remaining
        if pool <= 0.0:
            return 0.0
        remaining_moves = self.est_moves_per_side - moves_played
        if remaining_moves < 4.0:
            remaining_moves = 4.0
        if remaining_moves > self.est_moves_per_side:
            remaining_moves = self.est_moves_per_side
        share = pool / remaining_moves
        cap = pool * self.max_pool_share
        if moves_played < self.opening_moves and cap > self.opening_cap:
            cap = self.opening_cap
        alloc = share if share < cap else cap
        if alloc > self.max_move_budget:
            alloc = self.max_move_budget
        if alloc < self.min_search_budget:
            alloc = self.min_search_budget if self.min_search_budget < pool else pool
        return alloc

    def _pool_remaining(self, side):
        spent = self._spent[side]
        pool = self.usable_budget - spent
        return pool if pool > 0.0 else 0.0

    # -- Stage 3: bounded root sampling --------------------------------

    def _game_ply(self, side):
        """1-based ply of the move being chosen; the opening prefix counts.

        The referee hands us only a board, so the ply is reconstructed: every
        accepted move advances it by one, and an opening replayed by the arena
        is added from ``load_opening_history``.  A self-play instance keeps one
        counter per role, which keeps this exact for alternating play.
        """
        return self._opening_plies + 2 * self._moves[side] + (1 if side else 2)

    def _repeats_now(self, engine, side, move):
        """True if this move lands on a position the referee has already seen."""
        engine.make(move)
        try:
            return engine.key(not side) in self._history[side]
        finally:
            engine.unmake()

    def _safe_candidate(self, engine, side, move, deadline):
        """1-ply exact + 2-ply bounded safety; ``None`` means "not finished"."""
        verdict = is_instant_loss(engine, move, side, deadline, self._history[side])
        if verdict is None:
            return None
        if verdict:
            return False
        return self._safe_two_ply(engine, side, move, deadline)

    def _safe_two_ply(self, engine, side, move, deadline):
        """Our move must not allow a reply that wins or swings the position.

        The 1-ply check already proves the opponent cannot win on their reply.
        This second ply inspects only the most forcing replies (bounded width):
        after such a reply the static value must not collapse by more than
        ``sample_two_ply_drop``.  It is a bounded "no disaster" filter, not a
        proof, and it never changes move legality - only eligibility to be
        sampled.
        """
        make = engine.make
        unmake = engine.unmake
        make(move)
        try:
            if engine.quick_result() is not None:
                return True
            board = engine.board
            before = engine.evaluate()
            if not side:
                before = -before
            replies = engine.gen_moves(not side)
            if len(replies) > self.sample_two_ply_width:
                replies.sort(key=lambda reply: -_capture_potential(
                    board, reply[1], board[reply[0]]))
                replies = replies[:self.sample_two_ply_width]
            for reply in replies:
                if perf_counter() >= deadline:
                    return None
                make(reply)
                try:
                    if engine.quick_result() is not None:
                        continue            # decided by the 1-ply check already
                    after = engine.evaluate()
                    if not side:
                        after = -after
                    if after < before - self.sample_two_ply_drop:
                        return False
                finally:
                    unmake()
            if perf_counter() >= deadline:
                return None
            return True
        finally:
            unmake()

    def _maybe_sample(self, engine, side, search, scored, depth_done, best_score,
                      best_move, sample_deadline):
        """Bounded root sampling; returns ``(move or None, telemetry)``.

        ``None`` means "keep the search's move".  Every gate is reported with a
        reason so the record shows why a position was or was not sampled.
        """
        info = {
            'enabled': bool(self.use_root_sampling),
            'applied': False, 'reason': None,
            'game_ply': self._game_ply(side),
            'depth': depth_done,
            'pool_seconds': round(self._pool_remaining(side), 3),
            'delta': self.sample_delta,
            'positional': None, 'leading': False,
            'researched': [], 'pool': [], 'checks_complete': False,
            'sample_pool': [], 'chosen': None,
        }
        if not self.use_root_sampling:
            info['reason'] = 'disabled'
            return None, info
        if depth_done < self.sample_min_depth:
            info['reason'] = 'shallow'
            return None, info
        if best_score is None or best_move is None:
            info['reason'] = 'no_score'
            return None, info
        if abs(best_score) >= MATE_BOUND:
            info['reason'] = 'mate'
            return None, info
        if info['game_ply'] > self.sample_max_ply:
            info['reason'] = 'late'
            return None, info
        if info['pool_seconds'] < self.sample_min_pool_seconds:
            info['reason'] = 'pool'
            return None, info
        if perf_counter() >= sample_deadline:
            info['reason'] = 'no_time'
            return None, info

        # Balance is judged on the *positional* part of the score: the raw score
        # carries the material base, so an absolute threshold
        # would call every opening position "leading" or "unbalanced".
        material = PA_WEIGHT * engine.a_count - PD_WEIGHT * engine.d_count
        positional = best_score - (material if side else -material)
        info['positional'] = int(positional)
        if abs(positional) > self.balance_positional_limit:
            info['reason'] = 'unbalanced'
            return None, info
        leading = positional > self.lead_positional_limit
        info['leading'] = bool(leading)

        delta = self.sample_delta
        best_value = scored[0][0]
        # Only the same completed layer counts, and only candidates whose reported
        # value is still inside the band (a UPPER report is an upper bound, so a
        # smaller report can only be further outside).
        band = []
        for value, move, bound, candidate_depth in scored:
            if candidate_depth != depth_done:
                continue
            if value < best_value - delta:
                break
            band.append((value, move, bound))

        exact = {best_move: best_value}
        researched = []
        budget = self.sample_research
        for value, move, bound in band:
            if move == best_move:
                continue
            if bound == 'EXACT':
                # Already an exact value at this depth (it raised alpha when it
                # was searched), so it needs no re-search - only the band filter.
                exact[move] = value
                continue
            if bound != 'UPPER':
                continue
            if budget <= 0 or perf_counter() >= sample_deadline:
                continue        # no re-search left; exact candidates above still count
            budget -= 1
            # A UPPER candidate was searched with alpha == the running best, so a
            # genuine tie is exactly the case that gets cut off.  This window puts
            # alpha one point below the band, which turns such a tie into EXACT,
            # and beta one point above the best, which keeps a fail-high visible.
            alpha = best_value - delta - 1
            beta = best_value + 1
            try:
                new_value, new_bound = search.research_root_move(
                    move, depth_done, alpha, beta, sample_deadline)
            except SearchTimeout:
                info['researched'] = researched
                info['reason'] = 'research_timeout'
                return None, info
            researched.append({'move': _flat_move(*move), 'window': [alpha, beta],
                               'value': int(new_value), 'bound': new_bound})
            if new_bound == 'EXACT' and best_value - new_value <= delta:
                exact[move] = new_value
            elif new_bound == 'LOWER':
                # Defensive: a completed layer cannot be beaten by a candidate it
                # already searched; do not sample and say so.
                info['researched'] = researched
                info['reason'] = 'research_raised_best'
                return None, info
        info['researched'] = researched

        pool = []
        checks_complete = True
        for move, value in exact.items():
            verdict = self._safe_candidate(engine, side, move, sample_deadline)
            if verdict is None:
                checks_complete = False
                break
            entry = {'move': _flat_move(*move), 'score': int(value),
                     'safe': bool(verdict)}
            if not verdict:
                info['pool'].append(entry)
                continue
            if leading and self._repeats_now(engine, side, move):
                entry['repeat'] = True
                info['pool'].append(entry)
                continue
            info['pool'].append(entry)
            pool.append((value, move))
        info['checks_complete'] = checks_complete
        if not checks_complete:
            info['reason'] = 'check_timeout'
            return None, info
        if not any(move == best_move for _value, move in pool):
            info['reason'] = 'best_unsafe'
            return None, info
        if len(pool) <= 1:
            info['reason'] = 'single_candidate'
            return None, info

        pool.sort(key=lambda item: -item[0])
        pool = pool[:self.sample_pool_max]
        weights = [math.exp((value - best_value) / self.sample_temperature)
                   for value, _move in pool]
        chosen = self._rng.choices([move for _value, move in pool],
                                   weights=weights, k=1)[0]
        info['sample_pool'] = [
            {'move': _flat_move(*move), 'score': int(value),
             'weight': round(weight, 6)}
            for (value, move), weight in zip(pool, weights)]
        info['chosen'] = _flat_move(*chosen)
        info['reason'] = 'sampled'
        return chosen, info

    # -- move selection -----------------------------------------------

    def _choose(self, engine, side, moves, legal, deadline, alloc, safety_deadline,
                start):
        """Pick a move; never raises for ordinary search problems."""
        spec = {
            'algorithm': 'Alpha-Beta',
            'completed_depth': 0,
            'nodes': 0,
            'score': None,
            'score_perspective': 'side_to_move',
            'candidates': [],
            'budget_seconds': alloc,
            'tactical': None,
            'time_control': {
                'pool_seconds': self._pool_remaining(side),
                'alloc_seconds': alloc,
                'moves_played': self._moves[side],
                'est_moves_left': max(4.0, self.est_moves_per_side - self._moves[side]),
                'usable_budget_seconds': self.usable_budget,
            },
            'fallback_used': False,
            'fallback_reason': None,
        }

        # 1. An immediate win is always played: attacker captures the king,
        #    defender walks the king onto an edge, either side drops the
        #    opponent below two attackers.  The scan is time bounded and only
        #    the moves it really examined are reported as nodes.
        tactical_deadline = perf_counter() + self.TACTICAL_SLICE
        if tactical_deadline > safety_deadline:
            tactical_deadline = safety_deadline
        win, scanned = find_immediate_win(engine, side, moves, tactical_deadline)
        if win is not None:
            spec['completed_depth'] = 1
            spec['nodes'] = scanned
            spec['score'] = MATE - 1
            spec['candidates'] = [{'move': _flat_move(*win), 'score': MATE - 1,
                                   'bound': 'EXACT', 'depth': 1}]
            spec['tactical'] = 'immediate_win'
            spec['time_control']['pool_seconds'] = self._pool_remaining(side)
            return win, spec

        # 2. No measurable budget left: play the best statically ordered legal
        #    move (anytime fallback); the referee clock is the hard limit.
        if alloc <= 0.0:
            fallback_move = order_moves(engine, moves, side)[0]
            spec['candidates'] = []
            spec['fallback_used'] = True
            spec['fallback_reason'] = 'budget_exhausted'
            spec['tactical'] = 'low_budget_legal_move'
            return fallback_move, spec

        # 3. Normal search.  A completed iteration always wins over a
        #    deeper partial one.  The table is opened for this move only: the
        #    repetition history grew since the previous move, so older scores
        #    are not valid any more.
        #
        #    Time base: everything is an absolute time point derived once from
        #    ``start``.  The soft deadline is where a *new* depth may begin; the
        #    hard deadline is the most this move may ever use and is capped by
        #    the whole-game pool that is still left.
        ordered = order_moves(engine, moves, side)
        self._tt.new_search()
        soft_deadline = start + alloc * self.soft_deadline_share
        pool_left = self._pool_remaining(side)
        hard_deadline = start + min(pool_left, alloc * self.hard_deadline_share)
        if hard_deadline < soft_deadline:
            hard_deadline = soft_deadline
        search = AlphaBetaSearch(engine, hard_deadline, self._tt,
                                 use_picker=self.use_picker, use_pvs=self.use_pvs)
        self._model_seconds = 0.0
        model_active = bool(self.use_model_ordering and self._model.active)
        spec['model'] = {
            'enabled': bool(self.use_model_ordering),
            'active': model_active,
            'path': self._model.path,
            'reason': 'ok' if model_active else (
                'disabled' if not self.use_model_ordering else self._model.reason),
            'weights': {key: self._model.meta.get(key)
                        for key in ('depth', 'val_top1', 'samples_train')},
            'seconds': 0.0,
            'tiebreak': False,
        }
        if model_active:
            search.pre_order = lambda moves: self._model_order(engine, side, moves)
        best, score, depth_done, scored = search.run(
            side, self._history[side], self.max_depth, soft_deadline, hard_deadline)
        spec['completed_depth'] = depth_done
        spec['nodes'] = search.nodes
        spec['score'] = score
        spec['stop_reason'] = search.stop_reason
        spec['partial_depth_nodes'] = search.partial_depth_nodes
        spec['depth_stats'] = [dict(entry) for entry in search.depth_stats]
        spec['pvs'] = search.use_pvs
        picker = search.picker_stats
        seconds_per_node = (picker['sort_seconds'] / search.nodes
                            if search.nodes else 0.0)
        spec['move_picker'] = {
            'enabled': search.use_picker,
            'prepares': picker['prepares'],
            'sorts': picker['sorts'],
            'sort_seconds': round(picker['sort_seconds'], 6),
            'gain_queries': picker['gain_queries'],
            'gain_cache_hits': picker['gain_cache_hits'],
            'pick_nodes': picker['pick_nodes'],
            'sort_seconds_per_node': round(seconds_per_node, 9),
        }
        spec['search'] = {
            'nodes': search.nodes,
            'cutoffs': search.cutoffs,
            'tt_slots': self._tt.size,
            'tt_stores': self._tt.stores,
            'tt_hits': self._tt.hits,
            'tt_generation': self._tt.generation,
            'tt_enabled': search.use_tt,
            'picker': dict(spec['move_picker']),
            'pvs': search.use_pvs,
        }
        spec['time_control'].update({
            'soft_deadline_seconds': round(soft_deadline - start, 6),
            'hard_deadline_seconds': round(hard_deadline - start, 6),
            'pool_seconds': round(self._pool_remaining(side), 6),
        })
        candidates = []
        for value, mv, bound, candidate_depth in scored[:5]:
            candidates.append({'move': _flat_move(*mv),
                               'score': None if value is None else int(value),
                               'bound': bound,
                               'depth': candidate_depth})
        spec['candidates'] = candidates

        # 3b. Stage 3 bounded sampling.  It only ever *replaces* the search's move
        #     with another exactly-scored, tactically checked candidate, and it
        #     shares the move's safety budget (``safety_deadline`` is capped by the
        #     remaining whole-game pool).
        spec['eval_flags'] = {'attacker': self.use_attacker_eval,
                              'defender': self.use_defender_eval}
        nodes_before_sampling = search.nodes
        try:
            sampled, sampling = self._maybe_sample(
                engine, side, search, scored, depth_done, score, best,
                safety_deadline)
        except Exception as err:                # noqa: BLE001 - keep it visible
            sampled = None
            sampling = {'enabled': bool(self.use_root_sampling), 'applied': False,
                        'reason': 'sampling_exception',
                        'error': '%s: %s' % (type(err).__name__, err)}
        sampling['nodes_used'] = search.nodes - nodes_before_sampling
        spec['sampling'] = sampling
        if sampled is not None and sampled in legal:
            best = sampled
            spec['sampling']['applied'] = True
        # Only when sampling did not decide: break a proven tie with the model.
        if not spec['sampling'].get('applied') and model_active:
            tie = self._model_tiebreak(engine, side, scored, score)
            if tie is not None:
                best = tie
                spec['model']['tiebreak'] = True
        spec['model']['seconds'] = round(self._model_seconds, 6)

        # 4. Safety net: never hand the opponent a one-move win when a
        #    quieter move exists.  The search already covers this from
        #    depth 2 on; below that an explicit 1-ply filter does it, using
        #    the search's own ranking when there is one.  A filter that runs
        #    out of clock proves nothing and changes nothing.
        if depth_done < 2:
            order_for_safety = [mv for _value, mv, _bound, _depth in scored] if scored else ordered
            safe = first_safe_move(engine, side, order_for_safety, safety_deadline,
                                   self._history[side])
            if safe is not None and safe != best:
                best = safe
                spec['fallback_used'] = True
                spec['fallback_reason'] = 'avoided_immediate_loss'
                spec['tactical'] = 'safety_filter'
            if depth_done == 0:
                spec['fallback_used'] = True
                if spec['fallback_reason'] is None:
                    spec['fallback_reason'] = 'budget_below_search_floor'
                    spec['tactical'] = 'low_budget_legal_move'

        if best is None or best not in legal:
            best = ordered[0] if ordered else None
            spec['fallback_used'] = True
            spec['fallback_reason'] = spec['fallback_reason'] or 'search_returned_no_move'
        return best, spec

    def _new_engine(self, codes):
        """Engine carrying this player's evaluation switches (Stage 3 ablation)."""
        return Engine(codes, eval_attacker=self.use_attacker_eval,
                      eval_defender=self.use_defender_eval)

    # -- Stage 4A: supervised root ordering ----------------------------

    @staticmethod
    def _default_weights_path():
        """Explicit path > ``TEAMXX_WEIGHTS`` env var > file next to this module."""
        override = os.environ.get(MODEL_ENV)
        if override:
            return override
        module_file = globals().get('__file__')
        base = os.path.dirname(os.path.abspath(module_file)) if module_file else os.getcwd()
        return os.path.join(base, MODEL_FILE)

    def _model_order(self, engine, side, moves):
        """Pure permutation of the root move list; the cost is accumulated."""
        started = perf_counter()
        ordered = self._model.order(engine.board, side, engine.king_sq, moves)
        self._model_seconds += perf_counter() - started
        return ordered

    def _model_tiebreak(self, engine, side, scored, best_score):
        """Pick the model's favourite among *exactly equal* completed scores."""
        ties = [mv for value, mv, bound, _depth in scored
                if value == best_score and bound == 'EXACT']
        if len(ties) < 2 or not self._model.active:
            return None
        started = perf_counter()
        chosen = None
        chosen_value = None
        for mv in ties:
            value = self._model.score(engine.board, side, engine.king_sq, mv)
            if chosen_value is None or value > chosen_value:
                chosen_value = value
                chosen = mv
        self._model_seconds += perf_counter() - started
        return chosen

    def _play(self, board, side):
        start = perf_counter()
        try:
            codes = decode_board(board)
        except (KeyError, IndexError, TypeError, ValueError) as err:
            # The referee always hands over a 9x9 character board; anything
            # else is an expected boundary case and stays visible in the record.
            public = _emergency_move(board, side)
            self._record_decision(side, _safe_rows(board), 0.0,
                                  [public[0][0], public[0][1], public[1][0], public[1][1]],
                                  {'fallback_used': True,
                                   'fallback_reason': 'invalid_board',
                                   'exception': '%s: %s' % (type(err).__name__, err)})
            return public

        self._sync_game(codes, side)
        engine = self._new_engine(codes)
        # The incoming position is a real game position: it belongs in the
        # repetition history with our own side to move, immediately.
        self._history[side].add(engine.key(side))
        moves = engine.gen_moves(side)

        spec = {}
        move = None
        if not moves:
            spec = {'fallback_used': True, 'fallback_reason': 'no_legal_move',
                    'tactical': 'no_legal_move'}
        else:
            legal = set(moves)
            pool = self._pool_remaining(side)
            alloc = self.plan_budget(pool, self._moves[side])
            deadline = start + alloc
            span = alloc + self.SAFETY_EXTRA
            if span > pool:
                span = pool
            safety_deadline = start + span
            try:
                move, spec = self._choose(engine, side, moves, legal, deadline,
                                          alloc, safety_deadline, start)
            except Exception as err:            # noqa: BLE001 - keep it visible
                spec = {'fallback_used': True,
                        'fallback_reason': 'search_exception',
                        'tactical': 'search_exception',
                        'exception': '%s: %s' % (type(err).__name__, err)}
                move = None
            if engine.undo:                      # the search leaked a make()
                engine = self._new_engine(codes)
                self._history[side].add(engine.key(side))
            if move is None or move not in legal:
                move = moves[0]
                spec['fallback_used'] = True
                spec['fallback_reason'] = spec.get('fallback_reason') or \
                    'search_move_not_legal'

        if move is None:
            move = _first_legal(codes, side)
            if move is None:
                # No legal move at all: the referee ends the game here, so this
                # is only reachable from a test or a broken caller.
                self._record_decision(side, encode_board(codes), 0.0, None, spec)
                return _emergency_move(board, side)
            spec['fallback_used'] = True
            spec['fallback_reason'] = spec.get('fallback_reason') or 'no_search_result'

        engine.make(move)
        # ... and so is the position our own move creates, with the opponent to move.
        self._history[side].add(engine.key(not side))
        self._last_board = bytes(engine.board)
        engine.unmake()

        elapsed = perf_counter() - start
        self._spent[side] += elapsed
        self._moves[side] += 1
        self._record_decision(side, encode_board(codes), elapsed, _flat_move(*move), spec)
        return [[ROWS[move[0]], COLS[move[0]]], [ROWS[move[1]], COLS[move[1]]]]

    def _record_decision(self, side, rows, elapsed, chosen, spec):
        entry = {
            'algorithm': spec.get('algorithm', 'Alpha-Beta'),
            'completed_depth': spec.get('completed_depth', 0),
            'nodes': spec.get('nodes', 0),
            'score': spec.get('score'),
            'score_perspective': 'side_to_move',
            'candidates': spec.get('candidates', []),
            'budget_seconds': spec.get('budget_seconds', 0.0),
            'tactical': spec.get('tactical'),
            'time_control': spec.get('time_control', {}),
            'search': spec.get('search'),
            'stop_reason': spec.get('stop_reason'),
            'depth_stats': spec.get('depth_stats', []),
            'partial_depth_nodes': spec.get('partial_depth_nodes', 0),
            'move_picker': spec.get('move_picker', {}),
            'pvs': spec.get('pvs', False),
            'root_sampling': spec.get('sampling'),
            'eval_flags': spec.get('eval_flags'),
            'model': spec.get('model'),
            'side': 'attacker' if side else 'defender',
            'board': rows,
            'chosen_move': chosen,
            'elapsed_seconds': elapsed,
            'remaining_seconds': max(0.0, self.total_budget - self._spent[side]),
            'fallback_used': bool(spec.get('fallback_used', False)),
            'fallback_reason': spec.get('fallback_reason'),
        }
        if 'exception' in spec:
            entry['exception'] = spec['exception']
        self.decisions.append(entry)
        return entry

    # -- public interface ---------------------------------------------

    def play_attacker(self, board):
        return self._play(board, True)

    def play_defender(self, board):
        return self._play(board, False)

    # -- optional hooks used by the local multi-opening arena ---------
    #
    # Neither hook is required by the course referee: ``Player()`` keeps the
    # deterministic default, and the referee always starts from the standard
    # position.  They only make local multi-opening evaluation honest.

    def set_seed(self, seed):
        """Install this bot's private RNG stream.

        Stage 1 does not sample from it, so move selection is unchanged.  It
        exists so the arena never has to reseed a module level ``random``, which
        would tie this bot's stream to whatever the runner replaces.
        """
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError('seed must be an int')
        self.seed = int(seed)
        self._rng = _random.Random(self.seed)
        return self

    def load_opening_history(self, opening):
        """Take over the repetition history of an opening played before us.

        The arena replays an opening through the referee and then hands the bot
        the post-opening board.  Without this hook the bot would only know
        positions from its own first move on, and a return to a *pre-opening*
        position would not score as the draw the referee would declare.

        The keys are this bot's own Zobrist, not the referee's (they differ), so
        the hook takes the move list and derives them here.  Returns the number
        of positions added.
        """
        moves = _opening_move_list(opening)
        engine = Engine()
        keys = [engine.key(True)]                 # the standard starting position
        for index, square_move in enumerate(moves):
            attacker = index % 2 == 0
            if square_move not in set(engine.gen_moves(attacker)):
                raise ValueError('opening move %d is not legal: %r'
                                 % (index + 1, (square_move,)))
            engine.make(square_move)
            keys.append(engine.key(not attacker))
        # Both roles receive the same set: every key already carries the side to
        # move, and every one of these positions really occurred in this game.
        self._history = {True: set(keys), False: set(keys)}
        # Treat the opening end as "our last board" so _sync_game reads the next
        # received position as a continuation and cannot drop the history.
        self._last_board = bytes(engine.board)
        # Real ply for the sampling gate: the replayed prefix is part of the game.
        self._opening_plies = len(moves)
        return len(keys)


# ---------------------------------------------------------------
# Last-resort helpers (never depend on search state)
# ---------------------------------------------------------------

def _first_legal(codes, side):
    """First legal move from raw codes, referee-faithful scan order."""
    if side:
        wanted = (ATTACKER,)
    else:
        wanted = (DEFENDER, KING)
    for sr in range(N_SQUARES):
        if codes[sr] not in wanted:
            continue
        for ray in RAYS[sr]:
            for t in ray:
                v = codes[t]
                if v == EMPTY:
                    return (sr, t)
                if v == CASTLE:
                    continue
                break
    return None


def _emergency_move(board, side):
    """Absolute fallback: decode the raw board and return a legal move.

    Only the expected "unreadable board" boundary is absorbed here; anything
    else is a program error and is allowed to surface.
    """
    try:
        codes = decode_board(board)
        move = _first_legal(codes, side)
    except (KeyError, IndexError, TypeError, ValueError):
        return [[0, 3], [1, 3]]
    if move is None:
        return [[0, 3], [1, 3]]
    return [[ROWS[move[0]], COLS[move[0]]], [ROWS[move[1]], COLS[move[1]]]]


# ==== End of file
