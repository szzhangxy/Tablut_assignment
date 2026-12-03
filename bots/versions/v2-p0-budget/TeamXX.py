# ================================================================
# JC4004 Tablut bot - TeamXX
#
# Stage 0 deliverable:
#   * a rule-faithful, compact engine (make/unmake, incremental piece
#     counts / king square / two-sided Zobrist, pre-computed rays),
#   * whole-game dynamic time control on perf_counter with a hard
#     safety margin below the course 60 s budget,
#   * one unified iterative-deepening alpha-beta used by BOTH sides.
#
# No transposition table, no history/killer heuristics, no quiescence,
# no learning: those belong to later stages.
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
# The bot is fully deterministic on purpose (no RNG at all), so that
# game records are reproducible and the Zobrist table cannot be
# perturbed by the match runner replacing a module level ``random``.
# ================================================================

import time

perf_counter = time.perf_counter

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

    __slots__ = ('board', 'hash', 'a_count', 'd_count', 'k_count', 'king_sq', 'undo')

    def __init__(self, codes=None):
        self.board = bytearray(N_SQUARES)
        self.undo = []
        self.hash = 0
        self.a_count = 0
        self.d_count = 0
        self.k_count = 0
        self.king_sq = -1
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

    def evaluate(self):
        """Static score in attacker units (positive = good for attackers)."""
        board = self.board
        if self.k_count == 0:
            return MATE - 900
        ks = self.king_sq
        if EDGE[ks]:
            return -(MATE - 900)

        score = 40 * self.a_count - 55 * self.d_count

        ed = EDGE_DIST[ks]
        if ed <= 1:
            score -= 320
        elif ed == 2:
            score -= 170
        elif ed == 3:
            score -= 70

        # escape lanes of the king (only '.' and 'X' are passable)
        for ray in RAYS[ks]:
            steps = 0
            for t in ray:
                v = board[t]
                if v == EMPTY or v == CASTLE:
                    steps += 1
                else:
                    steps = 0
                    break
            if steps:
                penalty = 230 - 40 * steps
                if penalty > 0:
                    score -= penalty

        for n in NEIGH[ks]:
            if n < 0:
                continue
            v = board[n]
            if v == ATTACKER:
                score += 25
            elif v == DEFENDER:
                score -= 10
        return score


# ---------------------------------------------------------------
# Move ordering (static, approximate; ordering only, never legality)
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


def order_moves(engine, moves, side):
    """Sort moves by a cheap prior: captures first, then king proximity."""
    board = engine.board
    ks = engine.king_sq
    krow = ROWS[ks] if ks >= 0 else -1
    kcol = COLS[ks] if ks >= 0 else -1
    scored = []
    for sr, t in moves:
        code = board[sr]
        pri = 10 * _capture_potential(board, t, code)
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

class SearchTimeout(Exception):
    pass


class AlphaBetaSearch:
    """Iterative-deepening negamax with alpha-beta; one implementation for both sides.

    Scores are always from the side-to-move perspective.  A position that
    repeats a position already on the current search path (the game history
    seeds that path at the root) scores as a draw, matching the referee's
    single-repetition rule.
    """

    def __init__(self, engine, deadline):
        self.engine = engine
        self.deadline = deadline
        self.nodes = 0
        self.path = set()
        self.aborted = False

    def _negamax(self, depth, alpha, beta, side, ply):
        engine = self.engine
        self.nodes += 1
        if not (self.nodes & TIME_CHECK_MASK):
            if perf_counter() >= self.deadline:
                raise SearchTimeout

        key = engine.hash ^ (SIDE_KEY_ATTACKER if side else SIDE_KEY_DEFENDER)

        # Referee precedence: decided wins first, then the repetition draw.
        result = engine.quick_result()
        if result is not None:
            if (result == 'A') == side:
                return MATE - ply
            return -(MATE - ply)

        if key in self.path:
            return 0

        if depth <= 0:
            # The referee also ends a game in a draw when the side to move has
            # no legal move, so a leaf must not fall back to the static score
            # for a stalemated position.
            if not engine.has_any_move(side):
                return 0
            value = engine.evaluate()
            return value if side else -value

        moves = engine.gen_moves(side)
        if not moves:
            return 0                            # referee: no legal move -> draw
        if ply <= 1:
            moves = order_moves(engine, moves, side)

        self.path.add(key)
        make = engine.make
        unmake = engine.unmake
        best = -INF
        try:
            for mv in moves:
                make(mv)
                try:
                    value = -self._negamax(depth - 1, -beta, -alpha, not side, ply + 1)
                finally:
                    unmake()
                if value > best:
                    best = value
                    if best > alpha:
                        alpha = best
                        if alpha >= beta:
                            break
        finally:
            self.path.discard(key)
        return best

    def run(self, side, history_keys, max_depth):
        """Return ``(best_move, score, completed_depth, scored_root_moves)``."""
        engine = self.engine
        self.path = set(history_keys)
        self.path.add(engine.key(side))

        moves = order_moves(engine, engine.gen_moves(side), side)
        best_move = moves[0]
        best_score = None
        depth_done = 0
        best_scored = []
        make = engine.make
        unmake = engine.unmake

        for depth in range(1, max_depth + 1):
            scored = []
            alpha = -INF
            local_best = None
            local_best_score = -INF
            try:
                for mv in moves:
                    make(mv)
                    try:
                        value = -self._negamax(depth - 1, -INF, -alpha, not side, 1)
                    finally:
                        unmake()
                    scored.append((value, mv))
                    if value > local_best_score:
                        local_best_score = value
                        local_best = mv
                    if value > alpha:
                        alpha = value
            except SearchTimeout:
                self.aborted = True
                break
            best_score = local_best_score
            best_move = local_best
            depth_done = depth
            scored.sort(key=lambda item: -item[0])
            best_scored = scored
            moves = [mv for _value, mv in scored]
            if best_score >= MATE_BOUND or best_score <= -MATE_BOUND:
                break
        return best_move, best_score, depth_done, best_scored


# ---------------------------------------------------------------
# Player (public interface used by the course referee)
# ---------------------------------------------------------------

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

    def __init__(self, total_budget=None, safety_margin=None, max_move_budget=None,
                 max_depth=None):
        self.total_budget = float(self.TOTAL_BUDGET if total_budget is None else total_budget)
        self.safety_margin = float(self.SAFETY_MARGIN if safety_margin is None else safety_margin)
        self.max_move_budget = float(self.MAX_MOVE_BUDGET if max_move_budget is None
                                     else max_move_budget)
        self.max_depth = int(self.MAX_DEPTH if max_depth is None else max_depth)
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
        self._resets = 0
        self._start_new_game()

    # -- bookkeeping --------------------------------------------------

    @property
    def usable_budget(self):
        margin = self.safety_margin
        if margin >= self.total_budget:
            margin = 0.0
        return self.total_budget - margin

    def _start_new_game(self):
        """Fresh clocks and fresh repetition history (instance reuse)."""
        self._spent = {True: 0.0, False: 0.0}
        self._moves = {True: 0, False: 0}
        self._last_board = None
        self._history = {True: {START_KEY_ATTACKER}, False: {START_KEY_ATTACKER}}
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

    # -- move selection -----------------------------------------------

    def _choose(self, engine, side, moves, legal, deadline, alloc, safety_deadline):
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
            spec['candidates'] = [{'move': _flat_move(*win), 'score': MATE - 1}]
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
        #    deeper partial one.
        ordered = order_moves(engine, moves, side)
        search = AlphaBetaSearch(engine, deadline)
        best, score, depth_done, scored = search.run(side, self._history[side],
                                                     self.max_depth)
        spec['completed_depth'] = depth_done
        spec['nodes'] = search.nodes
        spec['score'] = score
        candidates = []
        for value, mv in scored[:5]:
            candidates.append({'move': _flat_move(*mv),
                               'score': None if value is None else int(value)})
        spec['candidates'] = candidates

        # 4. Safety net: never hand the opponent a one-move win when a
        #    quieter move exists.  The search already covers this from
        #    depth 2 on; below that an explicit 1-ply filter does it, using
        #    the search's own ranking when there is one.  A filter that runs
        #    out of clock proves nothing and changes nothing.
        if depth_done < 2:
            order_for_safety = [mv for _value, mv in scored] if scored else ordered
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
        engine = Engine(codes)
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
                                          alloc, safety_deadline)
            except Exception as err:            # noqa: BLE001 - keep it visible
                spec = {'fallback_used': True,
                        'fallback_reason': 'search_exception',
                        'tactical': 'search_exception',
                        'exception': '%s: %s' % (type(err).__name__, err)}
                move = None
            if engine.undo:                      # the search leaked a make()
                engine = Engine(codes)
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
