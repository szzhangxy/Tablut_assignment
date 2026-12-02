# ================================================================
# JC4004 Tablut Bot - TeamXX
# Hybrid MCTS (Attacker) + Alpha-Beta (Defender)
# ================================================================

import copy
import time
import random
import math

BOARD_SIZE = 9
CASTLE = (4, 4)
EMPTY_CASTLE = 'X'
EMPTY = '.'
ATTACKER = 'A'
DEFENDER = 'D'
KING = 'K'
DIRECTIONS = [(-1, 0), (0, -1), (1, 0), (0, 1)]
INF = 10 ** 9
MATE = 10 ** 6


# ================================================================
# Board primitives
# ================================================================

def clone_board(board):
    return [row[:] for row in board]


def in_bounds(r, c):
    return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE


def find_king(board):
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if board[r][c] == KING:
                return r, c
    return None


def is_edge(r, c):
    return r == 0 or r == BOARD_SIZE - 1 or c == 0 or c == BOARD_SIZE - 1


def count_pieces(board):
    a = d = k = 0
    for row in board:
        for v in row:
            if v == ATTACKER: a += 1
            elif v == DEFENDER: d += 1
            elif v == KING: k += 1
    return a, d, k


# ================================================================
# Move generation
# ================================================================

def generate_legal_moves(board, attacker=True):
    moves = []
    target = ATTACKER if attacker else (DEFENDER, KING)
    for sr in range(BOARD_SIZE):
        for sc in range(BOARD_SIZE):
            if board[sr][sc] not in target:
                continue
            for dr, dc in DIRECTIONS:
                er, ec = sr + dr, sc + dc
                while in_bounds(er, ec):
                    cell = board[er][ec]
                    if cell == EMPTY_CASTLE:
                        er += dr
                        ec += dc
                        continue
                    if cell != EMPTY:
                        break
                    moves.append((sr, sc, er, ec))
                    er += dr
                    ec += dc
    return moves


# ================================================================
# Apply move + resolve captures
# ================================================================

def apply_move(board, sr, sc, er, ec):
    new = clone_board(board)
    piece = new[sr][sc]
    if (sr, sc) == CASTLE:
        new[sr][sc] = EMPTY_CASTLE
    else:
        new[sr][sc] = EMPTY
    new[er][ec] = piece
    _resolve_captures(new, er, ec)
    return new


def _resolve_captures(board, row, col):
    moving = board[row][col]
    for dr, dc in DIRECTIONS:
        r2, c2 = row + dr, col + dc
        r3, c3 = row + 2 * dr, col + 2 * dc
        if not (in_bounds(r2, c2) and in_bounds(r3, c3)):
            continue

        if moving in (DEFENDER, KING):
            if board[r2][c2] == ATTACKER and board[r3][c3] in (DEFENDER, KING, EMPTY_CASTLE):
                board[r2][c2] = EMPTY

        elif moving == ATTACKER:
            if board[r2][c2] == DEFENDER:
                if board[r3][c3] in (ATTACKER, EMPTY_CASTLE):
                    board[r2][c2] = EMPTY
                elif board[r3][c3] == KING and (r3, c3) == CASTLE:
                    num_surr = sum(1 for j in range(4) if board[4+DIRECTIONS[j][0]][4+DIRECTIONS[j][1]] == ATTACKER)
                    if num_surr == 3:
                        board[r2][c2] = EMPTY
            elif board[r2][c2] == KING:
                king_near = ((r2 == 4 and 2 < c2 < 6) or (c2 == 4 and 2 < r2 < 6))
                if not king_near:
                    if board[r3][c3] == ATTACKER:
                        board[r2][c2] = EMPTY
                else:
                    num_surr = 0
                    for j in range(4):
                        rr = r2 + DIRECTIONS[j][0]
                        cc = c2 + DIRECTIONS[j][1]
                        if not in_bounds(rr, cc): continue
                        if board[rr][cc] in (ATTACKER, EMPTY_CASTLE):
                            num_surr += 1
                    if num_surr == 4:
                        board[r2][c2] = EMPTY


# ================================================================
# Terminal check (sign from attacker perspective)
# ================================================================

def terminal_status(board):
    a_count, d_count, k_count = count_pieces(board)
    king_pos = find_king(board)
    if k_count == 0: return 1
    if king_pos is not None and is_edge(*king_pos): return -1
    if a_count < 2: return -1
    return None


# ================================================================
# Evaluation (from attacker perspective)
# ================================================================

def _count_open_lanes(board, kr, kc):
    lanes = []
    for dr, dc in DIRECTIONS:
        steps = 0
        blocked = False
        r, c = kr + dr, kc + dc
        while in_bounds(r, c):
            if board[r][c] not in (EMPTY, EMPTY_CASTLE):
                blocked = True; break
            steps += 1
            r += dr; c += dc
        if not blocked:
            lanes.append((dr, dc, steps))
    return lanes


def evaluate_attacker(board):
    """Eval from attacker perspective. Positive = good for attacker."""
    a, d, k = count_pieces(board)
    if k == 0: return MATE - 1000
    king_pos = find_king(board)
    if king_pos is not None and is_edge(*king_pos): return -(MATE - 1000)
    if a < 2: return -(MATE - 1000)

    score = 0.0
    score += a * 100
    score -= d * 150

    if king_pos is not None:
        kr, kc = king_pos
        edge_dist = min(kr, kc, BOARD_SIZE - 1 - kr, BOARD_SIZE - 1 - kc)

        # King close to edge = BAD for attacker (defender can escape)
        if edge_dist == 1: score -= 2000
        elif edge_dist == 2: score -= 500
        else: score -= edge_dist * 20

        # Open escape lanes - attacker MUST block them
        lanes = _count_open_lanes(board, kr, kc)
        for dr, dc, dist in lanes:
            if dist <= 3: score -= 500 * (4 - dist)
            elif dist <= 5: score -= 100

        # Attacker surround
        num_adj_att = 0
        for dr, dc in DIRECTIONS:
            nr, nc = kr + dr, kc + dc
            if in_bounds(nr, nc) and board[nr][nc] == ATTACKER:
                num_adj_att += 1

        king_in_castle = (kr, kc) == CASTLE
        king_near_castle = not king_in_castle and ((kr==4 and 2<kc<6) or (kc==4 and 2<kr<6))

        if king_in_castle:
            score += num_adj_att * 80
            if num_adj_att >= 3: score += 800
        elif king_near_castle:
            score += num_adj_att * 60
            if num_adj_att >= 2: score += 400
        else:
            score += num_adj_att * 40
            if num_adj_att >= 2: score += 600

        # Attacker near king
        att_near = 0
        for r in range(max(0, kr-2), min(BOARD_SIZE, kr+3)):
            for c in range(max(0, kc-2), min(BOARD_SIZE, kc+3)):
                if board[r][c] == ATTACKER: att_near += 1
        score += att_near * 15

        # Attacker coverage on escape lanes
        for dr, dc, dist in lanes:
            for step in range(1, dist+1):
                r, c = kr + dr*step, kc + dc*step
                for ndr, ndc in DIRECTIONS:
                    nr, nc = r + ndr, c + ndc
                    if in_bounds(nr, nc) and board[nr][nc] == ATTACKER:
                        score += 30

    # Center control
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if board[r][c] == ATTACKER:
                score += (4 - abs(4-r) + 4 - abs(4-c))

    return score


def evaluate_defender(board):
    """Eval from defender perspective. Positive = good for defender."""
    a, d, k = count_pieces(board)
    if k == 0: return -(MATE - 1000)
    king_pos = find_king(board)
    if king_pos is not None and is_edge(*king_pos): return MATE - 1000
    if a < 2: return MATE - 1000

    score = 0.0
    score += d * 120

    if king_pos is not None:
        kr, kc = king_pos
        edge_dist = min(kr, kc, BOARD_SIZE-1-kr, BOARD_SIZE-1-kc)

        # Defender wants king close to edge
        score += edge_dist * 30
        if edge_dist <= 2:
            score += 200  # Getting close to escape

        # Open escape lanes = GOOD for defender
        lanes = _count_open_lanes(board, kr, kc)
        for dr, dc, dist in lanes:
            if dist <= 3: score += 500 * (4 - dist)
            elif dist <= 5: score += 100

        # Defender shield around king
        shield = 0
        for dr, dc in DIRECTIONS:
            for step in range(1, 3):
                nr, nc = kr + dr*step, kc + dc*step
                if in_bounds(nr, nc) and board[nr][nc] == DEFENDER:
                    shield += 1
        score += shield * 25

        # Attacker surround (bad for defender)
        num_adj_att = 0
        for dr, dc in DIRECTIONS:
            nr, nc = kr + dr, kc + dc
            if in_bounds(nr, nc) and board[nr][nc] == ATTACKER:
                num_adj_att += 1
        score -= num_adj_att * 60

        # King mobility
        king_moves = generate_legal_moves(board, attacker=False)
        king_only = [m for m in king_moves if board[m[0]][m[1]] == KING]
        score += len(king_only) * 20

    return score


# ================================================================
# Move ordering
# ================================================================

def move_order_priority_attacker(board, sr, sc, er, ec):
    pri = 0.0
    for dr, dc in DIRECTIONS:
        r2, c2 = er+dr, ec+dc
        r3, c3 = er+2*dr, ec+2*dc
        if not (in_bounds(r2,c2) and in_bounds(r3,c3)): continue
        if board[r2][c2] == DEFENDER and board[r3][c3] in (ATTACKER, EMPTY_CASTLE):
            pri += 1000
        if board[r2][c2] == KING:
            king_near = ((r2==4 and 2<c2<6) or (c2==4 and 2<r2<6))
            if not king_near and board[r3][c3]==ATTACKER: pri += 5000
            elif not king_near: pri += 100
            else:
                ns = 0
                for j in range(4):
                    rr=r2+DIRECTIONS[j][0]; cc=c2+DIRECTIONS[j][1]
                    if in_bounds(rr,cc) and board[rr][cc] in (ATTACKER, EMPTY_CASTLE): ns += 1
                pri += ns * 200
    king_pos = find_king(board)
    if king_pos is not None:
        dist_before = abs(sr-king_pos[0]) + abs(sc-king_pos[1])
        dist_after = abs(er-king_pos[0]) + abs(ec-king_pos[1])
        pri += (dist_before - dist_after) * 10
    return pri


def move_order_priority_defender(board, sr, sc, er, ec):
    pri = 0.0
    moving = board[sr][sc]
    # Captures
    for dr, dc in DIRECTIONS:
        r2, c2 = er+dr, ec+dc
        r3, c3 = er+2*dr, ec+2*dc
        if not (in_bounds(r2,c2) and in_bounds(r3,c3)): continue
        if board[r2][c2] == ATTACKER and board[r3][c3] in (DEFENDER, KING, EMPTY_CASTLE):
            pri += 1000
    # If moving king, prioritize moves toward edge
    if moving == KING:
        # Distance to nearest edge
        dist_before = min(sr, sc, BOARD_SIZE-1-sr, BOARD_SIZE-1-sc)
        dist_after = min(er, ec, BOARD_SIZE-1-er, BOARD_SIZE-1-ec)
        pri += (dist_before - dist_after) * 50  # Toward edge is good
        # Moves that land on edge
        if is_edge(er, ec):
            pri += 10000  # Winning move!
    return pri


# ================================================================
# Alpha-Beta for Defender
# ================================================================

class AlphaBetaSearcher:
    def __init__(self, time_limit):
        self.time_limit = time_limit
        self.start_time = None
        self.nodes = 0
        self.current_depth = 0
        self.root_candidates = []
        self.decision = {}

    def _time_up(self):
        return (time.time() - self.start_time) >= self.time_limit

    def negamax(self, board, depth, alpha, beta, is_attacker):
        self.nodes += 1
        if self._time_up():
            raw = evaluate_attacker(board) if is_attacker else -evaluate_defender(board)
            return raw if is_attacker else -raw, None

        status = terminal_status(board)
        if status is not None:
            val = status * (MATE - depth)
            return (val if is_attacker else -val), None

        if depth == 0:
            raw = evaluate_attacker(board) if is_attacker else -evaluate_defender(board)
            return (raw if is_attacker else -raw), None

        moves = generate_legal_moves(board, attacker=is_attacker)
        if not moves: return 0, None

        if is_attacker:
            moves.sort(key=lambda m: move_order_priority_attacker(board, m[0], m[1], m[2], m[3]), reverse=True)
        else:
            moves.sort(key=lambda m: move_order_priority_defender(board, m[0], m[1], m[2], m[3]), reverse=True)

        best_move = moves[0]
        best_val = -INF

        for m in moves:
            nb = apply_move(board, m[0], m[1], m[2], m[3])
            child_val, _ = self.negamax(nb, depth-1, -beta, -alpha, not is_attacker)
            child_val = -child_val
            if self._time_up(): break
            if depth == self.current_depth:
                self.root_candidates.append({
                    'move': list(m),
                    'score': child_val,
                })
            if child_val > best_val:
                best_val = child_val
                best_move = m
            if best_val > alpha: alpha = best_val
            if alpha >= beta: break

        return best_val, best_move

    def search(self, board, is_attacker, initial_depth=2):
        self.start_time = time.time()
        self.nodes = 0
        moves = generate_legal_moves(board, attacker=is_attacker)
        if len(moves) <= 1:
            move = moves[0] if moves else None
            self.decision = {
                'algorithm': 'Alpha-Beta',
                'completed_depth': 0,
                'nodes': 0,
                'score': None,
                'candidates': [{'move': list(move), 'score': None}] if move else [],
            }
            return move

        if is_attacker:
            moves.sort(key=lambda m: move_order_priority_attacker(board, m[0], m[1], m[2], m[3]), reverse=True)
        else:
            moves.sort(key=lambda m: move_order_priority_defender(board, m[0], m[1], m[2], m[3]), reverse=True)
        best_move = moves[0]
        best_score = None
        completed_depth = 0
        best_candidates = []

        depth = initial_depth
        while depth <= 8:
            if self._time_up(): break
            self.current_depth = depth
            self.root_candidates = []
            val, move = self.negamax(board, depth, -INF, INF, is_attacker)
            if self._time_up(): break
            if move is not None:
                best_move = move
                best_score = val
                completed_depth = depth
                best_candidates = sorted(
                    self.root_candidates,
                    key=lambda candidate: candidate['score'],
                    reverse=True,
                )[:5]
            depth += 1

        self.decision = {
            'algorithm': 'Alpha-Beta',
            'completed_depth': completed_depth,
            'nodes': self.nodes,
            'score': best_score,
            'candidates': best_candidates,
        }
        return best_move


# ================================================================
# MCTS for Attacker
# ================================================================

class MCTSNode:
    __slots__ = ('parent','move','board','is_attacker_turn','children','untried','wins','visits')
    def __init__(self, parent, move, board, is_attacker_turn):
        self.parent = parent
        self.move = move
        self.board = board
        self.is_attacker_turn = is_attacker_turn
        self.children = []
        self.untried = generate_legal_moves(board, attacker=is_attacker_turn)
        self.wins = 0
        self.visits = 0


class MCTSSearcher:
    def __init__(self, time_limit, c=1.414, max_sim_moves=60):
        self.time_limit = time_limit
        self.c = c
        self.max_sim_moves = max_sim_moves
        self.decision = {}

    def _ucb1(self, node):
        if node.visits == 0: return float('inf')
        return node.wins / node.visits + self.c * math.sqrt(math.log(node.parent.visits) / node.visits)

    def _select(self, node):
        while node.children and not node.untried:
            node = max(node.children, key=self._ucb1)
        return node

    def _expand(self, node):
        if not node.untried: return node
        m = node.untried.pop()
        nb = apply_move(node.board, m[0], m[1], m[2], m[3])
        ch = MCTSNode(node, m, nb, not node.is_attacker_turn)
        node.children.append(ch)
        return ch

    def _simulate(self, board, is_attacker_turn):
        sb = copy.deepcopy(board)
        sat = is_attacker_turn
        for _ in range(self.max_sim_moves):
            st = terminal_status(sb)
            if st is not None: return st  # 1=attacker win, -1=defender win
            ms = generate_legal_moves(sb, attacker=sat)
            if not ms: return 0
            m = random.choice(ms)
            sb = apply_move(sb, m[0], m[1], m[2], m[3])
            sat = not sat
        raw = evaluate_attacker(sb)
        return 1 if raw > 0 else (-1 if raw < 0 else 0)

    def _backprop(self, node, result):
        while node is not None:
            node.visits += 1
            if not node.is_attacker_turn:
                node.wins += result
            else:
                node.wins += -result
            node = node.parent

    def search(self, board, is_attacker, time_limit=None):
        if time_limit is None: time_limit = self.time_limit
        root = MCTSNode(None, None, copy.deepcopy(board), is_attacker)
        if len(root.untried) <= 1:
            move = root.untried[0] if root.untried else None
            self.decision = {
                'algorithm': 'MCTS',
                'simulations': 0,
                'candidates': [{'move': list(move), 'visits': 0, 'attacker_win_rate': None}] if move else [],
            }
            return move
        start = time.time(); sims = 0
        while time.time() - start < time_limit:
            node = self._select(root)
            if node.untried: node = self._expand(node)
            res = self._simulate(node.board, node.is_attacker_turn)
            self._backprop(node, res); sims += 1
        if not root.children:
            move = root.untried[0] if root.untried else None
        else:
            move = max(root.children, key=lambda c: c.visits).move
        self.decision = {
            'algorithm': 'MCTS',
            'simulations': sims,
            'candidates': [
                {
                    'move': list(child.move),
                    'visits': child.visits,
                    'attacker_win_rate': child.wins / child.visits if child.visits else None,
                }
                for child in sorted(root.children, key=lambda child: child.visits, reverse=True)[:5]
            ],
        }
        return move


# ================================================================
# Player class (public interface for Tablut framework)
# ================================================================

class Player:
    """
    Tablut bot for both roles.
    Uses MCTS for Attacker (better long-term planning), Alpha-Beta for Defender.
    """

    TOTAL_BUDGET = 60.0

    def __init__(self):
        self.attacker_time = self.TOTAL_BUDGET
        self.defender_time = self.TOTAL_BUDGET
        self.decisions = []
        self._last_search_decision = {}

    def _get_move(self, board, is_attacker):
        remaining = self.attacker_time if is_attacker else self.defender_time

        # Time allocation per move - conservative to avoid timeout
        # Typical game: 30-60 moves each side; must stay well under 60s budget
        # Use half of remaining / 20 as per-move budget, with hard caps
        per_move = max(0.3, min(remaining * 0.5, remaining / 20))
        if is_attacker:
            # MCTS for attacker - slightly less per move since sims are slow
            alloc = min(per_move, 1.5)
        else:
            # Alpha-Beta for defender - can go a bit deeper
            alloc = min(per_move, 2.0)

        if is_attacker:
            searcher = MCTSSearcher(time_limit=alloc, c=1.414, max_sim_moves=50)
        else:
            searcher = AlphaBetaSearcher(time_limit=alloc)

        move = searcher.search(board, is_attacker=is_attacker)
        self._last_search_decision = searcher.decision
        if move is None:
            legal = generate_legal_moves(board, attacker=is_attacker)
            move = legal[0] if legal else None
        self._last_search_decision['chosen_move'] = list(move) if move else None
        return move

    def _record_decision(self, board, side, move, elapsed, fallback=False):
        self.decisions.append({
            **self._last_search_decision,
            'side': 'attacker' if side else 'defender',
            'board': [''.join(row) for row in board],
            'chosen_move': [move[0][0], move[0][1], move[1][0], move[1][1]] if move else None,
            'elapsed_seconds': elapsed,
            'remaining_seconds': self.attacker_time if side else self.defender_time,
            'fallback_used': fallback,
        })

    def play_attacker(self, board):
        t0 = time.time()
        self._last_search_decision = {}
        fallback = False
        try:
            move = self._get_move(board, True)
            if move is None:
                self._last_search_decision['fallback_reason'] = 'search returned no move'
                return [[0, 3], [1, 3]]
            sr, sc, er, ec = move
            result = [[sr, sc], [er, ec]]
            # Safety check
            legal = generate_legal_moves(board, attacker=True)
            if not any((sr, sc, er, ec) == m for m in legal):
                m = legal[0]
                result = [[m[0], m[1]], [m[2], m[3]]]
                fallback = True
            elapsed = time.time() - t0
            self.attacker_time -= elapsed
            self._record_decision(board, True, result, elapsed, fallback)
            return result
        except Exception:
            try:
                legal = generate_legal_moves(board, attacker=True)
                if legal:
                    m = legal[0]
                    self._last_search_decision['fallback_reason'] = 'search raised an exception'
                    elapsed = time.time() - t0
                    self.attacker_time -= elapsed
                    self._record_decision(board, True, [[m[0], m[1]], [m[2], m[3]]], elapsed, True)
                    return [[m[0], m[1]], [m[2], m[3]]]
            except Exception:
                pass
            return [[0, 3], [1, 3]]

    def play_defender(self, board):
        t0 = time.time()
        self._last_search_decision = {}
        fallback = False
        try:
            move = self._get_move(board, False)
            if move is None:
                self._last_search_decision['fallback_reason'] = 'search returned no move'
                return [[4, 4], [3, 4]]
            sr, sc, er, ec = move
            result = [[sr, sc], [er, ec]]
            legal = generate_legal_moves(board, attacker=False)
            if not any((sr, sc, er, ec) == m for m in legal):
                m = legal[0]
                result = [[m[0], m[1]], [m[2], m[3]]]
                fallback = True
            elapsed = time.time() - t0
            self.defender_time -= elapsed
            self._record_decision(board, False, result, elapsed, fallback)
            return result
        except Exception:
            try:
                legal = generate_legal_moves(board, attacker=False)
                if legal:
                    m = legal[0]
                    self._last_search_decision['fallback_reason'] = 'search raised an exception'
                    elapsed = time.time() - t0
                    self.defender_time -= elapsed
                    self._record_decision(board, False, [[m[0], m[1]], [m[2], m[3]]], elapsed, True)
                    return [[m[0], m[1]], [m[2], m[3]]]
            except Exception:
                pass
            return [[4, 4], [3, 4]]
