"""Standard-library unittest suite for the stage-0 Tablut engine and player.

Run from the repository root:

    py -3.12 -B -m unittest discover -s tests -v

The unchanged course referee (required_files/Tablut.py) is the oracle for
every rule test: legal move sets, boards after a move, capture corner cases,
terminal results and repetition are all compared against it.  The player
level tests only assert things the referee's rules make true (legal move,
budget respected, tactical priority, no instant loss).

Optional performance comparison (not part of unittest discovery):

    py -3.12 -B tests/test_tablut_engine.py
"""

import os
import random
import sys
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _candidate in (ROOT, os.path.join(ROOT, 'required_files')):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

import Tablut as referee_module          # noqa: E402  (required_files/Tablut.py)
import TeamXX                            # noqa: E402

START_ROWS = list(TeamXX.START_ROWS)
BOARD = TeamXX.BOARD_SIZE


# ---------------------------------------------------------------
# helpers
# ---------------------------------------------------------------

def copy_rows(rows):
    return [row[:] for row in rows]


def board_from(pieces):
    """Build a 9x9 string board from ``(row, col, char)`` tuples."""
    grid = [['.'] * BOARD for _ in range(BOARD)]
    for r, c, ch in pieces:
        grid[r][c] = ch
    return [''.join(row) for row in grid]


def to_sq(mv):
    """``[[r, c], [r, c]]`` -> ``(from_square, to_square)``."""
    return (mv[0][0] * BOARD + mv[0][1], mv[1][0] * BOARD + mv[1][1])


def to_flat(sr, t):
    return [sr // BOARD, sr % BOARD, t // BOARD, t % BOARD]


def apply_engine_move(rows, side, sq_move):
    engine = TeamXX.Engine(TeamXX.decode_board(rows))
    assert sq_move in set(engine.gen_moves(side)), 'helper given an illegal move'
    engine.make(sq_move)
    return TeamXX.encode_board(engine.board)


def first_legal(rows, side):
    engine = TeamXX.Engine(TeamXX.decode_board(rows))
    return engine.gen_moves(side)[0]


def rotate_cw(rows):
    """Rotate a 9x9 string board by 90 degrees clockwise."""
    return [''.join(rows[BOARD - 1 - c][r] for c in range(BOARD)) for r in range(BOARD)]


def eval_of(rows):
    return TeamXX.Engine(TeamXX.decode_board(rows)).evaluate()


def expected_after_move(rows, sq_move, captured=()):
    """Independent expectation for "apply one move to this board".

    Built from the rule statement only - the moving piece leaves its square
    (the vacated castle becomes 'X', every other square '.'), the destination
    holds the piece, and every captured square becomes '.' - so it is not a
    copy of either engine's output.
    """
    grid = [list(row) for row in rows]
    src = (sq_move[0] // BOARD, sq_move[0] % BOARD)
    dst = (sq_move[1] // BOARD, sq_move[1] % BOARD)
    piece = grid[src[0]][src[1]]
    grid[src[0]][src[1]] = 'X' if src == (4, 4) else '.'
    grid[dst[0]][dst[1]] = piece
    for r, c in captured:
        grid[r][c] = '.'
    return [''.join(row) for row in grid]


class RefereeOracle:
    """Thin wrapper around the untouched course referee."""

    def __init__(self):
        self.ref = referee_module.Tablut()

    def try_move(self, rows, side, sq_move):
        """Return ``(accepted, rows_after)`` for one referee-arbitrated move."""
        self.ref.board = [list(row) for row in rows]
        self.ref.rounds_played = 0
        accepted = self.ref.make_move(
            side, [[sq_move[0] // BOARD, sq_move[0] % BOARD],
                   [sq_move[1] // BOARD, sq_move[1] % BOARD]])
        return accepted, [''.join(row) for row in self.ref.board]

    def game_over(self, rows, attacker_to_move):
        """Referee verdict for a position: ``(winner, is_repetition)``."""
        self.ref.board = [list(row) for row in rows]
        self.ref.winner = None
        self.ref.past_positions = []
        digest = self.ref.compute_zobrist_hash(attacker_to_move)
        self.ref.past_positions = [digest]
        over = self.ref.check_if_game_over(attacker_to_move)
        return (self.ref.winner if over else None), over


def referee_line(rows, moves):
    """Replay a scripted line; return ``(winner, repetition_ply)``."""
    ref = referee_module.Tablut()
    ref.board = [list(row) for row in rows]
    ref.winner = None
    ref.past_positions = [ref.compute_zobrist_hash(True)]
    repetition = None
    for index, (side, sq_move) in enumerate(moves, start=1):
        ok = ref.make_move(side, [[sq_move[0] // BOARD, sq_move[0] % BOARD],
                                  [sq_move[1] // BOARD, sq_move[1] % BOARD]])
        assert ok, 'scripted move %d rejected by the referee' % index
        already = ref.compute_zobrist_hash(not side) in ref.past_positions
        if ref.check_if_game_over(not side):
            if already or ref.winner is None:
                repetition = index
            break
    return ref.winner, repetition


def engine_line(rows, moves):
    """Replay a scripted line on the engine; return ``(keys, first_repeat_ply)``."""
    engine = TeamXX.Engine(TeamXX.decode_board(rows))
    keys = [engine.key(True)]
    seen = {keys[0]}
    first_repeat = None
    for index, (side, sq_move) in enumerate(moves, start=1):
        engine.make(sq_move)
        key = engine.key(not side)
        if key in seen and first_repeat is None:
            first_repeat = index
        seen.add(key)
        keys.append(key)
    return keys, first_repeat


# ---------------------------------------------------------------
# Engine vs referee
# ---------------------------------------------------------------

class EngineRuleTests(unittest.TestCase):

    def setUp(self):
        self.oracle = RefereeOracle()

    def test_start_board_matches_course_referee(self):
        ref = referee_module.Tablut()
        self.assertEqual([''.join(row) for row in ref.board], START_ROWS)
        self.assertEqual(TeamXX.encode_board(TeamXX.decode_board(START_ROWS)),
                         START_ROWS)
        engine = TeamXX.Engine(TeamXX.decode_board(START_ROWS))
        self.assertEqual((engine.a_count, engine.d_count, engine.k_count), (16, 8, 1))
        self.assertEqual(engine.king_sq, 4 * BOARD + 4)
        self.assertEqual(TeamXX.decode_board(START_ROWS)[4 * BOARD + 4], TeamXX.KING)

    def test_legal_moves_match_referee_brute_force(self):
        boards = [START_ROWS]
        board = apply_engine_move(START_ROWS, True, first_legal(START_ROWS, True))
        board = apply_engine_move(board, False, first_legal(board, False))
        boards.append(board)
        for rows in boards:
            engine = TeamXX.Engine(TeamXX.decode_board(rows))
            for side in (True, False):
                mine = set(engine.gen_moves(side))
                for sr in range(TeamXX.N_SQUARES):
                    for t in range(TeamXX.N_SQUARES):
                        if sr == t:
                            continue
                        accepted, _after = self.oracle.try_move(rows, side, (sr, t))
                        self.assertEqual(
                            accepted, (sr, t) in mine,
                            msg='side=%s move %s referee=%s engine=%s'
                                % (side, to_flat(sr, t), accepted, (sr, t) in mine))

    def test_move_results_match_referee_over_random_games(self):
        for seed in (11, 22, 33):
            rng = random.Random(seed)
            engine = TeamXX.Engine(TeamXX.decode_board(START_ROWS))
            rows = list(START_ROWS)
            for ply in range(40):
                side = (ply % 2 == 0)
                self.assertIsNone(engine.game_result(side),
                                  msg='engine ended early, seed %d ply %d' % (seed, ply))
                moves = engine.gen_moves(side)
                self.assertTrue(moves)
                sq_move = rng.choice(moves)
                accepted, ref_rows = self.oracle.try_move(rows, side, sq_move)
                self.assertTrue(accepted)
                engine.make(sq_move)
                self.assertEqual(TeamXX.encode_board(engine.board), ref_rows,
                                 msg='board mismatch seed %d ply %d' % (seed, ply))
                # incremental state must agree with a from-scratch rebuild
                self.assertEqual(engine.hash, TeamXX._placement_hash(engine.board))
                fresh = TeamXX.Engine(TeamXX.decode_board(ref_rows))
                self.assertEqual(
                    (engine.a_count, engine.d_count, engine.k_count, engine.king_sq),
                    (fresh.a_count, fresh.d_count, fresh.k_count, fresh.king_sq))
                rows = ref_rows
                if engine.game_result(not side) is not None:
                    break

    def test_make_unmake_restores_everything(self):
        for seed in (5, 6, 7):
            rng = random.Random(seed)
            engine = TeamXX.Engine(TeamXX.decode_board(START_ROWS))
            applied = 0
            for ply in range(50):
                side = (ply % 2 == 0)
                if engine.game_result(side) is not None:
                    break
                moves = engine.gen_moves(side)
                if not moves:
                    break
                sq_move = rng.choice(moves)
                before = (bytes(engine.board), engine.hash, engine.a_count,
                          engine.d_count, engine.k_count, engine.king_sq)
                engine.make(sq_move)
                self.assertEqual(engine.hash, TeamXX._placement_hash(engine.board))
                self.assertEqual(len(engine.undo), applied + 1)
                engine.unmake()
                after = (bytes(engine.board), engine.hash, engine.a_count,
                         engine.d_count, engine.k_count, engine.king_sq)
                self.assertEqual(before, after, msg='unmake mismatch seed %d ply %d'
                                 % (seed, ply))
                self.assertEqual(len(engine.undo), applied)
                engine.make(sq_move)         # keep the game going
                applied += 1

    def test_zobrist_distinguishes_side_and_castle_marker(self):
        # a crafted position: the start board pins the king in the castle
        rows = board_from([(4, 4, 'K'), (0, 0, 'A'), (0, 1, 'A')])
        codes = TeamXX.decode_board(rows)
        self.assertNotEqual(TeamXX.position_key(codes, True),
                            TeamXX.position_key(codes, False))
        engine = TeamXX.Engine(codes)
        before = engine.key(True)
        king_move = None
        for sr, t in engine.gen_moves(False):
            if engine.board[sr] == TeamXX.KING:
                king_move = (sr, t)
                break
        self.assertIsNotNone(king_move, 'the king must have a move in this position')
        engine.make(king_move)
        self.assertEqual(engine.board[4 * BOARD + 4], TeamXX.CASTLE)
        self.assertNotEqual(engine.key(True), before)
        self.assertEqual(engine.hash, TeamXX._placement_hash(engine.board))
        engine.unmake()
        self.assertEqual(engine.key(True), before)


class CaptureRuleTests(unittest.TestCase):
    """The referee's unusual capture rules, all cross-checked against it."""

    def setUp(self):
        self.oracle = RefereeOracle()

    def _assert_engine_matches(self, rows, side, sq_move, expect_rows):
        accepted, ref_rows = self.oracle.try_move(rows, side, sq_move)
        self.assertTrue(accepted, msg='referee rejected the crafted move')
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        engine.make(sq_move)
        self.assertEqual(TeamXX.encode_board(engine.board), ref_rows)
        self.assertEqual(ref_rows, expect_rows)

    def test_attacker_captures_defender_attacker_supported(self):
        rows = board_from([(0, 0, 'A'), (4, 1, 'D'), (4, 2, 'A'), (6, 6, 'K')])
        sq_move = (0 * BOARD + 0, 4 * BOARD + 0)
        expect = expected_after_move(rows, sq_move, captured=[(4, 1)])
        self._assert_engine_matches(rows, True, sq_move, expect)
        self.assertEqual(expect[0][0], '.')          # source vacated
        self.assertEqual(expect[4][0], 'A')          # destination filled
        self.assertEqual(expect[4][1], '.')          # defender captured

    def test_defender_captures_attacker_using_castle_marker(self):
        rows = board_from([(0, 6, 'D'), (4, 4, 'X'), (4, 5, 'A'), (7, 4, 'K')])
        sq_move = (0 * BOARD + 6, 4 * BOARD + 6)
        expect = expected_after_move(rows, sq_move, captured=[(4, 5)])
        self._assert_engine_matches(rows, False, sq_move, expect)
        self.assertEqual(expect[0][6], '.')
        self.assertEqual(expect[4][6], 'D')
        self.assertEqual(expect[4][5], '.')          # attacker pulled onto the marker
        self.assertEqual(expect[4][4], 'X')          # the marker itself survives

    def test_castle_marker_is_passable_but_not_a_destination(self):
        rows = board_from([(0, 0, 'A'), (4, 0, 'A'), (4, 4, 'X'), (7, 7, 'K')])
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        destinations = set(t for sr, t in engine.gen_moves(True) if sr == 4 * BOARD + 0)
        self.assertNotIn(4 * BOARD + 4, destinations)
        for col in (5, 6, 7, 8):
            self.assertIn(4 * BOARD + col, destinations)
        accepted, _rows = self.oracle.try_move(rows, True, (4 * BOARD, 4 * BOARD + 5))
        self.assertTrue(accepted)
        rejected, _rows = self.oracle.try_move(rows, True, (4 * BOARD, 4 * BOARD + 4))
        self.assertFalse(rejected)

    def test_attacker_sandwiches_defender_against_king_on_castle(self):
        rows = board_from([(4, 4, 'K'), (4, 3, 'D'), (3, 4, 'A'), (5, 4, 'A'),
                           (4, 5, 'A'), (0, 2, 'A')])
        sq_move = (0 * BOARD + 2, 4 * BOARD + 2)
        expect = expected_after_move(rows, sq_move, captured=[(4, 3)])
        self._assert_engine_matches(rows, True, sq_move, expect)
        self.assertEqual(expect[0][2], '.')
        self.assertEqual(expect[4][2], 'A')
        self.assertEqual(expect[4][3], '.')          # defender eaten by three attackers
        self.assertEqual(expect[4][4], 'K')          # the king itself stays

    def test_attacker_captures_open_king(self):
        rows = board_from([(3, 2, 'K'), (3, 3, 'A'), (1, 1, 'A')])
        sq_move = (1 * BOARD + 1, 3 * BOARD + 1)
        expect = expected_after_move(rows, sq_move, captured=[(3, 2)])
        self._assert_engine_matches(rows, True, sq_move, expect)
        self.assertEqual(expect[1][1], '.')
        self.assertEqual(expect[3][1], 'A')
        self.assertEqual(expect[3][2], '.')
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        engine.make(sq_move)
        self.assertEqual(engine.k_count, 0)
        self.assertEqual(engine.quick_result(), 'A')

    def test_king_captured_on_castle_leaves_empty_square(self):
        rows = board_from([(4, 4, 'K'), (3, 4, 'A'), (5, 4, 'A'), (4, 3, 'A'),
                           (0, 5, 'A')])
        sq_move = (0 * BOARD + 5, 4 * BOARD + 5)
        expect = expected_after_move(rows, sq_move, captured=[(4, 4)])
        self._assert_engine_matches(rows, True, sq_move, expect)
        self.assertEqual(expect[0][5], '.')
        self.assertEqual(expect[4][5], 'A')
        # the referee writes '.', never 'X', at the captured king's square
        self.assertEqual(expect[4][4], '.')

    def test_king_beside_castle_needs_four_way_surround_with_marker(self):
        rows = board_from([(4, 3, 'K'), (4, 4, 'X'), (3, 3, 'A'), (5, 3, 'A'),
                           (0, 2, 'A')])
        sq_move = (0 * BOARD + 2, 4 * BOARD + 2)
        expect = expected_after_move(rows, sq_move, captured=[(4, 3)])
        self._assert_engine_matches(rows, True, sq_move, expect)
        self.assertEqual(expect[0][2], '.')
        self.assertEqual(expect[4][2], 'A')
        self.assertEqual(expect[4][3], '.')
        self.assertEqual(expect[4][4], 'X')
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        engine.make(sq_move)
        self.assertEqual(engine.k_count, 0)


class TerminalRuleTests(unittest.TestCase):

    def setUp(self):
        self.oracle = RefereeOracle()

    def test_win_conditions_are_checked_before_draws(self):
        # king boxed in on the edge: escape win beats the no-move draw
        rows = board_from([(0, 4, 'K'), (0, 3, 'A'), (1, 4, 'A'), (0, 5, 'A')])
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        self.assertEqual(engine.game_result(False), 'D')
        self.assertFalse(engine.has_any_move(False))
        winner, _over = self.oracle.game_over(rows, False)
        self.assertEqual(winner, 'D')

    def test_no_king_means_attacker_win(self):
        rows = board_from([(0, 0, 'A'), (1, 1, 'A'), (2, 2, 'D')])
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        self.assertEqual(engine.game_result(False), 'A')
        winner, _over = self.oracle.game_over(rows, False)
        self.assertEqual(winner, 'A')

    def test_single_attacker_means_defender_win(self):
        rows = board_from([(0, 0, 'A'), (4, 4, 'K'), (2, 2, 'D')])
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        self.assertEqual(engine.game_result(True), 'D')
        winner, _over = self.oracle.game_over(rows, True)
        self.assertEqual(winner, 'D')

    def test_no_legal_move_is_a_draw(self):
        rows = board_from([(4, 4, 'K'), (3, 4, 'A'), (5, 4, 'A'), (4, 3, 'A'),
                           (4, 5, 'A')])
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        self.assertFalse(engine.has_any_move(False))
        self.assertEqual(engine.game_result(False), 'draw')
        winner, over = self.oracle.game_over(rows, False)
        self.assertTrue(over)
        self.assertIsNone(winner)
        self.assertIsNone(engine.game_result(True))

    def test_repetition_detection_matches_referee(self):
        rows = board_from([(4, 4, 'K'), (0, 0, 'A'), (0, 2, 'A')])
        moves = [
            (True, (0 * BOARD + 2, 0 * BOARD + 3)),
            (False, (4 * BOARD + 4, 3 * BOARD + 4)),      # king leaves the castle
            (True, (0 * BOARD + 3, 0 * BOARD + 2)),
            (False, (3 * BOARD + 4, 3 * BOARD + 5)),
            (True, (0 * BOARD + 2, 0 * BOARD + 3)),
            (False, (3 * BOARD + 5, 3 * BOARD + 4)),      # back to the position after ply 2
        ]
        winner, repetition = referee_line(rows, moves)
        self.assertIsNone(winner)
        self.assertEqual(repetition, 6)
        keys, engine_repeat = engine_line(rows, moves)
        self.assertEqual(engine_repeat, 6)
        self.assertEqual(keys[2], keys[6])


class ContinuityCheckTests(unittest.TestCase):
    """``_is_successor`` must be a real one-move legality test, not a shape test."""

    def _codes(self, rows):
        return bytes(TeamXX.decode_board(rows))

    def test_accepts_a_plain_legal_move(self):
        prev = board_from([(0, 0, 'A'), (6, 6, 'K')])
        move = (0 * BOARD + 0, 0 * BOARD + 1)
        cur = expected_after_move(prev, move)
        self.assertTrue(TeamXX._is_successor(self._codes(prev), self._codes(cur), True))

    def test_accepts_a_capture(self):
        prev = board_from([(0, 0, 'A'), (4, 1, 'D'), (4, 2, 'A'), (6, 6, 'K')])
        move = (0 * BOARD + 0, 4 * BOARD + 0)
        cur = expected_after_move(prev, move, captured=[(4, 1)])
        self.assertTrue(TeamXX._is_successor(self._codes(prev), self._codes(cur), True))

    def test_accepts_the_king_leaving_the_castle(self):
        prev = board_from([(4, 4, 'K'), (0, 0, 'A')])
        cur = board_from([(4, 4, 'X'), (3, 4, 'K'), (0, 0, 'A')])
        self.assertTrue(TeamXX._is_successor(self._codes(prev), self._codes(cur), False))
        # the attacker cannot have produced that board
        self.assertFalse(TeamXX._is_successor(self._codes(prev), self._codes(cur), True))

    def test_rejects_a_blocked_jump(self):
        prev = board_from([(0, 0, 'A'), (0, 1, 'A'), (6, 6, 'K')])
        cur = board_from([(0, 1, 'A'), (0, 2, 'A'), (6, 6, 'K')])
        self.assertFalse(TeamXX._is_successor(self._codes(prev), self._codes(cur), True))

    def test_rejects_a_vanishing_piece_the_move_cannot_capture(self):
        # A(0,4)->(1,4) is legal, but it cannot capture the defender on the
        # castle; a sparse delta test used to accept exactly this board
        prev = board_from([(0, 4, 'A'), (4, 4, 'D'), (6, 6, 'K')])
        cur = board_from([(1, 4, 'A'), (6, 6, 'K')])
        self.assertFalse(TeamXX._is_successor(self._codes(prev), self._codes(cur), True))


# ---------------------------------------------------------------
# Player behaviour
# ---------------------------------------------------------------

class EvaluationTests(unittest.TestCase):
    """Attacker-normalised evaluation: lanes, blockade, net, edge and symmetry."""

    def test_open_lane_severity_grows_as_the_escape_gets_closer(self):
        # the same material, only the distance of the single open lane differs
        far = board_from([(3, 4, 'K'), (4, 4, 'D'), (3, 3, 'D'), (3, 5, 'D'),
                          (7, 0, 'A'), (7, 1, 'A')])
        middle = board_from([(2, 4, 'K'), (3, 4, 'D'), (2, 3, 'D'), (2, 5, 'D'),
                             (7, 0, 'A'), (7, 1, 'A')])
        near = board_from([(1, 4, 'K'), (2, 4, 'D'), (1, 3, 'D'), (1, 5, 'D'),
                           (7, 0, 'A'), (7, 1, 'A')])
        score_far = eval_of(far)
        score_middle = eval_of(middle)
        score_near = eval_of(near)
        self.assertLess(score_near, score_middle)
        self.assertLess(score_middle, score_far)
        self.assertGreater(score_middle - score_near, 500)
        # the distance-3 / distance-2 / distance-1 weights themselves
        self.assertEqual(score_far + TeamXX.LANE_OPEN[3], score_middle + TeamXX.LANE_OPEN[2])
        self.assertEqual(score_middle + TeamXX.LANE_OPEN[2], score_near + TeamXX.LANE_OPEN[1])

    def test_any_edge_square_is_already_a_defender_win(self):
        for r, c in ((0, 4), (0, 0), (8, 4), (4, 8), (4, 0)):
            rows = board_from([(r, c, 'K'), (0, 8, 'A'), (8, 0, 'A')])
            engine = TeamXX.Engine(TeamXX.decode_board(rows))
            self.assertEqual(engine.quick_result(), 'D')
            self.assertEqual(engine.evaluate(), -(TeamXX.MATE - 900))

    def test_defender_opening_a_lane_helps_the_defender(self):
        rows = board_from([(3, 4, 'K'), (2, 4, 'D'), (4, 4, 'D'), (3, 3, 'D'),
                           (3, 5, 'D'), (7, 0, 'A'), (7, 1, 'A')])
        before = eval_of(rows)
        move = (2 * BOARD + 4, 2 * BOARD + 3)         # D(2,4) -> D(2,3)
        after = eval_of(apply_engine_move(rows, False, move))
        self.assertLess(after, before)                # attacker score drops
        self.assertGreater(before - after, 500)

    def test_attacker_closing_a_lane_helps_the_attacker(self):
        rows = board_from([(3, 4, 'K'), (4, 4, 'D'), (3, 3, 'D'), (3, 5, 'D'),
                           (0, 3, 'A'), (7, 0, 'A')])
        before = eval_of(rows)
        move = (0 * BOARD + 3, 0 * BOARD + 4)         # A(0,3) -> A(0,4)
        after = eval_of(apply_engine_move(rows, True, move))
        self.assertGreater(after, before)
        self.assertGreater(after - before, 500)

    def test_outer_net_deployment_is_rewarded(self):
        blocked = [(3, 3, 'K'), (2, 3, 'D'), (4, 3, 'D'), (3, 2, 'D'), (3, 4, 'D')]
        near = eval_of(board_from(blocked + [(5, 5, 'A')]))
        far = eval_of(board_from(blocked + [(8, 8, 'A')]))
        self.assertEqual(near - far, TeamXX.NET_DEPLOY)

    def test_evaluation_is_c4_symmetric(self):
        for pieces in ([(4, 4, 'K'), (2, 4, 'D'), (3, 3, 'A'), (5, 5, 'A'),
                        (6, 2, 'D'), (8, 0, 'A')],
                       [(4, 4, 'X'), (3, 4, 'K'), (0, 0, 'A'), (8, 8, 'D'),
                        (6, 6, 'A')]):
            rows = board_from(pieces)
            reference = eval_of(rows)
            for _ in range(3):
                rows = rotate_cw(rows)
                self.assertEqual(eval_of(rows), reference)


class TranspositionTableTests(unittest.TestCase):
    """Capacity bounded, key verified, depth preferred, mate scores normalised."""

    def test_key_is_verified_so_a_slot_collision_is_a_miss(self):
        table = TeamXX.TranspositionTable(bits=4)
        key_a = 0x0123456789ABCDEF
        key_b = key_a ^ (1 << 40)                     # different key, same low bits
        self.assertEqual(key_a & table.mask, key_b & table.mask)
        table.store(key_a, 3, TeamXX.TT_EXACT, 42, (0, 1))
        self.assertEqual(table.probe(key_a), (3, TeamXX.TT_EXACT, 42, (0, 1)))
        self.assertIsNone(table.probe(key_b))
        self.assertEqual(table.probe(key_a)[2], 42)

    def test_table_never_grows_past_its_slots(self):
        table = TeamXX.TranspositionTable(bits=4)
        self.assertEqual(table.size, 16)
        for i in range(1000):
            table.store(i + 1, 1, TeamXX.TT_EXACT, i, None)
        self.assertEqual(len(table.slots), table.size)
        for entry in table.slots:
            self.assertTrue(entry is None or len(entry) == 6)

    def test_entries_are_only_visible_inside_their_own_search(self):
        table = TeamXX.TranspositionTable(bits=4)
        key = 0x2A2A2A2A2A2A2A2A
        table.store(key, 4, TeamXX.TT_EXACT, 77, (0, 1))
        self.assertEqual(table.probe(key)[2], 77)
        table.new_search()                             # the game history changed
        self.assertIsNone(table.probe(key))
        self.assertGreaterEqual(table.generation, 1)
        table.store(key, 4, TeamXX.TT_EXACT, 88, (0, 1))
        self.assertEqual(table.probe(key)[2], 88)      # fresh entry is usable again

    def test_replacement_prefers_the_deeper_entry(self):
        table = TeamXX.TranspositionTable(bits=4)
        table.store(1000, 5, TeamXX.TT_EXACT, 1, None)
        table.store(1000 + table.size, 2, TeamXX.TT_EXACT, 2, None)
        self.assertEqual(table.probe(1000)[2], 1)     # shallower foreign entry lost
        table.store(1000 + table.size, 9, TeamXX.TT_EXACT, 3, None)
        self.assertEqual(table.probe(1000 + table.size)[2], 3)
        self.assertIsNone(table.probe(1000))

    def test_mate_scores_are_ply_normalised(self):
        win = TeamXX.MATE - 4
        self.assertEqual(TeamXX._tt_probe_score(TeamXX._tt_store_score(win, 0), 6),
                         TeamXX.MATE - 10)
        loss = -(TeamXX.MATE - 4)
        self.assertEqual(TeamXX._tt_probe_score(TeamXX._tt_store_score(loss, 0), 6),
                         -(TeamXX.MATE - 10))
        # plain scores are untouched
        self.assertEqual(TeamXX._tt_probe_score(TeamXX._tt_store_score(37, 3), 9), 37)


class SearchTests(unittest.TestCase):
    """TT cutoffs, ordering chains, killer/history bookkeeping and timeouts."""

    def setUp(self):
        self.rows = board_from([(4, 4, 'K'), (0, 0, 'A'), (0, 2, 'A'), (8, 0, 'D')])

    def _engine(self):
        return TeamXX.Engine(TeamXX.decode_board(self.rows))

    def test_tt_cutoff_returns_the_cached_value(self):
        engine = self._engine()
        search = TeamXX.AlphaBetaSearch(engine, time.perf_counter() + 30.0)
        first = search._negamax(2, -TeamXX.INF, TeamXX.INF, True, 0)
        self.assertGreater(search.nodes, 1)
        search.nodes = 0
        second = search._negamax(2, -TeamXX.INF, TeamXX.INF, True, 0)
        self.assertEqual(second, first)
        self.assertEqual(search.nodes, 1)             # served from the table
        self.assertGreaterEqual(search.tt.hits, 1)

    def test_tt_bounds_are_used_for_cutoffs(self):
        engine = self._engine()
        search = TeamXX.AlphaBetaSearch(engine, time.perf_counter() + 30.0)
        key = engine.key(True)
        search.tt.store(key, 3, TeamXX.TT_LOWER, 500, (0, 1))
        self.assertEqual(search._negamax(2, -TeamXX.INF, 100, True, 0), 500)
        search.tt.store(key, 3, TeamXX.TT_UPPER, -500, (0, 1))
        self.assertEqual(search._negamax(2, -100, TeamXX.INF, True, 0), -500)
        self.assertEqual(search.nodes, 2)             # both answered by bounds

    def test_order_chain_is_tt_then_killer_then_history(self):
        rows = board_from([(7, 7, 'K'), (0, 0, 'A'), (0, 1, 'A')])
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        moves = engine.gen_moves(True)
        self.assertGreaterEqual(len(moves), 3)
        tt_move = moves[-1]
        killer = moves[-2]
        history_move = moves[-3]
        history = [0] * TeamXX.HISTORY_KEYS
        history[history_move[0] * TeamXX.N_SQUARES + history_move[1]] = 1 << 19
        ordered = TeamXX.order_moves(engine, moves, True, 1, tt_move, (killer, None),
                                     history)
        self.assertEqual(ordered[0], tt_move)
        self.assertEqual(ordered[1], killer)
        self.assertEqual(ordered[2], history_move)

    def test_immediate_king_escape_leads_the_order_without_a_tt_move(self):
        rows = board_from([(1, 4, 'K'), (2, 4, 'D'), (1, 3, 'D'), (1, 5, 'D'),
                           (0, 0, 'A'), (8, 8, 'A')])
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        ordered = TeamXX.order_moves(engine, engine.gen_moves(False), False)
        self.assertEqual(ordered[0], (1 * BOARD + 4, 0 * BOARD + 4))

    def test_killer_and_history_bookkeeping(self):
        engine = self._engine()
        search = TeamXX.AlphaBetaSearch(engine, time.perf_counter() + 30.0)
        search._remember_cutoff((0, 1), True, 3, 2)
        self.assertEqual(search.killers[2][0], (0, 1))
        self.assertEqual(search.history[0][0 * TeamXX.N_SQUARES + 1], 9)
        search._remember_cutoff((0, 2), True, 4, 2)
        self.assertEqual(search.killers[2][0], (0, 2))
        self.assertEqual(search.killers[2][1], (0, 1))
        self.assertEqual(search.history[0][0 * TeamXX.N_SQUARES + 2], 16)

    def test_search_prunes_and_leaves_the_engine_untouched(self):
        engine = self._engine()
        before = (bytes(engine.board), engine.hash, engine.a_count, engine.d_count,
                  engine.k_count, engine.king_sq)
        search = TeamXX.AlphaBetaSearch(engine, time.perf_counter() + 30.0)
        move, score, depth_done, scored = search.run(True, set(), 3)
        self.assertGreaterEqual(depth_done, 1)
        self.assertIsNotNone(score)
        self.assertIn(move, set(engine.gen_moves(True)))
        self.assertGreater(search.cutoffs, 0)
        after = (bytes(engine.board), engine.hash, engine.a_count, engine.d_count,
                 engine.k_count, engine.king_sq)
        self.assertEqual(before, after)
        self.assertEqual(engine.undo, [])
        self.assertEqual(search.path, {engine.key(True)})

    def test_timeout_keeps_the_last_complete_iteration(self):
        # Phase 1: a controllable clock that is still alive for the first
        # iteration and already dead for the second one.  The boundary check in
        # ``run`` makes this independent of the 64-node interrupt cadence.
        engine = self._engine()
        root_moves = len(engine.gen_moves(True))
        self.assertLess(root_moves, TeamXX.TIME_CHECK_MASK + 1)   # depth 1 fits one slot
        calls = [0]

        def fake_clock():
            calls[0] += 1
            return calls[0] * 10.0          # 10.0 at depth 1, 20.0 for the next one

        with mock.patch.object(TeamXX, 'perf_counter', fake_clock):
            search = TeamXX.AlphaBetaSearch(engine, 15.0)
            move, score, depth_done, scored = search.run(True, set(), 6)
        self.assertTrue(search.aborted)
        self.assertEqual(depth_done, 1)               # a finished iteration, not a partial one
        self.assertIsNotNone(score)
        self.assertEqual(len(scored), root_moves)     # every root move scored exactly once
        self.assertIn(move, set(engine.gen_moves(True)))
        self.assertEqual(engine.undo, [])
        self.assertEqual(search.path, {engine.key(True)})

        # Phase 2: an interrupt raised inside a node (the in-search timeout
        # path) must also be caught, keep the completed iteration and unwind
        # every make() on the way out.
        engine = self._engine()
        search = TeamXX.AlphaBetaSearch(engine, time.perf_counter() + 30.0)
        original = search._negamax
        counted = [0]
        limit = root_moves + 2                        # inside the second iteration

        def interrupting(depth, alpha, beta, side, ply):
            counted[0] += 1
            if counted[0] > limit:
                raise TeamXX.SearchTimeout
            return original(depth, alpha, beta, side, ply)

        search._negamax = interrupting
        move, score, depth_done, scored = search.run(True, set(), 6)
        self.assertTrue(search.aborted)
        self.assertEqual(depth_done, 1)
        self.assertIsNotNone(score)
        self.assertEqual(len(scored), root_moves)
        self.assertIn(move, set(engine.gen_moves(True)))
        self.assertEqual(engine.undo, [])
        self.assertEqual(search.path, {engine.key(True)})
        # no entry may claim a depth deeper than the last completed iteration
        stored_depths = [entry[2] for entry in search.tt.slots if entry is not None]
        self.assertLessEqual(max(stored_depths, default=0), depth_done)

    def test_context_digest_is_a_set_digest(self):
        a, b, c = 0x1111111111111111, 0x2222222222222222, 0x4444444444444444
        self.assertEqual(TeamXX._context_digest([a, b, c]),
                         TeamXX._context_digest([c, a, b]))      # order independent
        self.assertEqual(TeamXX._context_digest({a, b}),
                         TeamXX._context_digest([b, a]))         # set semantics
        self.assertNotEqual(TeamXX._context_digest([a, b]),
                            TeamXX._context_digest([a, c]))      # different sets differ
        self.assertEqual(TeamXX._context_digest([]), 0)
        self.assertEqual(TeamXX._context_digest([a]) ^ a, 0)     # incremental in/out

    def test_repetition_draw_is_scoped_to_its_context(self):
        # a quiet position with a real static edge for the defender
        rows = board_from([(3, 3, 'K'), (2, 3, 'D'), (4, 3, 'D'), (3, 2, 'D'),
                           (0, 0, 'A'), (0, 8, 'A')])
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        search = TeamXX.AlphaBetaSearch(engine, time.perf_counter() + 30.0)
        key = engine.key(False)

        # context H1: the position was already visited -> draw under that key
        search.path = {key}
        search.context = key
        self.assertEqual(search._negamax(2, -TeamXX.INF, TeamXX.INF, False, 1), 0)
        self.assertIsNone(search.tt.probe(key))       # nothing stored for this node

        # context H2: nothing visited -> a real score, cached under its own key
        search.path = set()
        search.context = 0
        score = search._negamax(2, -TeamXX.INF, TeamXX.INF, False, 1)
        self.assertNotEqual(score, 0)
        self.assertIsNotNone(search.tt.probe(key))
        self.assertEqual(search.context, 0)           # context unwound exactly

        # the cached H2 score must not mask the H1 draw
        search.path = {key}
        search.context = key
        self.assertEqual(search._negamax(2, -TeamXX.INF, TeamXX.INF, False, 1), 0)

    def test_the_tt_key_includes_the_visited_set(self):
        # same position, two different visited sets -> two independent entries
        rows = board_from([(4, 4, 'K'), (0, 0, 'A'), (0, 2, 'A'), (8, 0, 'D')])
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        search = TeamXX.AlphaBetaSearch(engine, time.perf_counter() + 30.0)
        key = engine.key(True)

        search.path = set()
        search.context = 0
        plain = search._negamax(2, -TeamXX.INF, TeamXX.INF, True, 0)
        self.assertEqual(search.context, 0)
        self.assertIsNotNone(search.tt.probe(key))

        other = 0x5A5A5A5A5A5A5A5A
        search.path = {other}
        search.context = other
        seeded = search._negamax(2, -TeamXX.INF, TeamXX.INF, True, 0)
        self.assertEqual(search.context, other)       # balanced enter/exit
        self.assertEqual(seeded, plain)               # the value itself is unchanged
        self.assertNotEqual(key ^ other, key)
        self.assertIsNotNone(search.tt.probe(key ^ other))   # stored under its own key

    def test_an_interrupted_node_stores_nothing(self):
        engine = self._engine()
        search = TeamXX.AlphaBetaSearch(engine, time.perf_counter() + 30.0)
        key = engine.key(True)
        original = search._negamax
        seen = [0]

        def dying(depth, alpha, beta, side, ply):
            seen[0] += 1
            if seen[0] > 3:                 # two grandchildren are searched first
                raise TeamXX.SearchTimeout
            return original(depth, alpha, beta, side, ply)

        search._negamax = dying
        with self.assertRaises(TeamXX.SearchTimeout):
            search._negamax(2, -TeamXX.INF, TeamXX.INF, True, 0)
        self.assertIsNone(search.tt.probe(key))       # incomplete node: no entry
        self.assertEqual(engine.undo, [])             # every make() was unwound
        self.assertEqual(search.path, set())
        self.assertEqual(search.context, 0)           # and the digest as well

    def test_player_opens_the_table_once_per_move(self):
        player = TeamXX.Player(total_budget=5.0, safety_margin=0.0, max_depth=1)
        rows = copy_rows(START_ROWS)
        move = player.play_attacker(rows)
        first = player._tt.generation
        self.assertEqual(first, 1)                     # one search, one generation
        board_after = apply_engine_move(rows, True, to_sq(move))
        reply = first_legal(board_after, False)
        board_next = apply_engine_move(board_after, False, reply)
        player.play_attacker(board_next)
        self.assertEqual(player._tt.generation, first + 1)


class PlayerInterfaceTests(unittest.TestCase):

    def _tiny(self, **kwargs):
        kwargs.setdefault('total_budget', 0.05)
        kwargs.setdefault('safety_margin', 0.0)
        return TeamXX.Player(**kwargs)

    def test_version_id_follows_the_maintainer_prefix(self):
        self.assertEqual(TeamXX.VERSION_ID, 'zdh-v3-classic-search')
        for name in ('Engine', 'AlphaBetaSearch', 'TranspositionTable', 'Player'):
            self.assertTrue(hasattr(TeamXX, name), name)
        self.assertTrue(callable(getattr(TeamXX.Player, 'play_attacker', None)))
        self.assertTrue(callable(getattr(TeamXX.Player, 'play_defender', None)))

    def test_returns_legal_move_for_both_sides_and_records_telemetry(self):
        rows = copy_rows(START_ROWS)
        attacker = self._tiny()
        move = attacker.play_attacker(rows)
        self.assertEqual(len(move), 2)
        for point in move:
            self.assertEqual(len(point), 2)
            for value in point:
                self.assertIs(type(value), int)
                self.assertTrue(0 <= value < BOARD)
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        self.assertIn(to_sq(move), set(engine.gen_moves(True)))

        decision = attacker.decisions[-1]
        for field in ('algorithm', 'completed_depth', 'nodes', 'score', 'candidates',
                      'side', 'board', 'chosen_move', 'elapsed_seconds',
                      'remaining_seconds', 'fallback_used', 'fallback_reason'):
            self.assertIn(field, decision)
        self.assertEqual(decision['side'], 'attacker')
        self.assertEqual(decision['algorithm'], 'Alpha-Beta')
        self.assertEqual(decision['chosen_move'], to_flat(*to_sq(move)))
        self.assertEqual(decision['board'], list(START_ROWS))
        self.assertLessEqual(len(decision['candidates']), 5)
        for candidate in decision['candidates']:
            self.assertEqual(len(candidate['move']), 4)
        self.assertLess(decision['elapsed_seconds'], 0.5)
        self.assertLessEqual(decision['remaining_seconds'], attacker.total_budget)

        board_after = apply_engine_move(rows, True, to_sq(move))
        defender = self._tiny()
        reply = defender.play_defender(board_after)
        engine_after = TeamXX.Engine(TeamXX.decode_board(board_after))
        self.assertIn(to_sq(reply), set(engine_after.gen_moves(False)))
        self.assertEqual(defender.decisions[-1]['side'], 'defender')

    def test_accepts_rows_strings_and_tuples(self):
        attacker = self._tiny()
        move = attacker.play_attacker(tuple(START_ROWS))
        engine = TeamXX.Engine(TeamXX.decode_board(START_ROWS))
        self.assertIn(to_sq(move), set(engine.gen_moves(True)))
        rows = [list(row) for row in START_ROWS]
        board_after = apply_engine_move(rows, True, to_sq(move))
        defender = self._tiny()
        move = defender.play_defender(tuple(board_after))
        engine_after = TeamXX.Engine(TeamXX.decode_board(board_after))
        self.assertIn(to_sq(move), set(engine_after.gen_moves(False)))

    def test_defender_takes_the_immediate_escape(self):
        rows = board_from([(1, 4, 'K'), (2, 4, 'D'), (1, 3, 'D'), (1, 5, 'D'),
                           (0, 0, 'A'), (8, 8, 'A')])
        defender = self._tiny()
        move = defender.play_defender(rows)
        self.assertEqual(to_sq(move), (1 * BOARD + 4, 0 * BOARD + 4))
        self.assertEqual(defender.decisions[-1]['tactical'], 'immediate_win')

    def test_attacker_takes_the_immediate_king_capture(self):
        rows = board_from([(3, 2, 'K'), (3, 3, 'A'), (1, 1, 'A')])
        attacker = self._tiny()
        move = attacker.play_attacker(rows)
        self.assertEqual(to_sq(move), (1 * BOARD + 1, 3 * BOARD + 1))
        self.assertEqual(attacker.decisions[-1]['tactical'], 'immediate_win')

    def test_attacker_never_hands_over_a_free_escape(self):
        rows = board_from([(1, 4, 'K'), (2, 4, 'D'), (1, 3, 'D'), (1, 5, 'D'),
                           (0, 0, 'A'), (8, 8, 'A')])
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        attacker = self._tiny(total_budget=5.0, max_depth=1)
        move = attacker.play_attacker(rows)
        sq_move = to_sq(move)
        self.assertFalse(TeamXX.is_instant_loss(engine, sq_move, True),
                         msg='chosen move %s loses immediately' % (move,))
        # only blocking (0,4) avoids the immediate escape on this board
        self.assertEqual(sq_move, (0 * BOARD + 0, 0 * BOARD + 4))
        losing = [mv for mv in engine.gen_moves(True)
                  if TeamXX.is_instant_loss(engine, mv, True)]
        self.assertTrue(losing, 'the crafted board must contain losing moves')

    def test_defender_never_unblocks_a_king_capture(self):
        # the king is immobile; the defender piece on (4,2) is the only
        # thing stopping A(5,2)->(4,2) from capturing the king
        rows = board_from([(3, 2, 'K'), (3, 1, 'D'), (3, 3, 'D'), (4, 2, 'D'),
                           (2, 2, 'A'), (5, 2, 'A')])
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        defender = self._tiny(total_budget=5.0, max_depth=1)
        move = defender.play_defender(rows)
        sq_move = to_sq(move)
        self.assertFalse(TeamXX.is_instant_loss(engine, sq_move, False),
                         msg='chosen move %s loses immediately' % (move,))
        self.assertNotEqual(sq_move[0], 4 * BOARD + 2,
                            'the blocker at (4, 2) must not walk away')
        blocker_moves = [mv for mv in engine.gen_moves(False) if mv[0] == 4 * BOARD + 2]
        self.assertTrue(blocker_moves)
        for mv in blocker_moves:
            self.assertTrue(TeamXX.is_instant_loss(engine, mv, False),
                            msg='vacating (4, 2) must lose at once: %s' % (to_flat(*mv),))

    def test_selfplay_stays_legal_under_the_course_referee(self):
        ref = referee_module.Tablut()
        attacker = self._tiny()
        defender = self._tiny()
        plies = 0
        for ply in range(40):
            side = (ply % 2 == 0)
            current = copy_rows(ref.board)
            if side:
                move = attacker.play_attacker(current)
            else:
                move = defender.play_defender(current)
            self.assertTrue(ref.make_move(side, move),
                            msg='illegal move %r at ply %d' % (move, ply + 1))
            plies += 1
            if ref.check_if_game_over(not side):
                break
        self.assertGreater(plies, 0)
        self.assertIn(ref.winner, ('A', 'D', None))

    def test_new_game_reuse_resets_clocks_and_history(self):
        rows = copy_rows(START_ROWS)
        attacker = self._tiny()
        move = attacker.play_attacker(rows)
        self.assertEqual(attacker._moves[True], 1)
        self.assertGreater(attacker._spent[True], 0.0)
        self.assertEqual(attacker._resets, 1)        # a fresh instance needs no reset
        self.assertGreaterEqual(len(attacker._history[True]), 2)

        board_after = apply_engine_move(rows, True, to_sq(move))
        defender_move = first_legal(board_after, False)
        board_next = apply_engine_move(board_after, False, defender_move)
        attacker.play_attacker(board_next)
        self.assertEqual(attacker._moves[True], 2)          # same game continues
        self.assertEqual(attacker._resets, 1)

        attacker.play_attacker(copy_rows(START_ROWS))       # a fresh game
        self.assertEqual(attacker._moves[True], 1)
        self.assertEqual(attacker._resets, 2)

        defender = self._tiny()
        opening = apply_engine_move(rows, True, to_sq(move))
        defender.play_defender(opening)                     # defender's first call
        self.assertEqual(defender._moves[False], 1)
        self.assertEqual(defender._resets, 1)

    def test_discontinuous_opening_reply_resets_the_clock(self):
        player = TeamXX.Player(total_budget=1.0, safety_margin=0.0, max_depth=1)
        player._last_board = bytes(TeamXX.decode_board(
            board_from([(4, 4, 'K'), (0, 0, 'A'), (8, 8, 'D')])))
        player._moves[False] = 20
        player._spent[False] = 0.5
        resets = player._resets
        opening = apply_engine_move(copy_rows(START_ROWS), True,
                                    first_legal(START_ROWS, True))
        player.play_defender(opening)
        self.assertEqual(player._resets, resets + 1)
        self.assertEqual(player._moves[False], 1)          # clock restarted
        self.assertLess(player._spent[False], 0.5)         # old spend was dropped
        self.assertIn(TeamXX.position_key(TeamXX.decode_board(opening), False),
                      player._history[False])

    def test_legal_continuation_keeps_the_clock_even_with_opening_shape(self):
        player = TeamXX.Player(total_budget=1.0, safety_margin=0.0, max_depth=1)
        # the received board carries the "defender's first reply" shape, but it
        # is a legal continuation of the last post-move board, so nothing resets
        player._last_board = bytes(TeamXX.decode_board(copy_rows(START_ROWS)))
        player._moves[False] = 20
        player._spent[False] = 0.5
        resets = player._resets
        opening = apply_engine_move(copy_rows(START_ROWS), True,
                                    first_legal(START_ROWS, True))
        player.play_defender(opening)
        self.assertEqual(player._resets, resets)
        self.assertEqual(player._moves[False], 21)
        self.assertGreater(player._spent[False], 0.5)

    def test_broken_chain_without_opening_shape_keeps_the_clock(self):
        player = TeamXX.Player(total_budget=1.0, safety_margin=0.0, max_depth=1)
        player._last_board = None
        player._moves[False] = 3
        player._spent[False] = 0.2
        player._history[False].add(0x1234)                 # stale entry
        resets = player._resets
        board = board_from([(4, 4, 'K'), (0, 0, 'A'), (0, 1, 'A'), (8, 0, 'D')])
        player.play_defender(board)
        self.assertEqual(player._resets, resets)           # budget protected
        self.assertEqual(player._moves[False], 4)
        self.assertGreater(player._spent[False], 0.2)
        self.assertNotIn(0x1234, player._history[False])    # stale history dropped

    def test_history_keeps_both_sides_and_search_treats_input_as_draw(self):
        rows = board_from([(4, 4, 'K'), (0, 0, 'A'), (0, 2, 'A'), (8, 0, 'D')])
        attacker = self._tiny(total_budget=5.0, safety_margin=0.0, max_depth=1)
        move = attacker.play_attacker(rows)

        incoming = TeamXX.Engine(TeamXX.decode_board(rows))
        self.assertIn(incoming.key(True), attacker._history[True])       # our turn
        board_after = apply_engine_move(rows, True, to_sq(move))
        after = TeamXX.Engine(TeamXX.decode_board(board_after))
        self.assertIn(after.key(False), attacker._history[True])         # their turn

        reply = first_legal(board_after, False)
        board_next = apply_engine_move(board_after, False, reply)
        attacker.play_attacker(board_next)
        later = TeamXX.Engine(TeamXX.decode_board(board_next))
        self.assertIn(later.key(True), attacker._history[True])

        # a search seeded with that real history scores the recorded position
        # (the bot's own earlier input) as a draw
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        search = TeamXX.AlphaBetaSearch(engine, time.perf_counter() + 30.0)
        search.path = set(attacker._history[True])
        self.assertEqual(search._negamax(3, -TeamXX.INF, TeamXX.INF, True, 0), 0)

    def test_leaf_scores_a_stalemate_as_a_draw(self):
        rows = board_from([(4, 4, 'K'), (3, 4, 'A'), (5, 4, 'A'), (4, 3, 'A'),
                           (4, 5, 'A')])
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        self.assertFalse(engine.has_any_move(False))
        self.assertNotEqual(engine.evaluate(), 0)
        search = TeamXX.AlphaBetaSearch(engine, time.perf_counter() + 5.0)
        self.assertEqual(search._negamax(0, -TeamXX.INF, TeamXX.INF, False, 0), 0)

    def test_safety_check_reports_unknown_instead_of_safe(self):
        rows = copy_rows(START_ROWS)
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        move = engine.gen_moves(True)[0]
        expired = time.perf_counter() - 1.0
        self.assertIsNone(TeamXX.is_instant_loss(engine, move, True, deadline=expired))
        self.assertIsNone(TeamXX.first_safe_move(engine, True, engine.gen_moves(True),
                                                 expired))
        live = time.perf_counter() + 30.0
        self.assertIs(TeamXX.is_instant_loss(engine, move, True, deadline=live), False)

    def test_repetition_does_not_mask_a_decided_result(self):
        rows = copy_rows(START_ROWS)
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        move = engine.gen_moves(True)[0]
        probe = TeamXX.Engine(TeamXX.decode_board(rows))
        probe.make(move)
        history = {probe.key(False)}       # the move recreates a real game position

        # referee order: a decided loss outranks the repetition draw
        with mock.patch.object(TeamXX.Engine, 'quick_result', lambda self: 'D'):
            self.assertIs(
                TeamXX.is_instant_loss(engine, move, True, history=history), True)
        # and with no decided result the repetition is still a draw, not a loss
        with mock.patch.object(TeamXX.Engine, 'quick_result', lambda self: None):
            self.assertIs(
                TeamXX.is_instant_loss(engine, move, True, history=history), False)

    def test_search_failure_is_recorded_not_hidden(self):
        rows = copy_rows(START_ROWS)
        player = self._tiny()

        def boom(*_args, **_kwargs):
            raise RuntimeError('boom')

        with mock.patch.object(TeamXX.AlphaBetaSearch, 'run', boom):
            move = player.play_attacker(rows)
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        self.assertIn(to_sq(move), set(engine.gen_moves(True)))
        decision = player.decisions[-1]
        self.assertTrue(decision['fallback_used'])
        self.assertEqual(decision['fallback_reason'], 'search_exception')
        self.assertIn('RuntimeError', decision['exception'])
        self.assertIn('boom', decision['exception'])

    def test_budget_allocator_never_overspends(self):
        player = self._tiny(total_budget=60.0, safety_margin=6.0)
        usable = player.usable_budget
        self.assertAlmostEqual(usable, 54.0)
        pool = usable
        spent = 0.0
        share_limit = player.max_pool_share
        for played in range(400):
            alloc = player.plan_budget(pool, played)
            self.assertGreaterEqual(alloc, 0.0)
            self.assertLessEqual(alloc, pool + 1e-12)
            if pool <= 0.0:
                self.assertEqual(alloc, 0.0)
                break
            self.assertGreater(alloc, 0.0)
            self.assertLessEqual(
                alloc, max(pool * share_limit, player.min_search_budget) + 1e-12)
            if played < player.opening_moves:
                self.assertLessEqual(alloc, player.opening_cap + 1e-12)
            pool -= alloc
            spent += alloc
        self.assertLessEqual(spent, usable + 1e-9)
        self.assertLessEqual(pool, 1e-9)

        # a 150-ply game (75 moves per side) still keeps a wide margin
        pool = usable
        spent = 0.0
        for played in range(75):
            alloc = player.plan_budget(pool, played)
            pool -= alloc
            spent += alloc
        self.assertLess(spent, usable - 1.0)
        self.assertGreater(player.total_budget - spent, 6.0)

    def test_low_budget_fallback_is_legal_and_cheap(self):
        rows = copy_rows(START_ROWS)
        player = TeamXX.Player(total_budget=0.05, safety_margin=0.0,
                               max_move_budget=0.05, max_depth=1)
        start = time.perf_counter()
        move = player.play_attacker(rows)
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 0.5)
        engine = TeamXX.Engine(TeamXX.decode_board(rows))
        self.assertIn(to_sq(move), set(engine.gen_moves(True)))
        decision = player.decisions[-1]
        self.assertEqual(decision['chosen_move'], to_flat(*to_sq(move)))
        self.assertLessEqual(decision['elapsed_seconds'], elapsed + 1e-9)


# ---------------------------------------------------------------
# optional benchmark
# ---------------------------------------------------------------

def _benchmark(repeats=3, cap_seconds=20.0):
    print('stage-1 search benchmark (single process, perf_counter)')
    print('python: %s' % sys.version.split()[0])
    for depth in (1, 2, 3, 4):
        best = None
        for _ in range(repeats):
            engine = TeamXX.Engine(TeamXX.decode_board(START_ROWS))
            search = TeamXX.AlphaBetaSearch(engine, time.perf_counter() + cap_seconds)
            started = time.perf_counter()
            _move, _score, done, _scored = search.run(True, set(), depth)
            elapsed = time.perf_counter() - started
            record = (elapsed, search.nodes, done)
            if best is None or record[0] < best[0]:
                best = record
        elapsed, nodes, done = best
        rate = nodes / elapsed if elapsed > 0 else 0.0
        print('attacker depth %d: %.3f s, %d nodes, %.0f nodes/s, completed=%d (cap %.0fs)'
              % (depth, elapsed, nodes, rate, done, cap_seconds))

    player = TeamXX.Player()
    pool = player.usable_budget
    spent = 0.0
    for played in range(150):
        alloc = player.plan_budget(pool, played)
        pool -= alloc
        spent += alloc
    print('allocator: 150 plies (75 per side) spend %.2f s of %.2f s usable; '
          'referee margin %.2f s' % (spent, player.usable_budget,
                                     player.total_budget - spent))


if __name__ == '__main__':
    if 'bench' in sys.argv or len(sys.argv) == 1:
        _benchmark()
    else:
        unittest.main()
