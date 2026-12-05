"""Course-rule tactical regression for the V4 release candidate."""

import unittest

from test_tablut_engine import (
    RefereeOracle,
    board_from,
    referee_line,
    to_sq,
)
from test_v4_openings import ROOT, V4, load_module

STAGE2 = load_module(ROOT / "bots/versions/zdh-v4-order-time/TeamXX.py", "v4_tactics_stage2")
STAGE3 = load_module(ROOT / "bots/versions/zdh-v4-phase/TeamXX.py", "v4_tactics_stage3")


class V4TacticsTests(unittest.TestCase):
    def assert_winning_move(self, pieces, attacker, expected):
        rows = board_from(pieces)
        referee = RefereeOracle()
        for version in (V4, STAGE2, STAGE3):
            with self.subTest(version=version.VERSION_ID):
                player = version.Player()
                play = player.play_attacker if attacker else player.play_defender
                chosen = to_sq(play(rows))
                self.assertEqual(chosen, expected)
                legal, after = referee.try_move(rows, attacker, chosen)
                self.assertTrue(legal)
                winner, over = referee.game_over(after, not attacker)
                self.assertTrue(over)
                self.assertEqual(winner, "A" if attacker else "D")

    def test_attacker_takes_king_on_castle(self):
        self.assert_winning_move(
            [(4, 4, "K"), (3, 4, "A"), (5, 4, "A"), (4, 3, "A"), (0, 5, "A")],
            True, (5, 41),
        )

    def test_attacker_takes_king_next_to_castle(self):
        self.assert_winning_move(
            [(4, 3, "K"), (4, 4, "X"), (3, 3, "A"), (5, 3, "A"), (0, 2, "A")],
            True, (2, 38),
        )

    def test_defender_escapes_on_a_non_corner_edge(self):
        self.assert_winning_move(
            [(1, 4, "K"), (2, 4, "D"), (1, 3, "D"), (1, 5, "D"), (0, 0, "A"), (8, 8, "A")],
            False, (13, 4),
        )

    def test_only_block_prevents_escape_with_a_one_ply_search(self):
        rows = board_from(
            [(1, 4, "K"), (2, 4, "D"), (1, 3, "D"), (1, 5, "D"), (0, 0, "A"), (8, 8, "A")]
        )
        for version in (V4, STAGE2, STAGE3):
            with self.subTest(version=version.VERSION_ID):
                player = version.Player(total_budget=5.0, max_depth=1)
                self.assertEqual(to_sq(player.play_attacker(rows)), (0, 4))

    def test_repetition_is_drawn_in_the_referee_and_search(self):
        rows = board_from([(4, 4, "K"), (0, 0, "A"), (0, 2, "A")])
        moves = [
            (True, (2, 3)),
            (False, (40, 31)),
            (True, (3, 2)),
            (False, (31, 32)),
            (True, (2, 3)),
            (False, (32, 31)),
        ]
        self.assertEqual(referee_line(rows, moves), (None, 6))
        for version in (V4, STAGE2, STAGE3):
            with self.subTest(version=version.VERSION_ID):
                engine = version.Engine(version.decode_board(rows))
                history = {engine.key(True)}
                for attacker, move in moves[:-1]:
                    engine.make(move)
                    history.add(engine.key(not attacker))
                engine.make(moves[-1][1])
                self.assertIn(engine.key(True), history)
                search = version.AlphaBetaSearch(engine, version.perf_counter() + 1.0)
                search.path = history
                self.assertEqual(search._negamax(2, -version.INF, version.INF, True, 0), 0)


if __name__ == "__main__":
    unittest.main()
