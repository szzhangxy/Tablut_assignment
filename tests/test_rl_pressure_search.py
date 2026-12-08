import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
VERSION = ROOT / 'bots' / 'versions' / 'zdh-rl-v3-pressure' / 'TeamXX.py'


def load_export():
    spec = importlib.util.spec_from_file_location('rl_pressure_test_bot', VERSION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def squares(move):
    return tuple(row * 9 + col for row, col in move)


class PressureSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = load_export()

    def setUp(self):
        with patch.object(self.bot, '_np', None):
            self.player = self.bot.Player()

    def test_pressure_bounds_and_continuity(self):
        player = self.player
        reserve = player.TAIL_RESERVE
        plan_pool = player.usable_budget - reserve
        for pool in (0.0, 0.001, 3.0, 6.99, 7.0, 7.0001, 12.0, 26.0, 56.0):
            for value in (-1.0, -0.5, 0.0, 0.5, 1.0):
                for count in (1, 10, 12, 80):
                    for played in (0, 3, 4, 15, 16, 30, 45):
                        pressure = player._pressure(pool, played, count, value)
                        self.assertTrue(all(math.isfinite(x) for x in pressure.values()))
                        self.assertLessEqual(0.45, pressure['scale'])
                        self.assertLessEqual(pressure['scale'], 1.80)
                        self.assertLessEqual(4, pressure['target_max_depth'])
                        self.assertLessEqual(pressure['target_max_depth'], 8)
                        self.assertLessEqual(min(12, count), pressure['beam_k'])
                        self.assertLessEqual(pressure['beam_k'], count)
                        alloc = pressure['adjusted_alloc']
                        if pool > reserve:
                            self.assertLessEqual(alloc, (pool - reserve) * player.MAX_POOL_SHARE)
                            self.assertLessEqual(alloc, player.MAX_MOVE_BUDGET * 1.25)
                            if played < player.OPENING_MOVES:
                                self.assertLessEqual(alloc, player.OPENING_CAP)
                        else:
                            self.assertEqual(alloc, min(pool, player.min_search_budget))

        pivot = reserve + plan_pool * 0.35
        below = player._pressure(pivot - 0.00001, 0, 80, -0.00001)
        above = player._pressure(pivot + 0.00001, 0, 80, 0.00001)
        self.assertAlmostEqual(below['f_time'], above['f_time'], delta=1e-5)
        self.assertAlmostEqual(below['f_sit'], above['f_sit'], delta=1e-5)
        self.assertAlmostEqual(below['scale'], above['scale'], delta=1e-5)
        self.assertEqual(player._pressure(56.0, 0, 80, -1.0)['beam_k'], 80)
        self.assertLess(player._pressure(56.0, 0, 80, 1.0)['beam_k'], 80)

    def test_initial_order_and_depth_floor_use_hard_deadline(self):
        bot = self.bot
        engine = bot.Engine()
        roots = engine.gen_moves(True)[:3][::-1]
        search = bot.AlphaBetaSearch(engine, 20.0)
        seen = []
        keys = []
        for move in roots:
            engine.make(move)
            keys.append(engine.key(False))
            engine.unmake()

        def score(depth, alpha, beta, side, ply):
            key = engine.key(side)
            seen.append(key)
            return -keys.index(key)

        with patch.object(bot, 'perf_counter', return_value=10.0), \
                patch.object(search, '_negamax', side_effect=score), \
                patch.object(search, '_next_depth_deadline', return_value=None) as next_depth:
            best, _, depth, scored = search.run(True, {bot.START_KEY_ATTACKER}, 8,
                                                5.0, 20.0, roots, min_depth=3)
        self.assertEqual(depth, 3)
        next_depth.assert_called_once_with(10.0)
        self.assertEqual(search.stop_reason, 'soft_timeout')
        self.assertEqual(seen[:3], keys)
        self.assertEqual(seen[3:6], keys[::-1])
        self.assertEqual(best, roots[-1])
        self.assertEqual({move for _, move, _, _ in scored}, set(roots))
        self.assertEqual(search.context, bot._context_digest(search.path))
        self.assertEqual(bytes(engine.board), bot.START_CODES)

        with patch.object(bot, 'perf_counter', return_value=20.0):
            _, _, depth, _ = bot.AlphaBetaSearch(engine, 20.0).run(
                True, set(), 8, 5.0, 20.0, roots, min_depth=3)
        self.assertEqual(depth, 0)

        mate_search = bot.AlphaBetaSearch(engine, 20.0)
        with patch.object(bot, 'perf_counter', return_value=10.0), \
                patch.object(mate_search, '_negamax', return_value=-(bot.MATE - 1)):
            _, _, depth, _ = mate_search.run(True, set(), 8, 5.0, 20.0, roots, min_depth=3)
        self.assertEqual(depth, 3)
        self.assertEqual(mate_search.stop_reason, 'mate_found')

    def test_tactical_beam_retains_tt_captures_and_king_moves_in_policy_order(self):
        bot = self.bot
        codes = bytearray(81)
        codes[40], codes[58], codes[11], codes[30] = bot.KING, bot.DEFENDER, bot.ATTACKER, bot.ATTACKER
        codes[23], codes[46], codes[32] = bot.ATTACKER, bot.ATTACKER, bot.DEFENDER
        engine = bot.Engine(codes)
        for side in (True, False):
            with self.subTest(side=side):
                ranked = engine.gen_moves(side)[::-1]
                hint = ranked[-1]
                self.player._tt.store(engine.key(side), bot._context_digest(self.player._history[side]),
                                      2, bot.TT_EXACT, 0, hint)
                roots = self.player._root_moves(engine, side, ranked, 1)
                self.assertEqual(roots, [move for move in ranked if move in roots])
                self.assertEqual(roots[0], ranked[0])
                self.assertIn(hint, roots)
                captures = 0
                king_moves = 0
                for move in ranked:
                    engine.make(move)
                    if engine.a_count + engine.d_count + engine.k_count < 7:
                        captures += 1
                        self.assertIn(move, roots)
                    engine.unmake()
                    if move[1] in bot.NEIGH[engine.king_sq] or (
                            move[0] == engine.king_sq and bot.EDGE_DIST[move[1]] <= 1):
                        king_moves += 1
                        self.assertIn(move, roots)
                self.assertGreater(captures + king_moves, 0)
                self.assertEqual(bytes(engine.board), bytes(codes))

    def test_no_numpy_public_play_and_new_game_reset(self):
        bot, player = self.bot, self.player
        engine = bot.Engine()
        opening = []
        for ply in range(8):
            side = ply % 2 == 0
            move = engine.gen_moves(side)[ply]
            engine.make(move)
            opening.append([list(divmod(sq, 9)) for sq in move])
        player.load_opening_history({'moves': opening})
        player.set_seed(123)
        self.assertEqual(player._opening_plies, len(opening))
        self.assertEqual(len(player._history[False]), len(opening) + 1)
        player._spent[True] = player.usable_budget - 6.0
        root_key = engine.key(True)
        move = squares(player.play_attacker(bot.encode_board(engine.board)))
        self.assertIn(move, engine.gen_moves(True))
        engine.make(move)
        self.assertIn(root_key, player._history[True])
        self.assertIn(engine.key(False), player._history[True])
        self.assertEqual(player._last_board, bytes(engine.board))
        decision = player.decisions[-1]
        self.assertEqual(decision['rl_pressure']['scale'], 1.0)
        self.assertEqual(decision['rl_pressure']['adjusted_alloc'], player.min_search_budget)
        self.assertEqual(decision['time_control']['min_depth'], 3)
        self.assertEqual(decision['fallback_reason'], 'policy_unavailable')
        self.assertNotIn('exception', decision)

        resets = player._resets
        # Use the public path but keep the fresh game's search short.
        with patch.object(player, 'plan_budget', return_value=0.008):
            player.play_attacker(bot.START_ROWS)
        self.assertEqual(player._resets, resets + 1)
        self.assertEqual(player._moves, {True: 1, False: 0})
        self.assertEqual(player._spent[False], 0.0)
        self.assertLess(player._spent[True], 1.0)
        self.assertEqual(player._opening_plies, 0)
        self.assertNotIn(root_key, player._history[True])

    def test_single_forward_and_opening_boards_interface(self):
        bot, player = self.bot, self.player
        engine = bot.Engine()
        engine.make(engine.gen_moves(True)[0])
        rows = bot.encode_board(engine.board)
        self.assertEqual(player.load_opening_history([bot.START_ROWS, rows], False), 2)
        self.assertEqual(player._last_board, bytes(engine.board))
        self.assertIn(engine.key(False), player._history[False])

        calls = []

        def forward(planes):
            calls.append(planes)
            return list(range(2592)), 0.3

        player.policy = SimpleNamespace(forward=forward)
        with patch.object(bot, '_rl_planes', return_value='opening planes') as planes, \
                patch.object(player, 'plan_budget', return_value=0.13):
            move = squares(player.play_defender(rows))
        self.assertIn(move, engine.gen_moves(False))
        self.assertEqual(calls, ['opening planes'])
        self.assertEqual(planes.call_args.args[1:], (False, 1))
        decision = player.decisions[-1]
        self.assertEqual(decision['rl_pressure']['nn_value'], 0.3)
        self.assertEqual(decision['rl_pressure']['win_prob'], 0.65)
        self.assertIn('completed_depth', decision)
        self.assertNotIn('exception', decision)

    def test_immediate_win_skips_inference_and_is_recorded(self):
        bot, player = self.bot, self.player
        codes = bytearray(81)
        codes[40], codes[13], codes[30], codes[32] = bot.CASTLE, bot.KING, bot.ATTACKER, bot.ATTACKER
        engine = bot.Engine(codes)
        with patch.object(bot, '_rl_planes', side_effect=AssertionError('unexpected inference')):
            player.policy = object()
            move = squares(player.play_defender(bot.encode_board(codes)))
        self.assertIn(move, engine.gen_moves(False))
        engine.make(move)
        self.assertEqual(engine.quick_result(), 'D')
        decision = player.decisions[-1]
        self.assertEqual(decision['stop_reason'], 'immediate_win')
        self.assertIsNone(decision['rl_pressure']['nn_value'])
        self.assertEqual(player._last_board, bytes(engine.board))


if __name__ == '__main__':
    unittest.main()
