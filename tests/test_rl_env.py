"""Invariants of the RL sandbox: action space, D4 symmetry, observation planes.

The referee cross-check (``tools/rl/check_referee.py``) is the expensive gate and
is not part of the unit suite because it needs 2000 games; what is checked here
are the structural facts that the training code silently depends on.

The module needs NumPy, which the course Python 3.12 environment does not
provide, so it skips itself there instead of failing discovery.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import numpy as np
    HAVE_NUMPY = True
except Exception:                                        # pragma: no cover
    HAVE_NUMPY = False


@unittest.skipUnless(HAVE_NUMPY, 'numpy is required for the RL sandbox tests')
class ActionSpaceTest(unittest.TestCase):
    def setUp(self):
        from tools.rl import env
        self.env_mod = env

    def test_action_indices_round_trip(self):
        env = self.env_mod
        self.assertEqual(env.ACTION_N, 81 * 4 * 8)
        self.assertEqual(env.N_REAL_ACTIONS, 1296)
        for a in range(env.ACTION_N):
            sr, t = env.action_to_move(a)
            if sr < 0 or t < 0:
                self.assertEqual(env.PAIR_TO_ACT.max() >= 0, True)
                continue
            self.assertEqual(env.move_to_action(sr, t), a)
            dr, dc = t // 9 - sr // 9, t % 9 - sr % 9
            self.assertTrue((dr == 0) != (dc == 0), 'action must be orthogonal')

    def test_legal_mask_matches_engine(self):
        env = self.env_mod
        batch = env.BatchEnv(2)
        mask = batch.legal_mask()
        engine = batch.engines[0]
        expected = set()
        for sr, t in engine.gen_moves(True):
            expected.add(env.move_to_action(sr, t))
        got = set(int(a) for a in np.flatnonzero(mask[0]))
        self.assertEqual(got, expected)
        self.assertEqual(len(got), 80)          # the standard starting position

    def test_padding_actions_are_never_legal(self):
        env = self.env_mod
        batch = env.BatchEnv(1)
        mask = batch.legal_mask()[0]
        for a in np.flatnonzero(mask):
            sr, t = env.action_to_move(int(a))
            self.assertGreaterEqual(sr, 0)
            self.assertGreaterEqual(t, 0)


@unittest.skipUnless(HAVE_NUMPY, 'numpy is required for the RL sandbox tests')
class SymmetryTest(unittest.TestCase):
    def test_action_permutations_are_bijections(self):
        from tools.rl import symmetry as S
        from tools.rl.env import ACTION_N
        for t in range(S.N_SYMMETRIES):
            perm = S.ACT_PERM[t]
            self.assertEqual(len(set(perm.tolist())), ACTION_N)
            self.assertTrue((S.ACT_PERM_INV[t][perm] == np.arange(ACTION_N)).all())

    def test_square_permutations_preserve_edges(self):
        from tools.rl import symmetry as S, rules
        for t in range(S.N_SYMMETRIES):
            for sq in range(81):
                self.assertEqual(rules.EDGE[S.SQ_PERM[t][sq]], rules.EDGE[sq])

    def test_planes_and_mask_transform_together(self):
        from tools.rl import env as E, symmetry as S
        batch = E.BatchEnv(1)
        planes = batch.observe()
        mask = batch.legal_mask()
        for t in range(S.N_SYMMETRIES):
            moved = S.permute_planes(planes, t)
            mmask = S.permute_vec(mask, t)
            self.assertEqual(int(mmask.sum()), int(mask.sum()))
            # the pawn planes must keep the same number of stones
            self.assertAlmostEqual(float(moved[0, 0].sum()), float(planes[0, 0].sum()))

    def test_brute_force_symmetry_of_legal_moves(self):
        from tools.rl import symmetry as S
        self.assertGreater(S.selftest(trials=4), 0)


@unittest.skipUnless(HAVE_NUMPY, 'numpy is required for the RL sandbox tests')
class ObservationTest(unittest.TestCase):
    def test_plane_layout(self):
        from tools.rl import env as E, rules
        batch = E.BatchEnv(1)
        planes = batch.observe()[0]
        self.assertEqual(planes.shape, (16, 9, 9))
        self.assertEqual(float(planes[E.P_A].sum()), 16.0)
        self.assertEqual(float(planes[E.P_D].sum()), 8.0)
        self.assertEqual(float(planes[E.P_K].sum()), 1.0)
        self.assertEqual(float(planes[E.P_CASTLE].sum()), 1.0)
        self.assertEqual(planes[E.P_SIDE].min(), 1.0)          # attacker to move
        self.assertAlmostEqual(float(planes[E.P_PIECES, 0, 0]), 24.0 / 24.0)
        self.assertEqual(float(planes[E.P_PLY].max()), 0.0)
        for k in range(E.P_PROFILE, 16):
            self.assertEqual(float(planes[k].max()), 0.0, 'planes 12..15 are zero in stages 1-2')

    def test_terminal_reward_signs(self):
        from tools.rl import env as E, rules
        # king one step from the rim: the defender's move ends the game.
        # (4, 0) starts as an attacker, so it has to be cleared first - otherwise
        # the move is not legal at all.
        codes = bytearray(rules.START_CODES)
        codes[rules.CENTER] = rules.EMPTY
        codes[37] = rules.KING                     # (4, 1)
        codes[36] = rules.EMPTY                    # (4, 0)
        batch = E.BatchEnv(1)
        batch.reset(codes=bytes(codes), attacker_to_move=False)
        target = E.move_to_action(37, 36)      # (4, 1) -> (4, 0), an edge square
        self.assertGreaterEqual(target, 0)
        reward, done = batch.step([target])
        self.assertTrue(bool(done[0]))
        self.assertEqual(batch.result[0], rules.WIN_DEFENDER)
        self.assertAlmostEqual(float(reward[0]), 1.0, places=5)

    def test_attacker_win_reward_is_from_the_mover(self):
        from tools.rl import env as E, rules
        # attacker one capture away from taking the king
        codes = bytearray(rules.START_CODES)
        codes[37] = rules.KING                     # (4, 1)
        codes[40] = rules.EMPTY
        codes[36] = rules.ATTACKER                 # (4, 0) left of the king
        codes[38] = rules.ATTACKER                 # (4, 2) right of the king
        codes[28] = rules.EMPTY                    # (3, 1) empty so the third attacker can close
        codes[28] = rules.ATTACKER
        batch = E.BatchEnv(1)
        batch.reset(codes=bytes(codes), attacker_to_move=True)
        # find a legal attacker move that captures the king (squeeze from above)
        mask = batch.legal_mask()[0]
        found = None
        for a in np.flatnonzero(mask):
            engine = batch.engines[0]
            sr, t = E.action_to_move(int(a))
            engine.make((sr, t))
            res = engine.quick_result()
            engine.unmake()
            if res == rules.WIN_ATTACKER:
                found = int(a)
                break
        self.assertIsNotNone(found, 'expected a king capture in this position')
        reward, done = batch.step([found])
        self.assertTrue(bool(done[0]))
        self.assertAlmostEqual(float(reward[0]), 1.0, places=5)


@unittest.skipUnless(HAVE_NUMPY, 'numpy is required for the RL sandbox tests')
class PolicyHeadLayoutTest(unittest.TestCase):
    """The exported NumPy forward pass assumes logits[sq * 32 + channel]."""

    def test_flatten_is_position_major(self):
        import torch
        from tools.rl.env import ACTION_N
        from tools.rl.model import TablutNet

        net = TablutNet()
        # make the head a pass-through so channel c of the trunk shows up as
        # action c at that square
        with torch.no_grad():
            net.pol1.weight.zero_()
            net.pol1.bias.zero_()
            for c in range(32):
                net.pol1.weight[c, c, 0, 0] = 1.0
            net.pol2.weight.zero_()
            net.pol2.bias.zero_()
            for c in range(32):
                net.pol2.weight[c, c, 0, 0] = 1.0

        x = torch.zeros(1, 16, 9, 9)
        h_in = torch.randn(1, 64, 9, 9)          # the trunk emits 64 channels
        net.trunk = lambda t: h_in               # feed the trunk output directly
        logits, _v = net(x)
        self.assertEqual(logits.shape, (1, ACTION_N))
        expected = torch.nn.functional.silu(h_in)      # pol1 is followed by SiLU
        for sq in (0, 40, 80):
            for c in (0, 7, 31):
                self.assertAlmostEqual(float(logits[0, sq * 32 + c]),
                                       float(expected[0, c].reshape(-1)[sq]), places=5)


if __name__ == '__main__':
    unittest.main()
