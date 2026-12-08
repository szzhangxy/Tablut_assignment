"""Regression checks for the referee gate and PPO rollout/update contract."""

import contextlib
import importlib.util
import io
import unittest
from argparse import ArgumentParser


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'requires numpy')
class RefereeRegression(unittest.TestCase):
    def test_no_move_takes_precedence_over_repetition(self):
        from tools.rl import rules
        from tools.rl.check_referee import referee_class, _referee_reason
        from tools.rl.env import BatchEnv, move_to_action

        # Two attackers are boxed in at the corner by defenders.
        board = [list(row) for row in (
            'AAD......', 'DD.......', '.........', '.........',
            '....K....', '.........', '.........', '.........', '....D....',
        )]
        ref = referee_class()()
        ref.board = board
        env = BatchEnv(1)
        env.reset(codes=rules.decode_board(board), attacker_to_move=False)
        move = (76, 67)
        self.assertTrue(ref.make_move(False, [[8, 4], [7, 4]]))
        ref.past_positions = [ref.compute_zobrist_hash(True)]
        engine = env.engines[0]
        engine.make(move)
        env.hist_set[0].add(engine.key(True))
        engine.unmake()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertTrue(ref.check_if_game_over(True))
        reward, done = env.step([move_to_action(*move)])
        self.assertTrue(env.done[0])
        self.assertEqual(env.result[0], rules.DRAW)
        self.assertEqual(_referee_reason(ref, output.getvalue()), 'no-move')
        self.assertEqual(env.end_reason[0], 'no-move')
        self.assertEqual(env.ply[0], ref.rounds_played)
        # a draw has to pay exactly nothing: the value head is negamax-style, so
        # any non-zero draw payoff is +x for one side and -x for the other, and
        # which side is which depends only on move parity
        self.assertEqual(float(reward[0]), 0.0)


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'requires numpy')
class EnvContract(unittest.TestCase):
    def test_step_rejects_a_move_the_mask_forbids(self):
        from tools.rl.env import BatchEnv, move_to_action

        env = BatchEnv(1)
        # attacker tries to slide a defender: legal geometry, wrong side
        with self.assertRaises(ValueError):
            env.step([move_to_action(22, 21)])
        self.assertEqual(env.ply[0], 0)

    def test_step_rejects_a_move_through_a_blocker(self):
        from tools.rl.env import BatchEnv, move_to_action

        env = BatchEnv(1)
        # (4,0) is an attacker, (4,2) a defender: the ray is blocked
        with self.assertRaises(ValueError):
            env.step([move_to_action(36, 38)])
        self.assertEqual(env.ply[0], 0)


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'requires numpy')
class EvalContract(unittest.TestCase):
    def test_truncation_is_not_scored_as_a_draw(self):
        import numpy as np
        from tools.rl import eval_gate
        from tools.rl.env import BatchEnv

        env = BatchEnv(1, max_plies=3)

        def act(_side):
            return int(np.flatnonzero(env.legal_mask()[0])[0])

        row = eval_gate.play(env, True, act, act, [], max_plies=3)
        self.assertEqual(row['result'], 'truncated')
        self.assertIsNone(eval_gate.score_of(row['result'], True))


@unittest.skipUnless(all(importlib.util.find_spec(p) for p in ('numpy', 'torch')),
                     'requires numpy and torch')
class PPORegression(unittest.TestCase):
    def test_rollout_end_bootstrap_sign(self):
        import torch
        from tools.rl.train_ppo import PPOTrainer, Rollout, add_common_args

        cfg = add_common_args(ArgumentParser()).parse_args(['--device', 'cpu', '--envs', '4'])
        trainer = PPOTrainer(cfg)
        buf = Rollout(1, 4, trainer.device)
        buf.is_att[0] = torch.tensor([True, False, True, False])
        buf.done[0, 2:] = True
        buf.trunc[0, 2] = True
        buf.boot[0, 2] = 0.5
        buf.reward[0, 3] = 1.0
        trainer._gae(buf, torch.full((4,), 0.5))
        expected = torch.tensor([-.5 * cfg.gamma] * 3 + [1.0])
        torch.testing.assert_close((buf.ret * buf.sgn)[0], expected)

    def test_sampling_and_update_use_same_frame(self):
        import torch
        from tools.rl.train_ppo import PPOTrainer, add_common_args

        for flags in ([], ['--d4']):
            with self.subTest(flags=flags):
                cfg = add_common_args(ArgumentParser()).parse_args(
                    ['--device', 'cpu', '--envs', '8', '--rollout', '8',
                     '--lr', '0', '--epochs', '1', '--minibatch', '64'] + flags)
                trainer = PPOTrainer(cfg)
                with torch.no_grad():
                    trainer.net.pol2.weight.normal_(0, 0.1)
                buf = trainer.collect()
                rows = buf.compressed()
                self.assertTrue(rows['mask'].gather(1, rows['action'][:, None]).all())
                with torch.no_grad():
                    logp, _, _ = trainer.net.evaluate_actions(
                        rows['obs'], rows['mask'], rows['action'])
                torch.testing.assert_close(logp, rows['logp'], atol=1e-5, rtol=1e-5)
                self.assertEqual(trainer.update(buf)['clipfrac'], 0.0)

    def test_resume_starts_after_the_last_completed_iteration(self):
        import pathlib
        import tempfile
        from unittest.mock import mock_open, patch
        from tools.rl.train_ppo import PPOTrainer, add_common_args

        args = add_common_args(ArgumentParser()).parse_args(
            ['--device', 'cpu', '--envs', '1', '--iters', '10'])
        trainer = PPOTrainer(args)
        payload = {'model': trainer.net.state_dict(), 'iteration': 8,
                   'games_finished': 0, 'total_half_moves': 0}
        with patch('tools.rl.train_ppo.torch.load', return_value=payload):
            trainer.load('mock checkpoint')

        seen = []

        def record(buf):
            seen.append(trainer.iteration)
            return dict(policy=0.0, value=0.0, entropy=0.0, clipfrac=0.0, lr=0.0)

        with tempfile.TemporaryDirectory() as tmp, \
                patch('tools.rl.train_ppo.paths.OUT_ROOT', pathlib.Path(tmp)), \
                patch('builtins.open', mock_open()), \
                patch.object(trainer, 'collect', return_value=None), \
                patch.object(trainer, 'save'), \
                patch.object(trainer, 'update', side_effect=record), \
                contextlib.redirect_stdout(io.StringIO()):
            trainer.train()
        self.assertEqual(seen, [9])
