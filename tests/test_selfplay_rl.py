"""Regression checks for reward handling and the standalone RL evaluation."""

import math
import unittest
from unittest.mock import patch

from tools.ml import train_selfplay as rl


class SelfPlayValueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = rl.BASELINE.read_text(encoding="utf-8")
        cls.opening = rl.openings.load_openings(rl.EVALUATION_BOOK)["openings"][0]

    def test_zero_weights_preserve_baseline_evaluation(self):
        rl.prepare_rollout(self.source, rl.render_bot(self.source))
        base = rl.engine_for(rl.BASE, self.opening["final_board"])
        learner = rl.engine_for(rl.LEARNED, self.opening["final_board"])
        self.assertEqual(base.evaluate(), learner.evaluate())

    def test_deployed_correction_matches_training_features(self):
        weights = {"weights": [0.2] * 11, "bias": -0.4}
        rl.prepare_rollout(self.source, rl.render_bot(self.source, weights, 220))
        base = rl.engine_for(rl.BASE, self.opening["final_board"])
        learner = rl.engine_for(rl.LEARNED, self.opening["final_board"])
        features = learner.evaluate(training_features=True)
        logit = weights["bias"] + sum(w * f for w, f in zip(weights["weights"], features))
        self.assertEqual(len(features), len(weights["weights"]))
        self.assertEqual(learner.evaluate(), base.evaluate() + int(220 * math.tanh(logit / 2)))

    def test_ply_cap_does_not_label_a_game_as_a_draw(self):
        rl.prepare_rollout(self.source, rl.render_bot(self.source))
        _, samples, reward, outcome, plies = rl.play_episode((self.opening, 1, 1, 1, None))
        self.assertEqual((samples, reward, outcome, plies), ([], None, "truncated", 1))

    def test_history_records_the_side_to_move_at_the_search_root(self):
        rl.prepare_rollout(self.source, rl.render_bot(self.source))
        observed = []

        def record(_module, engine, side, visited, _depth, _rng, _explore):
            observed.append((engine.key(side), engine.key(not side), set(visited)))
            return engine.gen_moves(side)[0]

        with patch.object(rl, "rollout_move", side_effect=record):
            rl.play_episode((self.opening, 1, 1, 2, None))

        self.assertEqual(len(observed), 2)
        first_root, wrong_side, first_history = observed[0]
        next_root, _, next_history = observed[1]
        self.assertNotIn(first_root, first_history)
        self.assertEqual(next_history, first_history | {first_root})
        self.assertNotIn(wrong_side, next_history)
        self.assertNotIn(next_root, next_history)

    def test_gate_scores_from_the_learner_side(self):
        opening = self.opening
        tasks = [(opening, 1, 2, 30, True), (opening, 1, 2, 30, False)]
        episodes = [("key", [], -1.0, "D", 20), ("key", [], 0.0, "repetition", 25)]
        self.assertEqual(rl.gate_score(episodes, tasks), (0.75, 2))


if __name__ == "__main__":
    unittest.main()
