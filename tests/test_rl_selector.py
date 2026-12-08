"""Tests for the search-score guard and selector exploration."""

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('numpy'),
                     'requires torch and numpy')
class SearchSelectorTests(unittest.TestCase):
    def test_score_window_and_search_prior(self):
        import numpy as np
        import torch
        from tools.rl import export_bot
        from tools.rl.model import SearchMoveSelector
        from tools.rl.train_search_selector import training_distribution

        meta = dict(version_id='test-selector', weights_name='test.npz',
                    weights_sha='test', ckpt='test.pt', iteration=0, games=0)
        source = export_bot.DEFAULT_SRC.read_text(encoding='utf-8')
        namespace = {'__name__': 'test_selector_export'}
        exec(export_bot.assemble(source, meta, 'nn+pvs', 0, 3), namespace)
        scored = [(500, (0, 1), 'EXACT', 3), (400, (0, 2), 'UPPER', 3),
                  (399, (0, 3), 'UPPER', 3),
                  (-namespace['MATE_BOUND'], (0, 4), 'UPPER', 3)]
        eligible, features = namespace['_selector_features'](
            scored, [0.] * 2592, 0., 500, {'time_ratio': 1., 'scale': 1.})
        self.assertEqual(eligible, scored[:2])
        self.assertEqual(features.shape, (2, 201))
        trunk = torch.arange(64 * 81, dtype=torch.float32).reshape(64, 9, 9).numpy()
        _, with_trunk = namespace['_selector_features'](
            scored, [0.] * 2592, 0., 500,
            {'time_ratio': 1., 'scale': 1.}, trunk)
        expected_global = np.broadcast_to(trunk.mean(axis=(1, 2)), (2, 64))
        np.testing.assert_allclose(with_trunk[:, 9:73], expected_global)
        np.testing.assert_array_equal(with_trunk[0, 73:137], trunk[:, 0, 0])
        np.testing.assert_array_equal(with_trunk[0, 137:], trunk[:, 0, 1])
        np.testing.assert_array_equal(with_trunk[1, 137:], trunk[:, 0, 2])
        logits = SearchMoveSelector()(torch.from_numpy(features))
        self.assertEqual(int(logits.argmax()), 0)
        self.assertGreaterEqual(float(training_distribution(logits).probs[0].detach()), 0.45)

    def test_trunk_features_and_forward_compatibility(self):
        import torch
        from tools.rl.model import (SELECTOR_FEATURE_DIM, TablutNet,
                                    extract_candidate_trunk_features)

        torch.manual_seed(4)
        net = TablutNet().eval()
        positions = torch.randn(2, 16, 9, 9)
        with torch.no_grad():
            logits, value = net(positions)
            trunk_logits, trunk_value, trunk = net.forward_with_trunk(positions)
        self.assertEqual(tuple(trunk.shape), (2, 64, 9, 9))
        torch.testing.assert_close(logits, trunk_logits, rtol=0, atol=0)
        torch.testing.assert_close(value, trunk_value, rtol=0, atol=0)
        moves = [(0, 10), (12, 24)]
        actual = extract_candidate_trunk_features(trunk[0], moves)
        self.assertEqual(tuple(actual.shape), (2, 192))
        for index, (src, tgt) in enumerate(moves):
            torch.testing.assert_close(actual[index, :64], trunk[0].mean((1, 2)))
            torch.testing.assert_close(actual[index, 64:128], trunk[0, :, src // 9, src % 9])
            torch.testing.assert_close(actual[index, 128:], trunk[0, :, tgt // 9, tgt % 9])
        self.assertEqual(SELECTOR_FEATURE_DIM, 201)
