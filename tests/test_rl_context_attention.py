"""Spatial context, action attention and standalone export parity."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tools.rl import export_bot, rules, symmetry, train_ppo
from tools.rl.context import BoardContext
from tools.rl.env import BatchEnv, move_to_action
from tools.rl.model import SearchMoveSelector, TablutNet, attention_time


@pytest.mark.parametrize('event', ['moved', 'captured', 'capturer', 'adjacent'])
def test_ambush_events(event):
    context = BoardContext()
    context.ambush[1, 10] = 1.0
    context.ambush[0, 21 if event == 'adjacent' else 43] = 1.0
    captured = [(43, rules.DEFENDER)] if event in ('captured', 'capturer') else []
    context.update(True, 10, 12, captured)
    env = BatchEnv(1)
    env.contexts[0] = context
    env.attacker_to_move[0] = False
    planes = env.observe()[0].reshape(16, 81)
    if event == 'moved':
        assert planes[9, 10] == 0 and planes[9, 12] == 1.0
    elif event == 'captured':
        assert not planes[8:10, 43].any()
        assert planes[10, 43] == 1.0
    elif event == 'capturer':
        assert planes[9, 12] == 0.0
    else:
        assert planes[8, 21] == pytest.approx(0.30 * 0.92)
    assert planes[10, 10] == pytest.approx(0.4)
    assert planes[10, 12] == pytest.approx(0.8)
    assert not planes[12:16].any()


def test_repetition_and_d4_history():
    # Reverse two quiet moves to reach the original placement and turn.
    game = BatchEnv(1)
    rng = np.random.default_rng(4)
    engine = game.engines[0]
    for attacker in engine.gen_moves(True):
        engine.make(attacker)
        replies = engine.gen_moves(False)
        engine.unmake()
        if not replies:
            continue
        for defender in rng.permutation(replies):
            moves = [attacker, tuple(defender), attacker[::-1], tuple(defender[::-1])]
            trial = rules.Engine()
            for index, move in enumerate(moves):
                if not rules.v5.move_is_legal(trial, index % 2 == 0, move):
                    break
                trial.make(move)
            else:
                if trial.key(True) == rules.START_KEY_ATTACKER:
                    break
        else:
            continue
        break
    else:
        pytest.fail('no valid four-ply repetition found')

    for src, tgt in moves[:3]:
        game.step([move_to_action(src, tgt)])
    planes = game.observe()[0]
    assert np.flatnonzero(planes[11]).tolist() == [moves[-1][1]]
    for orientation, permutation in enumerate(symmetry.SQ_PERM):
        transformed = BatchEnv(1)
        transformed.reset(codes=np.frombuffer(rules.START_CODES, dtype=np.uint8)[
            symmetry.SQ_PERM_INV[orientation]])
        for src, tgt in moves[:3]:
            transformed.step([move_to_action(permutation[src], permutation[tgt])])
        np.testing.assert_array_equal(transformed.observe()[0],
                                      symmetry.permute_planes(planes, orientation))
    game.step([move_to_action(*moves[-1])])
    assert game.end_reason[0] == 'repetition'


def test_attention_d4():
    torch.manual_seed(13)
    att = TablutNet().att
    h = torch.rand(1, 64, 9, 9)
    obs = torch.rand(1, 16, 9, 9)
    obs[:, 7] = 0.33
    time = attention_time(obs)
    moves = np.asarray([(0, 1), (22, 40)])
    scores = att.spatial_scores(h.flatten(2).transpose(1, 2),
                                obs[:, 8:11].flatten(2).transpose(1, 2), time)
    candidates = att.candidate_features(h[0], obs[0], time[0], moves)
    for orientation, permutation in enumerate(symmetry.SQ_PERM):
        inverse = symmetry.SQ_PERM_INV[orientation]
        moved_h = h.flatten(2)[:, :, inverse].reshape_as(h)
        moved_obs = obs.flatten(2)[:, :, inverse].reshape_as(obs)
        moved_scores = att.spatial_scores(moved_h.flatten(2).transpose(1, 2),
                                          moved_obs[:, 8:11].flatten(2).transpose(1, 2), time)
        torch.testing.assert_close(moved_scores.softmax(-1), scores.softmax(-1)[:, inverse])
        moved_candidates = att.candidate_features(moved_h[0], moved_obs[0], time[0], permutation[moves])
        torch.testing.assert_close(moved_candidates, candidates)


def test_numpy_export_with_active_attention(tmp_path):
    torch.manual_seed(7)
    net, selector = TablutNet(), SearchMoveSelector()
    with torch.no_grad():
        net.att.gate.fill_(0.25)
        net.pol2.weight.normal_(std=0.05)
        selector.output.weight.normal_(std=0.05)
    meta = dict(version_id='test-context', weights_name=export_bot.WEIGHTS_NAME,
                weights_sha='test', ckpt='test.pt', iteration=0, games=0)
    source = export_bot.DEFAULT_SRC.read_text(encoding='utf-8')
    namespace = {'__name__': 'test_context_export', '__file__': str(tmp_path / 'TeamXX.py')}
    exec(export_bot.assemble(source, meta, 'nn+pvs', 0, 3), namespace)
    path = tmp_path / export_bot.WEIGHTS_NAME
    np.savez(path, **export_bot.numpy_weights(net.state_dict(), selector.state_dict()))
    export_bot.verify_policy(SimpleNamespace(**namespace), path, net.state_dict(),
                             positions=8, selector=selector)


def test_zero_planes_warm_start():
    checkpoint = Path(__file__).resolve().parents[2] / 'rl-work/joint-v3-4h/joint_ckpt.pt'
    if not checkpoint.is_file():
        pytest.skip('joint-v3-4h checkpoint is not checked into the repository')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['model']
    net = TablutNet().eval()
    trainer = SimpleNamespace(net=net, device='cpu', train=lambda: None)
    args = SimpleNamespace(lr_decay_iters=1, init=str(checkpoint), zero_planes='8-15', resume=None)
    cfg = SimpleNamespace(envs=1, rollout=1)
    with patch.object(train_ppo, 'PPOTrainer', return_value=trainer), \
            patch.object(train_ppo, 'build_cfg', return_value=cfg):
        assert train_ppo.run(args) == 0
    assert torch.count_nonzero(net.stem.weight[:, 8:]) == 0
    obs = torch.from_numpy(np.stack([sample[3] for sample in export_bot._sample_positions(4)]))
    assert torch.count_nonzero(obs[:, 8:12]) > 0
    base = obs.clone()
    base[:, 8:] = 0
    with torch.inference_mode():
        reference = TablutNet().eval()
        reference.load_state_dict(state, strict=False)
        h = reference.trunk(base)
        logits = reference.pol2(F.silu(reference.pol1(h))).permute(0, 2, 3, 1).reshape(len(obs), -1)
        value = reference.val3(F.silu(reference.val2(F.silu(reference.val1(h)).flatten(1))))
        actual_logits, actual_value = net(obs)
    torch.testing.assert_close(actual_logits, logits, rtol=0, atol=1e-5)
    torch.testing.assert_close(actual_value, value.tanh().squeeze(1), rtol=0, atol=1e-5)
