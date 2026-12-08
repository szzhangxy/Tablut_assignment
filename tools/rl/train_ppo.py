"""Stage 1: self-play PPO from scratch.

Algorithm (as specified in the plan):

* PPO-Clip, ``clip_eps = 0.2``
* GAE with ``gamma = 0.995`` and ``lam = 0.95``; because the value head is
  trained from the side to move, the bootstrap for the next state is
  **negated** (``V(s_{t+1})`` belongs to the opponent)
* optional D4: sample and update in the same randomly chosen frame
* opponent pool: self-play plus rule bots (``--p-rule``), optional archived
  snapshots (``--p-snapshot``, off by default) and stage-2 style nets
  (``--p-style``); self-play always takes whatever share is left
* reward: win +1, loss -1, draw 0 (see the comment in ``BatchEnv.step`` for why
  a draw cannot be given a non-zero payoff with a single negamax value head)

Network input layout and heads are in :mod:`tools.rl.model`.

Example
-------
    python -m tools.rl.train_ppo --iterations 2000 --envs 64 --rollout 64
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import paths, rules
from . import symmetry as S
from .env import ACTION_N, C_IN, BatchEnv
from .model import OpponentEncoder, TablutNet, count_parameters
from .opponents import make_bot
from .profile import FEATURE_DIM, style_features

# opponent kinds
OPP_SELF, OPP_SNAP, OPP_RULE, OPP_STYLE = 0, 1, 2, 3


def _style_reward(f0, f1, is_att, weights):
    """Stage-2 reward shaping, from the mover's point of view.

    ``weights`` is ``(capture, step, king_pressure, king_escape, draw)``.
    ``f`` columns are ``(king_edge_distance, attackers_around_king,
    attacker_count, defender_count)``; both the pressure and the escape terms
    flip sign with the moving side, so one weight vector describes a *style*
    rather than a role.
    """
    w_cap, w_step, w_king, w_edge, _w_draw = weights
    sign = np.where(is_att, 1.0, -1.0)
    caps = (f0[:, 2] - f1[:, 2]) + (f0[:, 3] - f1[:, 3])
    d_adj = f1[:, 1] - f0[:, 1]
    escape = f0[:, 0] - f1[:, 0]
    return w_cap * caps + w_step + sign * w_king * d_adj - sign * w_edge * escape


class Rollout(object):
    """Per-iteration storage shaped ``[T, B, ...]``."""

    def __init__(self, steps, envs, device):
        self.steps = steps
        self.envs = envs
        self.device = device
        self.obs = torch.zeros((steps, envs, C_IN, 9, 9), device=device)
        self.mask = torch.zeros((steps, envs, ACTION_N), dtype=torch.bool, device=device)
        self.action = torch.zeros((steps, envs), dtype=torch.long, device=device)
        self.logp = torch.zeros((steps, envs), device=device)
        self.value = torch.zeros((steps, envs), device=device)
        self.reward = torch.zeros((steps, envs), device=device)
        self.boot = torch.zeros((steps, envs), device=device)
        self.done = torch.zeros((steps, envs), dtype=torch.bool, device=device)
        self.trunc = torch.zeros((steps, envs), dtype=torch.bool, device=device)
        self.is_att = torch.zeros((steps, envs), dtype=torch.bool, device=device)
        self.record = torch.zeros((steps, envs), dtype=torch.bool, device=device)
        self.enc_logits = torch.zeros((steps, envs, FEATURE_DIM), device=device)
        self.label = torch.full((steps, envs), -1, dtype=torch.long, device=device)

    def compressed(self):
        """Flatten and keep recorded transitions only."""
        idx = self.record.view(-1)
        out = {
            'obs': self.obs.view(-1, C_IN, 9, 9)[idx],
            'mask': self.mask.view(-1, ACTION_N)[idx],
            'action': self.action.view(-1)[idx],
            'logp': self.logp.view(-1)[idx],
            'value': self.value.view(-1)[idx],
            'enc_logits': self.enc_logits.view(-1, FEATURE_DIM)[idx],
            'label': self.label.view(-1)[idx],
        }
        return out


class PPOTrainer(object):
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device(
            'cuda' if (cfg.device == 'auto' and torch.cuda.is_available()) else
            ('cpu' if cfg.device == 'auto' else cfg.device))
        torch.manual_seed(cfg.seed)
        rng = random.Random(cfg.seed + 1)
        self.rng = rng

        self.env = BatchEnv(cfg.envs, max_plies=cfg.max_plies,
                            use_hot_planes=cfg.hot_planes)
        self.env.set_shaping(cfg.shaping)
        self.style_weights = getattr(cfg, 'style_weights', None)

        self.net = TablutNet().to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)

        #: archived snapshots (CPU state dicts) and one live copy of each
        self.pool = []
        self.snap_nets = []
        self.iteration = 0
        self.games_finished = 0
        self.total_half_moves = 0
        self.history = []

        # stage-3 opponent profiling
        self.use_encoder = bool(getattr(cfg, 'use_encoder', 0))
        self.encoder = None
        self.enc_opt = None
        self.style_nets = []                # [(state_dict, style_label)]
        self.style_net = None
        if self.use_encoder:
            self.encoder = OpponentEncoder(FEATURE_DIM).to(self.device)
            self.enc_opt = torch.optim.Adam(self.encoder.parameters(), lr=cfg.lr, eps=1e-5)
            self.style_net = TablutNet().to(self.device)
            self.style_net.eval()
            for i, path in enumerate(getattr(cfg, 'style_ckpts', []) or []):
                payload = torch.load(path, map_location=self.device)
                state = payload['model'] if 'model' in payload else payload
                self.style_nets.append((state, i % 4))

        # per-env opponent assignment
        self.kind = np.zeros(cfg.envs, dtype=np.int8)
        self.opp_side = np.zeros(cfg.envs, dtype=bool)   # opponent plays attacker?
        self.style_idx = np.zeros(cfg.envs, dtype=np.int8)
        self.rule_idx = np.zeros(cfg.envs, dtype=np.int8)
        self.env_label = np.full(cfg.envs, -1, dtype=np.int8)
        #: which archived snapshot each game is bound to (OPP_SNAP only)
        self.snap_idx = np.zeros(cfg.envs, dtype=np.int8)
        #: (bot, weight) pairs; zero-weight opponents are dropped entirely
        raw = list(getattr(cfg, 'rule_weights', [0.0, 0.8, 0.2]))
        names = ['random', 'greedy1', 'soft-greedy1']
        pairs = [(make_bot(n), float(w)) for n, w in zip(names, raw) if float(w) > 0.0]
        # fixed-depth v5 search opponents, e.g. --search-opponents v5-depth1=0.10
        for spec in (getattr(cfg, 'search_opponents', None) or []):
            name, _, weight = str(spec).partition('=')
            name, weight = name.strip(), float(weight or 0.0)
            if weight <= 0.0:
                continue
            try:
                pairs.append((make_bot(name), weight))
            except KeyError:
                raise SystemExit('unknown search opponent %r (use v5-depth1 / v5-depth2)'
                                 % name)
        if not pairs:
            raise SystemExit('every opponent has zero weight')
        self.rule_bots = [b for b, _ in pairs]
        self.rule_weights = np.asarray([w for _, w in pairs], dtype=np.float64)
        self.rule_weights = self.rule_weights / self.rule_weights.sum()
        self._assign(np.arange(cfg.envs))

        # symmetry index tensors
        self._sq_inv = torch.as_tensor(S.SQ_PERM_INV, device=self.device)
        self._act_inv = torch.as_tensor(S.ACT_PERM_INV, device=self.device)

    # -- opponents ----------------------------------------------------
    def _p_rule(self):
        """Share of games against rule opponents, ramped over a curriculum."""
        cfg = self.cfg
        start = float(getattr(cfg, 'p_rule', 0.10))
        final = float(getattr(cfg, 'p_rule_final', start))
        ramp = int(getattr(cfg, 'p_rule_ramp', 0) or 0)
        if ramp <= 0 or final == start:
            return start
        frac = min(1.0, self.iteration / float(ramp))
        return start + (final - start) * frac

    def _assign(self, idx):
        """Re-roll the opponent for the listed envs (called on every reset).

        The shares partition the interval ``[0, 1)``: whatever share self-play
        does not get falls through to style / snapshot / rule in that order, so
        disabling one opponent (e.g. ``--p-snapshot 0``) hands its share to the
        remaining ones instead of silently turning everything into self-play.
        """
        cfg = self.cfg
        p_style = getattr(cfg, 'p_style', 0.0) if self.style_nets else 0.0
        p_rule = self._p_rule()
        p_snap = float(cfg.p_snapshot) if self.pool else 0.0
        p_self = max(0.0, 1.0 - p_rule - p_snap - p_style)
        for i in idx:
            self.env_label[i] = -1
            r = self.rng.random()
            if r < p_self:
                self.kind[i] = OPP_SELF
                self.opp_side[i] = self.rng.random() < 0.5
                continue
            if p_style and r < p_self + p_style:
                self.kind[i] = OPP_STYLE
                self.style_idx[i] = self.rng.randrange(len(self.style_nets))
                self.env_label[i] = self.style_nets[self.style_idx[i]][1]
            elif p_snap and r < p_self + p_style + p_snap:
                self.kind[i] = OPP_SNAP
                # bind the game to a specific archived snapshot, fixed for its
                # whole duration, so the pool is actually used
                self.snap_idx[i] = self.rng.randrange(len(self.snap_nets))
            else:
                self.kind[i] = OPP_RULE
                self.rule_idx[i] = int(np.searchsorted(
                    np.cumsum(self.rule_weights), self.rng.random()))
                self.rule_idx[i] = min(self.rule_idx[i], len(self.rule_bots) - 1)
            self.opp_side[i] = self.rng.random() < 0.5

    def _style_action(self, obs, mask, rows):
        """Sample from the stage-2 style nets, one group per distinct style."""
        out = torch.zeros(obs.shape[0], dtype=torch.long, device=self.device)
        labels = self.style_idx[rows]
        for lab in np.unique(labels):
            sel = np.flatnonzero(labels == lab)
            state, _label = self.style_nets[int(lab) % len(self.style_nets)]
            self.style_net.load_compatible_state_dict(state)
            with torch.no_grad():
                self.style_net.eval()
                act, _, _, _ = self.style_net.act(obs[sel], mask[sel])
            out[sel] = act
        return out

    def _snapshot_action(self, obs, mask, rows):
        """Sample moves for the snapshot opponents, one full-batch call per net.

        Every archived snapshot that has rows to move this step gets *one* call
        over the whole batch, and only the needed rows are kept.  Calling on the
        handful of rows instead costs ~8.4 ms (launch overhead); a full 256-row
        call costs ~2.3 ms, so this is both fewer calls and less wall time.
        """
        #: one entry per row in ``rows``, in the same order
        out = torch.zeros(len(rows), dtype=torch.long, device=self.device)
        labels = self.snap_idx[rows]
        for k in np.unique(labels):
            net = self.snap_nets[int(k)]
            with torch.no_grad():
                net.eval()
                act, _, _, _ = net.act(obs, mask)   # one call over the whole batch
            sel = np.flatnonzero(labels == k)
            out[sel] = act[rows[sel]]
        return out

    # -- collection ---------------------------------------------------
    @torch.no_grad()
    def _observe(self):
        features = posterior = None
        if self.encoder is not None:
            features = torch.from_numpy(style_features(self.env)).to(self.device)
            posterior = self.encoder.posterior(features).cpu().numpy()
        obs = torch.from_numpy(self.env.observe(profile=posterior)).to(self.device)
        return obs, features

    def collect(self):
        cfg = self.cfg
        T, B = cfg.rollout, cfg.envs
        buf = Rollout(T, B, self.device)
        self.net.eval()

        orientations = (torch.randint(S.N_SYMMETRIES, (B,), device=self.device)
                        if cfg.d4 else None)
        side_np = self.env.attacker_to_move.copy()
        games_this_round = 0
        #: live half-moves played per opponent kind, this iteration.  The shares
        #: in --p-rule name the odds for a *new* game; short games return their
        #: slot sooner, so the share of actual training steps differs.
        kind_steps = np.zeros(4, dtype=np.int64)
        for t in range(T):
            feat0 = self.env.features() if self.style_weights is not None else None
            canonical_obs, encoder_features = self._observe()
            canonical_mask = torch.from_numpy(self.env.legal_mask()).to(self.device)
            obs, mask = canonical_obs, canonical_mask
            if orientations is not None:
                obs = self._transform_planes(obs, orientations)
                mask = mask.gather(1, self._act_inv[orientations])

            with torch.no_grad():
                logits, value = self.net(obs)
                logp_all = F.log_softmax(
                    TablutNet.masked_logits(logits, mask), dim=1)
                act = torch.multinomial(logp_all.exp(), 1).squeeze(1)
                logp = logp_all.gather(1, act[:, None]).squeeze(1)

            side = side_np
            live = ~self.env.done
            kind_steps += np.bincount(self.kind[live], minlength=4)
            learner = (self.kind == OPP_SELF) | (side != self.opp_side)
            learner &= live

            env_actions = self._act_inv[orientations, act] if cfg.d4 else act
            act_np = env_actions.cpu().numpy().copy()

            # snapshot opponents act from a frozen copy of the weights
            snap_rows = np.flatnonzero(live & ~learner & (self.kind == OPP_SNAP))
            if snap_rows.size:
                sa = self._snapshot_action(canonical_obs, canonical_mask, snap_rows)
                act_np[snap_rows] = sa.cpu().numpy()

            # rule bots play from the engine directly
            rule_rows = np.flatnonzero(live & ~learner & (self.kind == OPP_RULE))
            for i in rule_rows:
                bot = self.rule_bots[int(self.rule_idx[i])]
                act_np[i] = bot.act(self.env.engines[i], bool(side[i]), self.rng,
                                    history=self.env.hist_list[i])

            # stage-2 style opponents
            style_rows = np.flatnonzero(live & ~learner & (self.kind == OPP_STYLE))
            if style_rows.size:
                style_obs = canonical_obs[style_rows]
                style_obs[:, 8:] = 0.0
                sa = self._style_action(style_obs, canonical_mask[style_rows], style_rows)
                act_np[style_rows] = sa.cpu().numpy()

            if encoder_features is not None:
                buf.enc_logits[t] = encoder_features
                buf.label[t] = torch.from_numpy(self.env_label.astype(np.int64)).to(self.device)

            buf.obs[t] = obs
            buf.mask[t] = mask
            # PPO trains only on learner rows, in the same frame used to sample.
            buf.action[t] = act
            buf.logp[t] = logp
            buf.value[t] = value
            buf.is_att[t] = torch.from_numpy(side.copy()).to(self.device)
            buf.record[t] = torch.from_numpy(learner).to(self.device)

            reward, done = self.env.step(act_np)
            if self.style_weights is not None:
                feat1 = self.env.features()
                extra = _style_reward(feat0, feat1, side, self.style_weights)
                if done.any():
                    draws = np.array([str(r) == rules.DRAW for r in self.env.result])
                    extra = extra + np.where(done & draws,
                                             float(self.style_weights[4]), 0.0)
                extra[~learner] = 0.0          # only the learner is shaped
                reward = reward + extra.astype(np.float32)
            buf.reward[t] = torch.from_numpy(reward).to(self.device)
            buf.done[t] = torch.from_numpy(done).to(self.device)
            trunc = done & self.env.truncated
            buf.trunc[t] = torch.from_numpy(trunc).to(self.device)
            if trunc.any():
                with torch.no_grad():
                    obs_b, _ = self._observe()
                    if orientations is not None:
                        obs_b = self._transform_planes(obs_b, orientations)
                    _, v_b = self.net(obs_b)
                boot = np.zeros(B, dtype=np.float32)
                boot[trunc] = v_b.cpu().numpy()[trunc]
                buf.boot[t] = torch.from_numpy(boot).to(self.device)

            done_idx = np.flatnonzero(done)
            if done_idx.size:
                games_this_round += int(done_idx.size)
                self.env.reset(done_idx)
                self._assign(done_idx)
                side_np = self.env.attacker_to_move.copy()
            else:
                side_np = ~side

        with torch.no_grad():
            obs_end, _ = self._observe()
            if orientations is not None:
                obs_end = self._transform_planes(obs_end, orientations)
            _, v_end = self.net(obs_end)

        self.games_finished += games_this_round
        self.total_half_moves += T * B
        total_steps = int(kind_steps.sum())
        if total_steps:
            self.kind_share = (kind_steps / float(total_steps)).tolist()
        self._gae(buf, v_end)
        return buf

    def _gae(self, buf, v_end):
        cfg = self.cfg
        gamma, lam = cfg.gamma, cfg.lam
        s = torch.where(buf.is_att, torch.ones_like(buf.value), -torch.ones_like(buf.value))
        v_att = buf.value * s
        r_att = buf.reward * s

        next_v_att = torch.zeros_like(v_att)
        next_v_att[:-1] = s[1:] * buf.value[1:]
        last = -s[-1] * v_end  # ongoing games have switched sides
        next_v_att[-1] = last

        boot_att = buf.boot * s * -1.0        # value of the truncated state, other side to move
        nv = torch.where(buf.done,
                         torch.where(buf.trunc, boot_att, torch.zeros_like(v_att)),
                         next_v_att)

        delta = r_att + gamma * nv - v_att
        gae = torch.zeros_like(v_att)
        running = torch.zeros(buf.envs, device=buf.device)
        for t in range(buf.steps - 1, -1, -1):
            keep = (~buf.done[t]).to(v_att.dtype)
            running = delta[t] + gamma * lam * keep * running
            gae[t] = running

        buf.gae = gae                      # attacker perspective
        buf.ret = v_att + gae              # attacker perspective
        buf.sgn = s

    # -- update -------------------------------------------------------
    def update(self, buf):
        cfg = self.cfg
        data = buf.compressed()
        n = data['action'].shape[0]
        if n == 0:
            return {}

        record_flat = buf.record.view(-1)
        adv = (buf.gae * buf.sgn).view(-1)[record_flat]
        ret = (buf.ret * buf.sgn).view(-1)[record_flat]
        if cfg.norm_adv and n > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs, mask, act, old_logp = data['obs'], data['mask'], data['action'], data['logp']
        self.net.train()
        stats = {'policy': 0.0, 'value': 0.0, 'entropy': 0.0, 'clipfrac': 0.0,
                 'ce': 0.0, 'ce_acc': 0.0, 'ce_n': 0, 'nb': 0}

        lr = self._lr()
        for g in self.opt.param_groups:
            g['lr'] = lr

        order = torch.randperm(n, device=self.device)
        mb = cfg.minibatch
        for _epoch in range(cfg.epochs):
            for start in range(0, n, mb):
                sel = order[start:start + mb]
                if sel.numel() < 2:
                    continue
                x, m, a = obs[sel], mask[sel], act[sel]
                lp_old, adv_mb, ret_mb = old_logp[sel], adv[sel], ret[sel]
                logp, entropy, value = self.net.evaluate_actions(x, m, a)
                ratio = torch.exp(logp - lp_old)
                surr1 = ratio * adv_mb
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip, 1.0 + cfg.clip) * adv_mb
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(value, ret_mb)
                ent = entropy.mean()
                loss = (policy_loss + cfg.value_coef * value_loss
                        - cfg.entropy_coef * ent)

                ce_loss = None
                if self.encoder is not None and getattr(cfg, 'enc_ce', 0.0) > 0:
                    lab = data['label'][sel]
                    known = lab >= 0
                    if bool(known.any()):
                        enc_out = self.encoder(data['enc_logits'][sel])
                        ce_loss = F.cross_entropy(enc_out[known], lab[known])
                        loss = loss + float(cfg.enc_ce) * ce_loss

                self.opt.zero_grad(set_to_none=True)
                if self.enc_opt is not None:
                    self.enc_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg.grad_norm)
                self.opt.step()
                if self.enc_opt is not None:
                    self.enc_opt.step()

                with torch.no_grad():
                    clipfrac = ((ratio - 1.0).abs() > cfg.clip).float().mean()
                    if ce_loss is not None:
                        stats['ce'] += float(ce_loss)
                        stats['ce_n'] += 1
                        pred = enc_out[known].argmax(dim=1)
                        stats['ce_acc'] += float((pred == lab[known]).float().mean())
                stats['policy'] += float(policy_loss)
                stats['value'] += float(value_loss)
                stats['entropy'] += float(ent)
                stats['clipfrac'] += float(clipfrac)
                stats['nb'] += 1

        nb = max(1, stats['nb'])
        for k in ('policy', 'value', 'entropy', 'clipfrac', 'ce', 'ce_acc'):
            stats[k] /= nb
        stats['lr'] = lr
        stats['samples'] = n
        return stats

    def _transform_planes(self, obs, orientations):
        n = obs.shape[0]
        sq = self._sq_inv[orientations]
        return obs.reshape(n, C_IN, 81).gather(
            2, sq[:, None, :].expand(-1, C_IN, -1)).reshape_as(obs)

    def _lr(self):
        cfg = self.cfg
        if cfg.iters <= 0:
            return cfg.lr
        frac = min(1.0, self.iteration / float(max(1, cfg.lr_decay_iters)))
        return cfg.lr * (cfg.lr_final + (1.0 - cfg.lr_final) * (1.0 - frac))

    def _periodic_eval(self):
        """Score the current weights against fixed opponents, on fixed openings.

        The checkpoint files are overwritten during a run, so without this the
        only scored point is the final one.  ``eval_seed`` is constant, which
        makes successive points comparable: the same openings are played every
        time, so a change in the number is a change in the model.
        """
        from .eval_gate import evaluate

        stats = {}
        was_training = self.net.training
        self.net.eval()
        try:
            for name in [x.strip() for x in self.cfg.eval_opponents.split(',') if x.strip()]:
                summary, _rows = evaluate(
                    self.net, self.device, name, self.cfg.eval_games,
                    self.cfg.eval_seed, greedy=True)
                stats['eval_%s' % name] = summary['score_rate']
                stats['eval_%s_atk' % name] = summary['attack_rate']
                stats['eval_%s_def' % name] = summary['defend_rate']
                stats['eval_%s_games' % name] = summary['games']
        finally:
            self.net.train(was_training)
        return stats

    # -- bookkeeping --------------------------------------------------
    def maybe_snapshot(self):
        """Archive the current weights; every archived copy stays playable.

        The pool is what the snapshot opponent actually draws from now: each
        game binds to one entry for its whole duration, so a wide spread of ages
        is what makes the opponent ``20% historical snapshots`` rather than
        ``20% a slightly stale copy of itself``.
        """
        if self.cfg.snap_every and self.iteration % self.cfg.snap_every == 0:
            if float(getattr(self.cfg, 'p_snapshot', 0.0)) <= 0.0:
                return          # no snapshot opponent: nothing to keep playable
            sd = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
            self.pool.append(sd)
            keep = self.cfg.snap_pool
            if len(self.pool) > keep:
                del self.pool[0]
            while len(self.snap_nets) < len(self.pool):
                net = TablutNet().to(self.device)
                net.eval()
                self.snap_nets.append(net)
            for slot, state in zip(self.snap_nets, self.pool):
                slot.load_compatible_state_dict(state)

    def save(self, tag='latest'):
        cfg = self.cfg
        payload = {
            'model': self.net.state_dict(),
            'optimizer': self.opt.state_dict(),
            'iteration': self.iteration,
            'games_finished': self.games_finished,
            'total_half_moves': self.total_half_moves,
            'config': vars(cfg),
            'history': self.history[-200:],
        }
        if self.encoder is not None:
            payload['encoder'] = self.encoder.state_dict()
            payload['enc_optimizer'] = self.enc_opt.state_dict()
        path = paths.out(cfg.run, 'ckpt_%s.pt' % tag)
        tmp = path + '.tmp'
        torch.save(payload, tmp)
        os.replace(tmp, path)
        return path

    def load(self, path):
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_compatible_state_dict(payload['model'])
        if 'optimizer' in payload:
            try:
                self.opt.load_state_dict(payload['optimizer'])
            except Exception:
                pass
        if self.encoder is not None and 'encoder' in payload:
            self.encoder.load_state_dict(payload['encoder'])
            try:
                self.enc_opt.load_state_dict(payload['enc_optimizer'])
            except Exception:
                pass
        # `iteration` names the last *completed* index (save() runs at the end of
        # that iteration), so resuming has to start one past it
        self.iteration = int(payload.get('iteration', 0)) + 1
        self.games_finished = int(payload.get('games_finished', 0))
        self.total_half_moves = int(payload.get('total_half_moves', 0))
        self.history = payload.get('history', [])
        return payload

    def train(self):
        cfg = self.cfg
        (paths.OUT_ROOT / cfg.run).mkdir(parents=True, exist_ok=True)
        metrics_path = paths.out(cfg.run, 'metrics.jsonl')
        started = time.time()
        for it in range(self.iteration, cfg.iters):
            self.iteration = it
            t0 = time.time()
            buf = self.collect()
            collect_sec = time.time() - t0
            t1 = time.time()
            stats = self.update(buf)
            update_sec = time.time() - t1
            stats['iter'] = it
            stats['games'] = self.games_finished
            stats['half_moves'] = self.total_half_moves
            stats['collect_sec'] = round(collect_sec, 2)
            stats['update_sec'] = round(update_sec, 2)
            stats['sps'] = round(self.total_half_moves / max(1e-6, time.time() - started), 1)
            stats['pool'] = len(self.pool)
            if getattr(self, 'kind_share', None):
                for name, value in zip(('self', 'snap', 'rule', 'style'),
                                       self.kind_share):
                    stats['share_%s' % name] = round(value, 4)
            if self.encoder is not None:
                stats['ce'] = stats.get('ce', 0.0)
                stats['ce_acc'] = stats.get('ce_acc', 0.0)
            if cfg.eval_every and it % cfg.eval_every == 0:
                t2 = time.time()
                stats.update(self._periodic_eval())
                stats['eval_sec'] = round(time.time() - t2, 2)
            if cfg.shaping_anneal > 0:
                frac = min(1.0, it / float(cfg.shaping_anneal))
                self.env.set_shaping(cfg.shaping * (1.0 - frac))
            self.history.append(stats)
            with open(metrics_path, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(stats, ensure_ascii=False) + '\n')
            print('[it %5d] games=%6d hm=%8d pol=%.4f val=%.4f ent=%.3f clip=%.3f '
                  'lr=%.2e pool=%d %.1fs'
                  % (it, self.games_finished, self.total_half_moves,
                     stats['policy'], stats['value'], stats['entropy'],
                     stats['clipfrac'], stats['lr'], len(self.pool),
                     stats.get('collect_sec', 0.0)), flush=True)
            if 'eval_greedy1' in stats:
                print('         eval: greedy1 %.3f (A %.3f / D %.3f) in %.1fs'
                      % (stats['eval_greedy1'], stats.get('eval_greedy1_atk') or 0.0,
                         stats.get('eval_greedy1_def') or 0.0,
                         stats.get('eval_sec', 0.0)), flush=True)
            self.maybe_snapshot()
            if cfg.ckpt_every and (it + 1) % cfg.ckpt_every == 0:
                self.save('latest')
            if cfg.max_hours and time.time() - started >= cfg.max_hours * 3600.0:
                print('stopping: wall-clock budget of %.2f h reached at iteration %d'
                      % (cfg.max_hours, it), flush=True)
                break
        self.save('latest')
        self.save('final')
        return self.history


def build_cfg(args):
    class C(object):
        pass
    c = C()
    for key, value in vars(args).items():
        setattr(c, key, value)
    return c


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    args = ap.parse_args(argv)
    return run(args)


def add_common_args(ap):
    """Options shared by the stage-1 and stage-2 trainers."""
    ap.add_argument('--run', default='ppo-base')
    ap.add_argument('--iters', type=int, default=600)
    ap.add_argument('--envs', type=int, default=64)
    ap.add_argument('--rollout', type=int, default=64)
    ap.add_argument('--max-plies', type=int, default=160)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--seed', type=int, default=20261205)

    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--lr-final', type=float, default=0.1)
    ap.add_argument('--lr-decay-iters', type=int, default=0,
                    help='iterations over which the lr anneals to lr*lr_final (0 = iters)')
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--minibatch', type=int, default=512)
    ap.add_argument('--clip', type=float, default=0.2)
    ap.add_argument('--gamma', type=float, default=0.995)
    ap.add_argument('--lam', type=float, default=0.95)
    ap.add_argument('--value-coef', type=float, default=0.5)
    ap.add_argument('--entropy-coef', type=float, default=0.01)
    ap.add_argument('--grad-norm', type=float, default=0.5)
    ap.add_argument('--norm-adv', type=int, default=1)

    ap.add_argument('--p-snapshot', type=float, default=0.0,
                    help='share of games against archived snapshots; 0 disables '
                         'the snapshot opponent entirely')
    ap.add_argument('--p-rule', type=float, default=0.10,
                    help='initial share of games against rule opponents')
    ap.add_argument('--p-rule-final', type=float, default=0.10,
                    help='share after the ramp (curriculum); default keeps it flat')
    ap.add_argument('--p-rule-ramp', type=int, default=0,
                    help='iterations over which --p-rule ramps to --p-rule-final')
    ap.add_argument('--rule-weights', type=float, nargs=3, default=[0.0, 0.0, 0.75],
                    metavar=('RANDOM', 'GREEDY', 'SOFT'),
                    help='split of the rule bucket; a zero weight drops that bot.  '
                         'greedy1 and random are off: greedy1 plays a deterministic '
                         'line the model has already saturated against')
    ap.add_argument('--search-opponents', nargs='*', default=['v5-depth2=0.25'],
                    metavar='NAME=WEIGHT',
                    help='fixed-depth v5 search opponents folded into the same '
                         'bucket.  Measured per move: greedy1 1.2 ms, depth1 1.9 ms, '
                         'depth2 23 ms, depth3 225 ms.  Pass no values to disable.')
    ap.add_argument('--snap-every', type=int, default=200,
                    help='iterations between archived snapshots (older =真对手)')
    ap.add_argument('--snap-pool', type=int, default=1,
                    help='how many archived snapshots stay playable; each extra '
                         'one costs one more full-batch forward per step')

    ap.add_argument('--shaping', type=float, default=0.0)
    ap.add_argument('--shaping-anneal', type=int, default=0)
    ap.add_argument('--hot-planes', type=int, default=1,
                    help='Enable spatial context planes 8..11 (1 or 0)')
    ap.add_argument('--d4', action='store_true',
                    help='sample and update in the same randomly transformed frame')
    ap.add_argument('--ckpt-every', type=int, default=10)
    ap.add_argument('--eval-every', type=int, default=100,
                    help='run a small scored evaluation every N iterations and log '
                         'the result into metrics.jsonl (0 = off); the checkpoints '
                         'are still overwritten, but the curve is kept')
    ap.add_argument('--eval-games', type=int, default=20,
                    help='games per opponent in the periodic evaluation')
    ap.add_argument('--eval-opponents', default='greedy1,v5-depth1,v5-depth2',
                    help='comma list; the search opponents cost far more per game '
                         '(20 games: greedy1 6.5 s, depth1 1.4 s, depth2 12.8 s)')
    ap.add_argument('--eval-seed', type=int, default=777,
                    help='fixed opening seed, so points are comparable over time')
    ap.add_argument('--max-hours', type=float, default=0.0,
                    help='stop early once this many wall-clock hours have passed '
                         '(0 = no limit); the run still saves a checkpoint')
    # stage 3
    ap.add_argument('--use-encoder', type=int, default=0)
    ap.add_argument('--style-ckpts', nargs='*', default=None,
                    help='stage-2 style checkpoints used as the OPP_STYLE pool')
    ap.add_argument('--p-style', type=float, default=0.6)
    ap.add_argument('--enc-ce', type=float, default=0.5)
    ap.add_argument('--zero-planes', default=None,
                    help='zero the stem weights of these input planes, e.g. "8-15"')
    ap.add_argument('--init', default=None,
                    help='initialise the weights from a checkpoint (fresh optimiser)')
    ap.add_argument('--resume', default=None,
                    help='continue a run (weights, optimiser and counters)')
    return ap


def run(args):
    if args.lr_decay_iters <= 0:
        args.lr_decay_iters = args.iters
    cfg = build_cfg(args)
    trainer = PPOTrainer(cfg)
    if args.init:
        payload = torch.load(args.init, map_location=trainer.device, weights_only=False)
        state = payload['model'] if 'model' in payload else payload
        trainer.net.load_compatible_state_dict(state)
        print('initialised from %s' % args.init, flush=True)
    if getattr(args, 'zero_planes', None):
        lo, _, hi = args.zero_planes.partition('-')
        lo, hi = int(lo), int(hi or lo)
        with torch.no_grad():
            trainer.net.stem.weight[:, lo:hi + 1].zero_()

        print('zeroed stem input planes %d..%d (warm start for stage 3)' % (lo, hi), flush=True)
    if args.resume:
        trainer.load(args.resume)
        print('resumed from %s at iteration %s' % (args.resume, trainer.iteration), flush=True)
    print('device=%s params=%d envs=%d rollout=%d'
          % (trainer.device, count_parameters(trainer.net), cfg.envs, cfg.rollout), flush=True)
    trainer.train()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
