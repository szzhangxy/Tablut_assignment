"""Policy/value network for Tablut RL.

Layout follows the design in ``docs/zdh-rl-plan.md``:

* trunk  : Conv(16->64, 3x3) + 4 x ResBlock(64, 3x3, SiLU)
* policy : Conv(64->32, 1x1) -> Conv(32->32, 1x1) -> flatten(2592) + masked softmax
* value  : Conv(64->16, 1x1) -> flatten(1296) -> Linear(1296,128) -> Linear(128,1) -> tanh

The value is always from the **side to move** perspective, so a two-ply
transition (my move, opponent reply) is worth ``-V(s')`` to me.  That sign flip
is what GAE relies on.

:class:`OpponentEncoder` is the stage-3 add-on: it turns recent opponent
behaviour into a 4-way style posterior that is broadcast into planes 12..15.
It never sees the true opponent id.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import ACTION_N, C_IN

N_STYLES = 4


def extract_local_patch_features(h, squares):
    local = F.avg_pool2d(h.unsqueeze(0), 3, stride=1, padding=1)[0]
    return local.flatten(1).T[squares]


def attention_time(x, pressure=None):
    ply = x[:, 7, 0, 0]
    if pressure is None:
        pressure = torch.stack((torch.ones_like(ply), torch.full_like(ply, 1 / 2.2)), 1)
    return torch.cat((ply[:, None], pressure), dim=1)


class SpatialContextAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.feat = nn.Linear(channels, 1, bias=False)
        self.mem = nn.Linear(3, 1, bias=False)
        self.time = nn.Linear(3, 2)
        self.query = nn.Linear(2 * channels + 3, channels)
        self.value = nn.Linear(channels, 1, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))
        self.policy_proj = nn.Linear(channels, channels, bias=False)
        self.policy_gate = nn.Parameter(torch.zeros(()))

    def spatial_scores(self, h, memory, time):
        modulation = self.time(time)
        memory_gain = 2 * modulation[:, :1].sigmoid()
        inverse_temperature = 0.5 + 1.5 * (
            modulation[:, 1:] + time[:, :1] + (1 - time[:, 1:2])).sigmoid()
        return inverse_temperature * (self.feat(h).squeeze(-1)
                                      + memory_gain * self.mem(memory).squeeze(-1))

    def pool_with_weights(self, h, x, time):
        squares = h.flatten(2).transpose(1, 2)
        memory = x[:, 8:11].flatten(2).transpose(1, 2)
        weights = self.spatial_scores(squares, memory, time).softmax(dim=-1)
        pooled = (weights.unsqueeze(1) @ squares).squeeze(1)
        return pooled, weights.view(-1, 1, 9, 9)

    def pool(self, h, x, time):
        pooled, _ = self.pool_with_weights(h, x, time)
        return pooled

    def candidate_features(self, h, x, time, moves):
        moves = torch.as_tensor(moves, dtype=torch.long, device=h.device).reshape(-1, 2)
        patches = extract_local_patch_features(h, moves).flatten(1)
        squares = h.flatten(1).T
        memory = x[8:11].flatten(1).T
        base = self.spatial_scores(squares[None], memory[None], time[None])
        query_input = torch.cat((patches, time.expand(len(moves), -1)), dim=1)
        # Keep the action term stable when a warm-start trunk has large activations.
        query = 0.125 * self.query(query_input).tanh()
        scores = base + (query @ squares.T) / (h.shape[0] ** 0.5)
        return torch.cat((scores.softmax(dim=-1) @ squares, patches), dim=1)


class ResBlock(nn.Module):
    def __init__(self, channels):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=True)

    def forward(self, x):
        y = F.silu(self.conv1(x))
        y = self.conv2(y)
        return F.silu(x + y)


class TablutNet(nn.Module):
    """Shared-trunk actor-critic with a dense 2592-way policy head."""

    def __init__(self, c_in=C_IN, channels=64, blocks=4, action_n=ACTION_N,
                 value_hidden=128):
        super(TablutNet, self).__init__()
        self.c_in = c_in
        self.action_n = action_n

        self.stem = nn.Conv2d(c_in, channels, 3, padding=1, bias=True)
        self.blocks = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])

        self.pol1 = nn.Conv2d(channels, 32, 1, bias=True)
        self.pol2 = nn.Conv2d(32, 32, 1, bias=True)

        self.val1 = nn.Conv2d(channels, 16, 1, bias=True)
        self.val2 = nn.Linear(16 * 81, value_hidden)
        self.val3 = nn.Linear(value_hidden, 1)
        self.att = SpatialContextAttention(channels)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # a neutral start: initial value ~0, initial policy ~uniform
        nn.init.zeros_(self.pol2.weight)
        nn.init.zeros_(self.pol2.bias)
        nn.init.zeros_(self.val3.weight)
        nn.init.zeros_(self.val3.bias)

    def trunk(self, x):
        return self.blocks(F.silu(self.stem(x)))

    def load_compatible_state_dict(self, state):
        # Fill in missing attention fields when warm-starting from an older checkpoint.
        own = self.state_dict()
        merged = dict(state)
        for key, value in own.items():
            if key.startswith('att.') and key not in merged:
                merged[key] = torch.zeros_like(value) if 'gate' in key else value
        return self.load_state_dict(merged)

    def forward(self, x, pressure=None):
        logits, value, _ = self.forward_with_trunk(x, pressure)
        return logits, value

    def forward_with_trunk(self, x, pressure=None):
        h = self.trunk(x)
        times = attention_time(x, pressure)
        attended, weights_map = self.att.pool_with_weights(h, x, times)
        # Feed spatial attention back into the policy trunk via a zero-initialized gate:
        # both focal square modulation (81*weights) and global attended context.
        h_pol = h + self.att.policy_gate * (
            h * (81.0 * weights_map) + self.att.policy_proj(attended)[:, :, None, None])
        # The action index is ``sq * 32 + channel`` (see tools.rl.env), so the
        # policy head is flattened position-major: channel *last*.  A plain
        # ``flatten(1)`` would give ``channel * 81 + sq``, which silently
        # permutes the action space and throws away the conv's spatial prior.
        logits = self.pol2(F.silu(self.pol1(h_pol))).permute(0, 2, 3, 1).reshape(x.shape[0], -1)
        v = F.silu(self.val1(h)).flatten(1)
        v = self.val3(F.silu(self.val2(v)))
        v = torch.tanh(v + self.att.gate * self.att.value(attended))
        return logits, v.squeeze(1), h

    # -- helpers ------------------------------------------------------
    @staticmethod
    def masked_logits(logits, mask):
        """Masked policy logits; illegal entries are -1e9 (never -inf)."""
        return logits.masked_fill(~mask, -1e9)

    def act(self, x, mask, temperature=1.0, greedy=False):
        """Sample (or argmax) actions.  Returns ``(action, logp, value, logits)``."""
        logits, value = self.forward(x)
        masked = self.masked_logits(logits / max(temperature, 1e-6), mask)
        logp_all = F.log_softmax(masked, dim=1)
        if greedy:
            action = masked.argmax(dim=1)
        else:
            action = torch.multinomial(logp_all.exp(), 1).squeeze(1)
        logp = logp_all.gather(1, action[:, None]).squeeze(1)
        return action, logp, value, logits

    def evaluate_actions(self, x, mask, actions):
        """Recompute ``(logp, entropy, value)`` for stored transitions."""
        logits, value = self.forward(x)
        masked = self.masked_logits(logits, mask)
        logp_all = F.log_softmax(masked, dim=1)
        logp = logp_all.gather(1, actions[:, None]).squeeze(1)
        probs = logp_all.exp()
        entropy = -(probs * logp_all.clamp(min=-1e9)).sum(1)
        return logp, entropy, value


SELECTOR_SEARCH_PRIOR = 80.0
SELECTOR_SCALAR_DIM = 9
SELECTOR_FEATURE_DIM = SELECTOR_SCALAR_DIM + 3 * 64


def extract_candidate_trunk_features(h, moves):
    """Return global, source and destination features for each (src, tgt)."""
    moves = torch.as_tensor(moves, dtype=torch.long, device=h.device).reshape(-1, 2)
    squares = h.flatten(1).T
    pooled = squares.mean(dim=0).expand(len(moves), -1)
    return torch.cat((pooled, squares[moves[:, 0]], squares[moves[:, 1]]), dim=1)


class SearchMoveSelector(nn.Module):
    """Score each root candidate from the features documented in the export."""

    def __init__(self, in_dim=SELECTOR_FEATURE_DIM, hidden=64):
        super().__init__()
        self.hidden = nn.Linear(in_dim, hidden)
        self.output = nn.Linear(hidden, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features):
        return self.output(F.silu(self.hidden(features))).squeeze(-1) + (
            SELECTOR_SEARCH_PRIOR * features[..., 3])


class OpponentEncoder(nn.Module):
    """Style posterior from observable behaviour only (no opponent id).

    Input is the feature vector built by :func:`tools.rl.profile.style_features`
    (recent move trace statistics).  Output: ``N_STYLES`` logits.
    """

    def __init__(self, in_dim, hidden=64, n_styles=N_STYLES):
        super(OpponentEncoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_styles),
        )

    def forward(self, features):
        return self.net(features)

    def posterior(self, features):
        return torch.softmax(self.forward(features), dim=1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
