"""Training-pool opponents that need no network.

Three rule-based policies, all evaluated on the *same* engine instance with
make/unmake so the environment state is untouched:

``RandomBot``   uniform over legal moves - the weakest pool member
``GreedyBot``   1-ply on the v5 static evaluation (the plan's "v4 depth 1")
``SoftGreedy`` 1-ply with softmax noise, so the pool is not deterministic

The snapshot opponent lives in :mod:`tools.rl.train_ppo` because it needs torch.
"""

import math
import random

from . import rules
from .env import ACT_FROM, ACT_TO, PAIR_TO_ACT, N_SQUARES

_MATE = 1 << 20


def legal_actions(engine, attacker):
    """Action indices available to the side to move."""
    n = N_SQUARES
    out = []
    for sr, t in engine.gen_moves(attacker):
        a = PAIR_TO_ACT[sr * n + t]
        if a >= 0:
            out.append(int(a))
    return out


def _static_score(engine, attacker):
    """Position score from the mover's point of view."""
    res = engine.quick_result()
    if res is not None:
        if res == rules.WIN_ATTACKER:
            return _MATE if attacker else -_MATE
        if res == rules.WIN_DEFENDER:
            return -_MATE if attacker else _MATE
        return 0
    score = engine.evaluate()
    return score if attacker else -score


class RandomBot(object):
    name = 'random'

    def act(self, engine, attacker, rng, history=None):
        moves = legal_actions(engine, attacker)
        return moves[rng.randrange(len(moves))]


class GreedyBot(object):
    """One ply, exact argmax of the v5 evaluation."""

    name = 'greedy1'

    def act(self, engine, attacker, rng, history=None):
        best = None
        best_move = None
        for a in legal_actions(engine, attacker):
            engine.make((int(ACT_FROM[a]), int(ACT_TO[a])))
            score = _static_score(engine, attacker)
            engine.unmake()
            if best is None or score > best:
                best = score
                best_move = a
        return best_move


class SoftGreedyBot(object):
    """One ply, Boltzmann over the top moves (a deliberately noisy opponent)."""

    name = 'soft-greedy1'

    def __init__(self, temperature=80.0, width=4):
        self.temperature = float(temperature)
        self.width = int(width)

    def act(self, engine, attacker, rng, history=None):
        scored = []
        for a in legal_actions(engine, attacker):
            engine.make((int(ACT_FROM[a]), int(ACT_TO[a])))
            score = _static_score(engine, attacker)
            engine.unmake()
            scored.append((score, a))
        scored.sort(reverse=True)
        top = scored[:self.width]
        best = top[0][0]
        weights = [math.exp(min(0.0, (s - best) / self.temperature)) for s, _ in top]
        total = sum(weights)
        r = rng.random() * total
        acc = 0.0
        for w, (_, a) in zip(weights, top):
            acc += w
            if r <= acc:
                return a
        return top[-1][1]


class SearchBot(object):
    """Fixed-depth v5 search as a training opponent.

    Cost is the reason this is off the default path: one move at depth 1 is
    roughly 3-4x a greedy move, depth 2 about 15x, because the search keeps
    expanding until the node budget is spent.  Give it a small share.

    ``history`` is the repetition set the referee would have; without it the
    search cannot see that a move repeats an earlier position.
    """

    def __init__(self, depth, use_tt=False):
        self.depth = int(depth)
        self.use_tt = bool(use_tt)
        self.name = 'v5-depth%d' % self.depth
        self._searches = {}

    def _search(self, engine):
        # AlphaBetaSearch holds a reference to its engine, and every env has its
        # own, so keep one search object per engine instead of rebuilding it.
        key = id(engine)
        search = self._searches.get(key)
        if search is None:
            search = rules.v5.AlphaBetaSearch(engine, deadline=1e18,
                                              use_tt=self.use_tt)
            self._searches[key] = search
        return search

    def act(self, engine, attacker, rng, history=None):
        search = self._search(engine)
        search.deadline = 1e18
        move, _score, _depth, _scored = search.run(
            attacker, list(history or ()), self.depth)
        return int(PAIR_TO_ACT[move[0] * N_SQUARES + move[1]])


RULE_BOTS = {
    'random': RandomBot,
    'greedy1': GreedyBot,
    'soft-greedy1': SoftGreedyBot,
    'v5-depth1': lambda: SearchBot(1),
    'v5-depth2': lambda: SearchBot(2),
    'v5-depth3': lambda: SearchBot(3),
}


def make_bot(name, **kwargs):
    return RULE_BOTS[name](**kwargs)


__all__ = ['RandomBot', 'GreedyBot', 'SoftGreedyBot', 'make_bot', 'RULE_BOTS',
           'legal_actions', 'math', 'random']
