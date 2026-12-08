"""Stage-0 gate: BatchEnv vs the course referee, move for move.

For every half-move of every game the check compares, in lock-step:

1. the **legal move set** - the engine's mask against a brute-force scan that
   asks ``Tablut.make_move`` itself about every geometric candidate;
2. the **board** after the move (all 81 squares, including the ``'X'`` marker);
3. the **end-of-game decision** and, for draws, the *reason* (the referee
   prints ``Player cannot move`` or ``Repeated position found``);
4. the **half-move count** at which the game ended.

Moves are drawn uniformly from the referee's own legal set, so both sides see
identical positions.  Any divergence raises with the ply, the position and both
move sets printed.

Usage
-----
    python -m tools.rl.check_referee --games 2000 --workers 6
    python -m tools.rl.check_referee --games 50 --workers 1 --verbose
"""

import argparse
import contextlib
import importlib.util
import io
import json
import multiprocessing as mp
import os
import random
import sys
import time

import numpy as np

from . import rules
from .env import BatchEnv, action_to_move, move_to_action

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REFEREE_FILE = os.path.join(_ROOT, 'required_files', 'Tablut.py')

_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
SIZE = 9

_REFEREE = None


def referee_class():
    """Load ``required_files/Tablut.py`` unmodified."""
    global _REFEREE
    if _REFEREE is None:
        spec = importlib.util.spec_from_file_location('jc4004_course_referee', REFEREE_FILE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _REFEREE = module.Tablut
    return _REFEREE


_SHIM_CLASS = None


def shim_class():
    """Minimal stand-in accepted by the unbound referee methods.

    ``Tablut.make_move`` only touches ``self.board`` and calls
    ``self.test_captures``, so a two-attribute object bound to the *real*
    method is enough - no rules are copied.
    """
    global _SHIM_CLASS
    if _SHIM_CLASS is None:
        Referee = referee_class()

        class _Shim(object):
            __slots__ = ('board', 'rounds_played')
            test_captures = Referee.test_captures

        _SHIM_CLASS = _Shim
    return _SHIM_CLASS


def referee_legal_moves(board, attacker, validate=True):
    """Legal ``(from_sq, to_sq)`` set, each candidate confirmed by ``make_move``.

    Geometric candidates are a strict superset of legal moves (orthogonal slide,
    free path of ``'.'``/``'X'``), and every one of them is then handed to the
    real referee, so this does not re-use the engine's reading of the rules.
    """
    make_move = referee_class().make_move
    Shim = shim_class()
    out = set()
    for sq in range(SIZE * SIZE):
        sr, sc = divmod(sq, SIZE)
        code = board[sr][sc]
        if attacker:
            if code != 'A':
                continue
        elif code not in ('D', 'K'):
            continue
        for dr, dc in _DIRS:
            r, c = sr + dr, sc + dc
            while 0 <= r < SIZE and 0 <= c < SIZE:
                ch = board[r][c]
                if ch == '.':
                    target = r * SIZE + c
                    if validate:
                        shim = Shim()
                        shim.board = [row[:] for row in board]
                        shim.rounds_played = 0
                        if make_move(shim, attacker, [[sr, sc], [r, c]]):
                            out.add((sq, target))
                    else:
                        out.add((sq, target))
                elif ch == 'X':
                    pass                       # may be slid over, never landed on
                else:
                    break                      # blocked
                r += dr
                c += dc
    return out


def _board_rows(board):
    return [''.join(row) for row in board]


def _referee_reason(ref, printed):
    if ref.winner == 'A':
        return 'king_captured'
    if ref.winner == 'D':
        return ('king_escaped' if any(
            ref.board[r][c] == 'K' for r in range(SIZE) for c in range(SIZE)
            if r in (0, SIZE - 1) or c in (0, SIZE - 1)) else 'too_few_attackers')
    if 'Repeated position' in printed:
        return 'repetition'
    if 'cannot move' in printed:
        return 'no-move'
    raise AssertionError('unrecognized referee result: %r' % printed)


def play_one(seed, validate=True, verbose=False):
    """One random game, both implementations driven in lock-step."""
    Referee = referee_class()
    rng = random.Random(seed)
    ref = Referee()
    ref.past_positions = [ref.compute_zobrist_hash(True)]
    env = BatchEnv(1, max_plies=10000)      # no truncation: referee has no cap
    info = {'seed': seed, 'plies': 0, 'result': None, 'reason': None}

    while True:
        side = bool(env.attacker_to_move[0])
        mask = env.legal_mask()[0]
        engine_set = set()
        for a in np.flatnonzero(mask):
            engine_set.add(action_to_move(int(a)))

        ref_set = referee_legal_moves(ref.board, side, validate=validate)

        if engine_set != ref_set:
            only_eng = sorted(engine_set - ref_set)[:8]
            only_ref = sorted(ref_set - engine_set)[:8]
            raise AssertionError(
                'legal-set divergence at ply %d (side=%s, seed=%d)\n'
                '  engine only: %s\n  referee only: %s\n%s'
                % (info['plies'], 'A' if side else 'D', seed,
                   only_eng, only_ref, '\n'.join(_board_rows(ref.board))))
        if not ref_set:
            raise AssertionError('no legal move but game not over (ply %d)' % info['plies'])

        moves = sorted(ref_set)
        sr, t = moves[rng.randrange(len(moves))]
        ok = ref.make_move(side, [[sr // SIZE, sr % SIZE], [t // SIZE, t % SIZE]])
        if not ok:                                     # pragma: no cover
            raise AssertionError('referee rejected its own legal move %r' % ((sr, t),))

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            over = ref.check_if_game_over(not side)
        printed = buf.getvalue()

        env.step([move_to_action(sr, t)])
        info['plies'] += 1
        if ref.rounds_played != int(env.ply[0]):
            raise AssertionError('half-move count mismatch at ply %d (seed=%d): referee=%d env=%d'
                                 % (info['plies'], seed, ref.rounds_played, env.ply[0]))

        env_rows = rules.encode_board(env.engines[0].board)
        ref_rows = _board_rows(ref.board)
        if env_rows != ref_rows:
            diff = [(i, a, b) for i, (a, b) in enumerate(zip(env_rows, ref_rows)) if a != b]
            raise AssertionError(
                'board divergence at ply %d (seed=%d) rows %s\nenv:\n%s\nref:\n%s'
                % (info['plies'], seed, diff, '\n'.join(env_rows), '\n'.join(ref_rows)))

        if over != bool(env.done[0]):
            raise AssertionError(
                'game-over flag divergence at ply %d (seed=%d): referee=%s env=%s'
                % (info['plies'], seed, over, bool(env.done[0])))

        if over:
            ref_winner = ref.winner                      # 'A' / 'D' / None
            env_result = env.result[0]
            reason = _referee_reason(ref, printed)
            expected = rules.DRAW if ref_winner is None else ref_winner
            if env_result != expected or env.end_reason[0] != reason:
                raise AssertionError(
                    'result divergence at ply %d (seed=%d): referee=%r env=%r'
                    % (info['plies'], seed, (expected, reason),
                       (env_result, env.end_reason[0])))
            info['result'] = env_result
            info['reason'] = reason
            if verbose:
                print('  seed=%d ply=%d result=%r reason=%s'
                      % (seed, info['plies'], env_result, reason))
            return info

        if info['plies'] > 4000:                         # pragma: no cover
            raise AssertionError('game did not terminate (seed=%d)' % seed)


def _worker(job):
    start, count, validate = job
    out = []
    for i in range(count):
        out.append(play_one(start + i, validate=validate))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--games', type=int, default=2000)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument('--seed', type=int, default=20261205)
    ap.add_argument('--validate-every', action='store_true', default=True,
                    help='confirm every candidate with Tablut.make_move (default: on)')
    ap.add_argument('--no-validate', dest='validate_every', action='store_false',
                    help='skip the per-candidate make_move confirmation (fast, weaker)')
    ap.add_argument('--report', default=None, help='write a JSON report here')
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args(argv)

    games = args.games
    workers = max(1, min(args.workers, games))
    per = [games // workers + (1 if i < games % workers else 0) for i in range(workers)]
    jobs = [(args.seed + sum(per[:i]), per[i], args.validate_every) for i in range(workers)]

    print('referee file : %s' % REFEREE_FILE)
    print('engine file  : %s (id=%s)' % (rules.RULES_FILE, rules.VERSION_ID))
    print('games        : %d over %d workers, per-candidate validation=%s'
          % (games, workers, args.validate_every))

    t0 = time.time()
    if workers == 1:
        results = _worker(jobs[0])
    else:
        ctx = mp.get_context('spawn')
        with ctx.Pool(workers) as pool:
            chunks = pool.map(_worker, jobs)
        results = [item for chunk in chunks for item in chunk]
    elapsed = time.time() - t0

    plies = sum(r['plies'] for r in results)
    from collections import Counter
    results_c = Counter(r['result'] for r in results)
    reasons = Counter(r['reason'] for r in results)
    summary = {
        'games': len(results),
        'games_ok': len(results),
        'half_moves_checked': plies,
        'avg_plies': plies / float(len(results)),
        'results': {str(k): v for k, v in results_c.items()},
        'draw_reasons': {str(k): v for k, v in reasons.items()},
        'elapsed_sec': round(elapsed, 2),
        'workers': workers,
        'per_candidate_validation': bool(args.validate_every),
        'referee_file': REFEREE_FILE,
        'engine_file': rules.RULES_FILE,
        'engine_id': rules.VERSION_ID,
        'seed': args.seed,
        'all_consistent': True,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.report:
        with open(args.report, 'w', encoding='utf-8') as fh:
            json.dump({'summary': summary, 'games': results}, fh, indent=1, ensure_ascii=False)
        print('report -> %s' % args.report)
    return 0


if __name__ == '__main__':
    sys.exit(main())
