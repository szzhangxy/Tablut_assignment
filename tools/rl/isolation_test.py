"""Isolation test: run the *unmodified* course referee against the export.

``required_files/Tablut.py`` is loaded from its own directory, the exported
``TeamXX.py`` is imported into the same directory as ``Team00``, and games are
played through ``Tablut.play`` exactly as the course harness does.  This is the
only test that exercises the real 60 s / illegal-move / exception rules.

    python -m tools.rl.isolation_test --dir <export dir> --games 4 --opponent random

Reports, per game: winner, plies, per-side thinking time, illegal moves and
exceptions (all of which the referee would score as a loss).
"""

import argparse
import importlib.util
import io
import os
import shutil
import sys
import contextlib
import time


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RandomPlayer(object):
    """Reference opponent: uniform legal moves through the referee's own rules."""

    def __init__(self, seed=0):
        import random
        self.rng = random.Random(seed)

    def _pick(self, board, is_attacker):
        moves = []
        for r in range(9):
            for c in range(9):
                ch = board[r][c]
                if is_attacker:
                    ok = ch == 'A'
                else:
                    ok = ch in ('D', 'K')
                if not ok:
                    continue
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    rr, cc = r + dr, c + dc
                    while 0 <= rr < 9 and 0 <= cc < 9:
                        if board[rr][cc] == '.':
                            moves.append([[r, c], [rr, cc]])
                        elif board[rr][cc] == 'X':
                            pass
                        else:
                            break
                        rr += dr
                        cc += dc
        return moves[self.rng.randrange(len(moves))]

    def play_attacker(self, board):
        return self._pick(board, True)

    def play_defender(self, board):
        return self._pick(board, False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', required=True, help='directory holding TeamXX.py + weights')
    ap.add_argument('--games', type=int, default=4)
    ap.add_argument('--opponent', choices=['random', 'self'], default='random')
    ap.add_argument('--referee', default=str(
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))), 'required_files', 'Tablut.py')))
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args(argv)

    referee_dir = os.path.dirname(os.path.abspath(args.referee))
    ref = load_module(args.referee, 'jc4004_referee_isolation')
    bot = load_module(os.path.join(args.dir, 'TeamXX.py'), 'Team00')

    rows = []
    for g in range(args.games):
        game = ref.Tablut()
        attacker = bot.Player()
        defender = (bot.Player() if args.opponent == 'self'
                    else RandomPlayer(seed=g))
        buf = io.StringIO()
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(buf):
            game.play(attacker, defender)
        elapsed = time.perf_counter() - t0
        text = buf.getvalue()
        faults = [line for line in text.splitlines()
                  if 'Illegal' in line or 'Exception' in line or 'exceeded' in line]
        rounds = [line for line in text.splitlines() if line.startswith('Rounds played')]
        rows.append({
            'game': g,
            'winner': game.winner,
            'rounds': rounds[-1].split(':')[-1].strip() if rounds else '?',
            'faults': faults,
            'elapsed_sec': round(elapsed, 2),
        })
        if not args.quiet:
            print(rows[-1])
    bad = [r for r in rows if r['faults']]
    print('\ngames=%d faults=%d' % (len(rows), len(bad)))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
