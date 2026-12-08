"""Progress bars for a running training job.

    python -m tools.rl.progress --run ppo-v3 --total 3437 --hours 2
    python -m tools.rl.progress --run ppo-v3 --total 3437 --hours 2 --watch 30

Reads ``<rl-work>/<run>/metrics.jsonl``; the bars, rate and ETA come from the
per-iteration timings the trainer already writes, so it needs no cooperation
from the training process.  A resumed run starts above zero, so the first
logged iteration is treated as the starting point.
"""

import argparse
import json
import os
import sys
import time

from . import paths

BAR = 32


def read(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    return rows


def elapsed_seconds(rows):
    """Compute time of this process: per-iteration timings, evaluation included."""
    return sum(r.get('collect_sec', 0) + r.get('update_sec', 0) + (r.get('eval_sec') or 0)
               for r in rows)


def bar(frac, width=BAR):
    frac = max(0.0, min(1.0, frac))
    filled = int(round(frac * width))
    return '[%s%s] %5.1f%%' % ('#' * filled, '-' * (width - filled), frac * 100)


def render(rows, total, hours=0.0):
    if not rows:
        return 'no metrics yet'
    first, last_row = rows[0]['iter'], rows[-1]
    last = last_row['iter']
    done = last - first + 1
    span = max(1, total - first)
    spent = elapsed_seconds(rows)
    rate = spent / max(1e-9, done)

    out = ['迭代  %s  %d/%d 轮' % (bar(done / float(span)), last, total)]
    left = max(0, span - done) * rate
    tail = '  %.1fs/轮  ETA %dm  entropy %.3f' % (rate, left / 60.0,
                                                  last_row.get('entropy', 0.0))
    if hours:
        budget = hours * 3600.0
        out.append('时间  %s  %.0f/%.0f 分钟%s'
                   % (bar(spent / budget), spent / 60.0, hours * 60, tail))
        over = spent + left - budget
        if over > 0 and done < span:      # only a running job can still be cut short
            out.append('      按当前速度会超出时间预算 %.0f 分钟，到时会被 --max-hours 截停'
                       % (over / 60.0))
    else:
        out.append('      ' + tail.strip())
    if last_row.get('share_self') is not None:
        out.append('      %s 局  自对弈 %.0f%% / 对手 %.0f%%'
                   % (format(last_row.get('games', 0), ','),
                      100 * (last_row.get('share_self') or 0),
                      100 * (last_row.get('share_rule') or 0)))
    else:
        out.append('      %s 局' % format(last_row.get('games', 0), ','))
    return '\n'.join(out)


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='ppo-v3')
    ap.add_argument('--total', type=int, default=3437,
                    help='planned iteration index to stop at (not a count)')
    ap.add_argument('--hours', type=float, default=0.0,
                    help='wall-clock budget passed to --max-hours, for the second bar')
    ap.add_argument('--watch', type=int, default=0, help='refresh every N seconds')
    args = ap.parse_args(argv)

    path = str(paths.OUT_ROOT / args.run / 'metrics.jsonl')
    if not args.watch:
        print(render(read(path), args.total, args.hours))
        return 0
    try:
        while True:
            rows = read(path)
            text = render(rows, args.total, args.hours)
            sys.stdout.write('\033[H\033[J' + text + '\n')   # clear, then redraw
            sys.stdout.flush()
            if rows and rows[-1]['iter'] + 1 >= args.total:
                return 0
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print()
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
