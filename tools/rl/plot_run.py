"""Learning and score curves for a single training run.

The per-iteration scores come from the trainer's periodic evaluation
(``--eval-every``), which stores them in ``metrics.jsonl`` next to the training
statistics.  That is why a curve exists even though the checkpoint files are
overwritten during the run: the numbers are kept, the weights are not.

    python -m tools.rl.plot_run --run ppo-v3
"""

import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from . import paths

COLORS = {'random': '#1f77b4', 'greedy1': '#2ca02c',
          'v5-depth1': '#ff7f0e', 'v5-depth2': '#9467bd'}
LABEL_CN = {'random': '随机', 'greedy1': '1-ply 贪心',
            'v5-depth1': 'V5 深度1', 'v5-depth2': 'V5 深度2'}


def load_metrics(path):
    rows = {}
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rows[int(r['iter'])] = r
    seq = [rows[k] for k in sorted(rows)]
    return seq


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='ppo-v2')
    ap.add_argument('--out', default=str(paths.OUT_ROOT / 'plots'))
    args = ap.parse_args(argv)

    seq = load_metrics(str(paths.OUT_ROOT / args.run / 'metrics.jsonl'))
    if not seq:
        raise SystemExit('no metrics for run %s' % args.run)
    it = np.array([r['iter'] for r in seq])
    half = np.array([r.get('half_moves', 0) for r in seq])

    # which opponents were measured, and at which iterations.  The eval fields
    # only appear after the first evaluation, and a resumed run appends to the
    # same file, so the key set has to come from every row, not just the first.
    all_keys = set()
    for r in seq:
        all_keys.update(r.keys())
    scores = {}
    for key in sorted(all_keys):
        if not key.startswith('eval_') or key in ('eval_sec',):
            continue
        if key.endswith(('_atk', '_def', '_games')):
            continue
        opp = key[len('eval_'):]
        pts = [(r['iter'], r[key]) for r in seq if r.get(key) is not None]
        if pts:
            scores[opp] = pts

    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    fig = plt.figure(figsize=(15, 9.5), dpi=130)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0], hspace=0.30, wspace=0.20)

    # ---- score curves ------------------------------------------------
    ax = fig.add_subplot(gs[0, :])
    if scores:
        for opp, pts in scores.items():
            x = [p[0] for p in pts]
            y = [p[1] * 100 for p in pts]
            ax.plot(x, y, 'o-', color=COLORS.get(opp, '#333'), ms=4, lw=1.8,
                    label=LABEL_CN.get(opp, opp))
            ax.annotate('%.0f' % y[-1], (x[-1], y[-1]), textcoords='offset points',
                        xytext=(6, 4), fontsize=9, color=COLORS.get(opp, '#333'))
        first_pts = list(scores.values())[0]
        games = next((r.get('eval_%s_games' % list(scores)[0]) for r in seq
                      if r.get('eval_%s_games' % list(scores)[0])), 0)
        ax.set_ylim(-4, 108)
        lo = min(p[0] for pts in scores.values() for p in pts)
        hi = max(p[0] for pts in scores.values() for p in pts)
        pad = max(2.0, (hi - lo) * 0.04)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_xlabel('迭代')
        ax.set_ylabel('得分率（%，换边，攻守各半）')
        ax.grid(alpha=0.25)
        ax.legend(loc='lower left', fontsize=9)
        ax.set_title('续训段的得分曲线（%d 个评测点，%d 局/对手，固定开局 seed）'
                     % (len(first_pts), games), fontsize=12, pad=8)
    else:
        ax.text(0.5, 0.5, '本次运行没有开启 --eval-every，没有中途得分记录',
                ha='center', va='center', fontsize=13, color='0.4',
                transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title('本轮得分曲线（缺失）', fontsize=12)

    # ---- training dynamics -------------------------------------------
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(it, [r['entropy'] for r in seq], color='#ff7f0e', lw=1.0, label='策略熵')
    ax2.set_xlabel('迭代')
    ax2.set_ylabel('策略熵', color='#ff7f0e')
    ax2.tick_params(axis='y', colors='#ff7f0e')
    ax2.grid(alpha=0.25)
    ax2b = ax2.twinx()
    ax2b.plot(it, [r['value'] for r in seq], color='#17becf', lw=0.7, alpha=0.8,
              label='价值损失')
    ax2b.set_ylabel('价值损失 (MSE)', color='#17becf')
    ax2b.tick_params(axis='y', colors='#17becf')
    ax2.set_title('策略熵 %.2f → %.2f' % (seq[0]['entropy'], seq[-1]['entropy']),
                  fontsize=11)

    # ---- attack / defence at the end of the run ----------------------
    ax3 = fig.add_subplot(gs[1, 1])
    if scores:
        names = list(scores)
        x = np.arange(len(names))
        atk = [seq[-1].get('eval_%s_atk' % o) for o in names]
        dfd = [seq[-1].get('eval_%s_def' % o) for o in names]
        last_it = max(p[0] for p in scores[names[0]])
        last = next(r for r in seq if r['iter'] == last_it)
        atk = [last.get('eval_%s_atk' % o, 0) * 100 for o in names]
        dfd = [last.get('eval_%s_def' % o, 0) * 100 for o in names]
        w = 0.36
        b1 = ax3.bar(x - w / 2, atk, w, label='执攻', color='#e8710a')
        b2 = ax3.bar(x + w / 2, dfd, w, label='执守', color='#188038', alpha=0.65,
                     hatch='//')
        for bars in (b1, b2):
            for rect in bars:
                ax3.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5,
                         '%.0f' % rect.get_height(), ha='center', fontsize=8.5)
        ax3.set_xticks(x)
        ax3.set_xticklabels([LABEL_CN.get(o, o) for o in names], fontsize=9)
        ax3.set_ylim(0, 112)
        ax3.set_ylabel('得分率（%）')
        ax3.grid(axis='y', alpha=0.25)
        ax3.legend(fontsize=9)
    else:
        ax3.set_xticks([])
        ax3.set_yticks([])
    ax3.set_title('末次评测的攻守分拆', fontsize=11)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, 'run-curves-%s.png' % args.run)
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    print('wrote %s' % path)
    for opp, pts in scores.items():
        print('%-11s %s' % (opp, ' '.join('%d:%.0f' % (i, s * 100) for i, s in pts[::4])))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
