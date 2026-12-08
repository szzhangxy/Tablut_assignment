"""Score-over-training curves for the base model (before and after the PPO fix).

Only evaluations of the *base* training runs are used.  The style and
counter-play reports carry their own iteration counters, so they are excluded by
whitelist - mixing them in puts a fake 100% at iteration 149.

Depth-2 points all come from the seed-777 group, so the curve is internally
comparable; the second 80-game group (seed 314159) is reported separately.

    python -m tools.rl.plot_scores
"""

import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from . import paths

#: reports that measured a *base/fixed* training checkpoint, with the seed used
SOURCES = [
    ('smoke.json', 0.0, 8),          # untrained reference, not on the curve
    ('mid62.json', 1, 40),
    ('mid.json', 1, 40),
    ('mid2.json', 1, 40),
    ('it349.json', 1, 40),
    ('ref.json', 1, 8),
    ('it650.json', 1, 80),
    ('it1100.json', 1, 80),
    ('base-depth2.json', 1, 16),
    ('fixed2000.json', 1, 80),
]

FIX_ITER = 1099          # last checkpoint of the pre-fix run
GATE_RANDOM, GATE_ONEPLY = 90, 60


def collect(eval_dir):
    """``{opponent: {iteration: (total, atk, def, games)}}`` from whitelisted files."""
    used = {name for name, use, _ in SOURCES if use}
    out = {}
    for name in sorted(os.listdir(eval_dir)):
        if name not in used:
            continue
        with open(os.path.join(eval_dir, name), encoding='utf-8') as fh:
            data = json.load(fh)
        it = data['meta'].get('iteration')
        for opp, row in (data.get('opponents') or {}).items():
            key = opp.split(os.sep)[-2] if os.sep in opp else opp
            if key.startswith('model:'):
                continue
            out.setdefault(key, {})[int(it)] = (
                row['score_rate'] * 100, row['attack_rate'] * 100,
                row['defend_rate'] * 100, row['games'])
    return out


def series(points, field):
    its = sorted(points)
    return its, [points[i][field] for i in its], [points[i][3] for i in its]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--eval-dir', default=str(paths.OUT_ROOT / 'eval'))
    ap.add_argument('--out', default=str(paths.OUT_ROOT / 'plots'))
    args = ap.parse_args(argv)

    pts = collect(args.eval_dir)
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    colors = {'random': '#1f77b4', 'greedy1': '#d62728',
              'v5-depth1': '#2ca02c', 'v5-depth2': '#9467bd'}
    label = {'random': '随机', 'greedy1': '1-ply 贪心',
             'v5-depth1': 'V5 深度1', 'v5-depth2': 'V5 深度2'}

    fig = plt.figure(figsize=(15, 10), dpi=130)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.32, wspace=0.20)

    # ---- total score curves -----------------------------------------
    ax = fig.add_subplot(gs[0, :])
    ax.axvspan(FIX_ITER, 2000, color='#e8f0fe', alpha=0.55, lw=0)
    ax.axvline(FIX_ITER, color='0.4', ls='--', lw=1.3)
    ax.text(FIX_ITER + 20, 8, 'PPO 修正 + 续训', rotation=90, fontsize=9, color='0.35')

    for opp in ('random', 'greedy1', 'v5-depth1', 'v5-depth2'):
        if opp not in pts:
            continue
        its, tot, games = series(pts[opp], 0)
        for x, y, g in zip(its, tot, games):
            solid = g >= 40
            ax.plot(x, y, 'o', ms=9 if x >= 1900 else 7,
                    mfc=colors[opp] if solid else 'white', mec=colors[opp], mew=1.6,
                    zorder=5)
        ax.plot(its, tot, color=colors[opp], lw=2.0 if opp != 'v5-depth2' else 2.2,
                ls='-' if opp != 'v5-depth2' else '--', alpha=0.9,
                label=label[opp], zorder=4)
        for x, y in zip(its, tot):
            if x >= 1900 or x <= 60:
                ax.annotate('%.0f' % y, (x, y), textcoords='offset points',
                            xytext=(0, 11), ha='center', fontsize=9,
                            color=colors[opp], fontweight='bold')

    ax.axhline(GATE_RANDOM, color='#1f77b4', ls=':', lw=1.1, alpha=0.7)
    ax.axhline(GATE_ONEPLY, color='#d62728', ls=':', lw=1.1, alpha=0.7)
    ax.text(20, GATE_RANDOM + 2, '门控 90%', fontsize=8, color='#1f77b4')
    ax.text(20, GATE_ONEPLY + 2, '门控 60%', fontsize=8, color='#d62728')
    ax.set_xlim(-40, 2080)
    ax.set_ylim(-4, 108)
    ax.set_xlabel('训练迭代')
    ax.set_ylabel('得分率（%，换边，攻守各半）')
    ax.grid(alpha=0.25)
    ax.legend(loc='center right', fontsize=9, framealpha=0.92)
    ax.set_title('得分随训练的变化（空心点 = 不足 40 局的评测；深度2 全部为 seed 777 组）',
                 fontsize=12, pad=8)

    # ---- attack / defence split -------------------------------------
    for idx, opp in enumerate(('greedy1', 'v5-depth1')):
        ax2 = fig.add_subplot(gs[1, idx])
        if opp not in pts:
            continue
        its, atk, _ = series(pts[opp], 1)
        _, dfd, _ = series(pts[opp], 2)
        ax2.axvspan(FIX_ITER, 2000, color='#e8f0fe', alpha=0.55, lw=0)
        ax2.axvline(FIX_ITER, color='0.4', ls='--', lw=1.1)
        ax2.plot(its, atk, 'o-', color='#e8710a', lw=1.9, ms=6, label='执攻')
        ax2.plot(its, dfd, 's-', color='#188038', lw=1.9, ms=6, label='执守')
        for x, y in zip(its, atk):
            if x >= 1900:
                ax2.annotate('%.0f' % y, (x, y), textcoords='offset points',
                             xytext=(-6, 8), fontsize=9, color='#e8710a')
        for x, y in zip(its, dfd):
            if x >= 1900:
                ax2.annotate('%.0f' % y, (x, y), textcoords='offset points',
                             xytext=(-6, -14), fontsize=9, color='#188038')
        ax2.set_xlim(-40, 2080)
        ax2.set_ylim(0, 105)
        ax2.set_xlabel('训练迭代')
        ax2.set_ylabel('得分率（%）')
        ax2.grid(alpha=0.25)
        ax2.legend(fontsize=9, loc='lower right')
        ax2.set_title('对 %s：攻守分拆' % label[opp], fontsize=11)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, 'score-curves.png')
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    print('wrote %s' % path)

    for opp, points in pts.items():
        print('%-10s %s' % (opp, '  '.join(
            '%d:%.0f(%dg)' % (i, points[i][0], points[i][3]) for i in sorted(points))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
