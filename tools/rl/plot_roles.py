"""Attack / defence win rates over training, and the self-play check.

The aggregate score hides two very different capabilities.  This figure splits
them, puts a 95% binomial band on each 40- or 80-game rate so noise is visible,
and adds an independent probe: the outcome of the model playing itself at three
checkpoints.

    python -m tools.rl.plot_roles
"""

import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from . import paths

#: (report file, evaluation dir, iterations, half-moves per iteration)
POINTS = [
    ('mid62.json', 'data', 49, 4096),
    ('mid.json', 'data', 149, 4096),
    ('it349.json', 'data', 349, 4096),
    ('it650.json', 'data', 649, 4096),
    ('it1100.json', 'data', 1099, 4096),
    ('fixed2000.json', 'eval', 1999, 4096),
    ('v2-777.json', 'eval', 2137, 16384),
]

#: self-play outcome counts measured at three checkpoints (64 games each)
SELFPLAY = [
    (4_501_504, {'攻方胜': 56, '守方胜': 6, '和棋': 3}, '第 1099 轮'),
    (35_028_992, {'攻方胜': 24, '守方胜': 35, '和棋': 8}, '第 2137 轮'),
    (36_000_000, {'攻方胜': 32, '守方胜': 28, '和棋': 6}, '第 ~2200 轮'),
]

COLORS = {'greedy1': '#2ca02c', 'v5-depth1': '#ff7f0e', 'v5-depth2': '#9467bd'}
LABEL = {'greedy1': '1-ply 贪心', 'v5-depth1': 'V5 深度1', 'v5-depth2': 'V5 深度2'}


def wilson(p, n, z=1.96):
    """95% half-width of a binomial rate."""
    if not n:
        return 0.0
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return half


def load(eval_dir, name):
    path = os.path.join(eval_dir, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as fh:
        return json.load(fh)


def collect(eval_dir):
    points = []
    for name, kind, it, per in POINTS:
        base = str(paths.OUT_ROOT / 'eval') if kind == 'eval' else \
            str(paths.REPO_ROOT / 'data' / 'rl')
        data = load(base, name)
        if not data:
            continue
        rows = {}
        for opp, row in data['opponents'].items():
            if row.get('attack_rate') is None:
                continue
            rows[opp] = (row['attack_rate'], row['defend_rate'], row['games'],
                         row['attack_games'], row['defend_games'])
        if rows:
            points.append((it * per, it, rows))
    return points


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(paths.OUT_ROOT / 'plots'))
    args = ap.parse_args(argv)

    points = collect(None)
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    fig = plt.figure(figsize=(15.5, 10.5), dpi=130)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.30, wspace=0.20)

    # ---- attack vs defence ------------------------------------------
    ax = fig.add_subplot(gs[0, :])
    for opp in ('greedy1', 'v5-depth1', 'v5-depth2'):
        pts = [(hm, it, r[opp]) for hm, it, r in points if opp in r]
        if not pts:
            continue
        x = [p[0] for p in pts]
        atk = np.array([p[2][0] for p in pts]) * 100
        dfd = np.array([p[2][1] for p in pts]) * 100
        ea = np.array([wilson(a / 100, p[2][3]) for a, p in zip(atk, pts)]) * 100
        ed = np.array([wilson(d / 100, p[2][4]) for d, p in zip(dfd, pts)]) * 100
        ax.errorbar(x, atk, yerr=ea, marker='o', ms=6, lw=2.0, capsize=2.5,
                    color=COLORS[opp], label='%s · 执攻' % LABEL[opp])
        ax.errorbar(x, dfd, yerr=ed, marker='s', ms=6, lw=2.0, capsize=2.5,
                    ls='--', color=COLORS[opp], alpha=0.75,
                    label='%s · 执守' % LABEL[opp])

    ax.axvline(4_501_504, color='0.45', ls=':', lw=1.2)
    ax.text(4.7e6, 4, '修复前→修复后\n分属两次运行', fontsize=8, color='0.35')
    ax.annotate('攻方 91% / 守方 53%：\n攻守差 39 点', (4_501_504, 91),
                textcoords='offset points', xytext=(-6, -46), fontsize=8.5,
                color='0.25', ha='right')
    ax.annotate('守方反超攻方\n(60% → 71%)', (35_028_992, 71),
                textcoords='offset points', xytext=(-95, -2), fontsize=8.5,
                color=COLORS['v5-depth2'], ha='right', fontweight='bold',
                arrowprops=dict(arrowstyle='-', color=COLORS['v5-depth2'], lw=0.8))
    ax.axhline(50, color='0.6', lw=0.9, ls='-', alpha=0.6)
    ax.set_xscale('log')
    ax.set_xlim(1.6e5, 6e7)
    ax.set_ylim(-6, 112)
    ax.set_xlabel('累计训练量（半回合，对数轴）')
    ax.set_ylabel('得分率（%，误差棒 = 95% 二项区间）')
    ax.grid(alpha=0.25, which='both')
    ax.legend(fontsize=8.5, ncol=2, loc='lower right')
    ax.set_title('攻守分拆：同一个分数背后是两种能力，而且攻守差会换方向',
                 fontsize=13, pad=10)

    # ---- the gap over time ------------------------------------------
    ax2 = fig.add_subplot(gs[1, 0])
    for opp in ('greedy1', 'v5-depth1', 'v5-depth2'):
        pts = [(hm, r[opp]) for hm, _, r in points if opp in r]
        if len(pts) < 2:
            continue
        ax2.plot([p[0] for p in pts],
                 [(p[1][1] - p[1][0]) * 100 for p in pts],
                 'o-', ms=5, lw=1.8, color=COLORS[opp], label=LABEL[opp])
    ax2.axhline(0, color='0.3', lw=1.1)
    ax2.fill_between([1.6e5, 6e7], -15.5, 15.5, color='0.85', alpha=0.55, lw=0,
                     label='40 局的噪声幅度 (±15.5 点)')
    ax2.set_xscale('log')
    ax2.set_xlim(1.6e5, 6e7)
    ax2.set_ylim(-70, 45)
    ax2.set_xlabel('累计训练量（半回合）')
    ax2.set_ylabel('守方 − 攻方（百分点）')
    ax2.grid(alpha=0.25, which='both')
    ax2.legend(fontsize=8, loc='lower left')
    ax2.set_title('攻守差的符号会翻转：正=守方更强', fontsize=11)

    # ---- independent probe: self-play -------------------------------
    ax3 = fig.add_subplot(gs[1, 1])
    labels = [s[2] for s in SELFPLAY]
    keys = ['攻方胜', '守方胜', '和棋']
    colours = {'攻方胜': '#e8710a', '守方胜': '#188038', '和棋': '#9aa0a6'}
    x = np.arange(len(SELFPLAY))
    bottom = np.zeros(len(SELFPLAY))
    for k in keys:
        vals = np.array([s[1].get(k, 0) for s in SELFPLAY], dtype=float)
        ax3.bar(x, vals, 0.55, bottom=bottom, color=colours[k], label=k)
        for xi, (b, v) in enumerate(zip(bottom, vals)):
            if v >= 3:
                ax3.text(xi, b + v / 2, '%.0f' % v, ha='center', va='center',
                         fontsize=9, color='white', fontweight='bold')
        bottom += vals
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=9)
    ax3.set_ylabel('局数（64 局自对弈）')
    ax3.set_ylim(0, 72)
    ax3.grid(axis='y', alpha=0.25)
    ax3.legend(fontsize=8.5, ncol=3, loc='upper center')
    ax3.set_title('独立佐证：自对弈里攻守胜负也换了方向', fontsize=11)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, 'role-split.png')
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    print('wrote %s' % path)

    for hm, it, rows in points:
        bits = ['iter %-5d hm %9s' % (it, format(hm, ','))]
        for opp in ('greedy1', 'v5-depth2'):
            if opp in rows:
                a, d, n, an, dn = rows[opp]
                bits.append('%s 攻%.2f/守%.2f (差%+.2f)' % (opp, a, d, d - a))
        print('  ' + '  '.join(bits))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
