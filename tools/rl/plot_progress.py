"""Score over training volume, across the three model generations.

Every point comes from a report produced with the same evaluation protocol
(80 games, seed 777, 40 as attacker and 40 as defender), so they are directly
comparable.  The x axis is cumulative half-moves, which is the only axis that
puts the three runs - which used different batch sizes and different reward
terms - on a common scale.

    python -m tools.rl.plot_progress
"""

import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from . import paths

#: (label, eval report, iterations, half-moves per iteration, marker)
#: the same report file may hold several opponents; missing ones are skipped
SERIES = [
    ('修复前 ppo-base', [
        ('mid62.json', 62, 4096),
        ('mid.json', 149, 4096),
        ('it349.json', 349, 4096),
        ('it650.json', 649, 4096),
        ('it1100.json', 1099, 4096),
    ], '#9aa0a6', 'o'),
    ('修复后 ppo-fixed', [
        ('fixed2000.json', 1999, 4096),
    ], '#1a73e8', 's'),
    ('本轮 ppo-v2', [
        ('v2-777.json', 2137, 16384),
    ], '#d93025', '*'),
]

#: depth-2 was measured on its own small reports for the oldest model
EXTRA = {
    '修复前 ppo-base': [('ref.json', 349, 4096, 'v5-depth2'),
                        ('base-depth2.json', 1099, 4096, 'v5-depth2')],
}

OPPONENTS = ['random', 'greedy1', 'v5-depth1', 'v5-depth2']
COLORS = {'random': '#1f77b4', 'greedy1': '#2ca02c',
          'v5-depth1': '#ff7f0e', 'v5-depth2': '#9467bd'}
LABEL_CN = {'random': '随机', 'greedy1': '1-ply 贪心',
            'v5-depth1': 'V5 深度1', 'v5-depth2': 'V5 深度2'}


def load(eval_dir, name):
    path = os.path.join(eval_dir, name)
    if not os.path.exists(path):
        return {}
    with open(path, encoding='utf-8') as fh:
        data = json.load(fh)
    out = {}
    for opp, row in (data.get('opponents') or {}).items():
        key = opp.split(os.sep)[-2] if os.sep in opp else opp
        out[key] = row
    return out


def collect(eval_dir):
    """``{generation: {opponent: [(half_moves, total, atk, def, games)]}}``."""
    table = {}
    for label, reports, colour, marker in SERIES:
        for name, it, per in reports:
            rows = load(eval_dir, name)
            for opp, row in rows.items():
                table.setdefault(label, {}).setdefault(opp, []).append(
                    (it * per, row['score_rate'] * 100,
                     row['attack_rate'] * 100, row['defend_rate'] * 100,
                     row['games']))
    for label, reports in EXTRA.items():
        for name, it, per, opp in reports:
            row = load(eval_dir, name).get(opp)
            if row is None:
                continue
            table.setdefault(label, {}).setdefault(opp, []).append(
                (it * per, row['score_rate'] * 100, row['attack_rate'] * 100,
                 row['defend_rate'] * 100, row['games']))
    for label in table:
        for opp in table[label]:
            table[label][opp].sort()
    return table


def load_metrics(path):
    rows = {}
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if line:
                r = json.loads(line)
                rows[int(r['iter'])] = r
    seq = [rows[k] for k in sorted(rows)]
    return {k: np.array([r.get(k, 0) for r in seq]) for k in seq[0]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--eval-dir', default=str(paths.OUT_ROOT / 'eval'))
    ap.add_argument('--run', default='ppo-v2')
    ap.add_argument('--out', default=str(paths.OUT_ROOT / 'plots'))
    args = ap.parse_args(argv)

    table = collect(args.eval_dir)
    m = load_metrics(str(paths.OUT_ROOT / args.run / 'metrics.jsonl'))

    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    fig = plt.figure(figsize=(15, 11), dpi=130)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.30, wspace=0.22)

    # ---- score vs training volume -----------------------------------
    ax = fig.add_subplot(gs[0, :])
    styles = {label: (colour, marker) for label, _, colour, marker in SERIES}
    for label in table:
        colour, marker = styles[label]
        for opp in OPPONENTS:
            pts = table[label].get(opp)
            if not pts:
                continue
            x = [p[0] for p in pts]
            y = [p[1] for p in pts]
            size = 15 if marker == '*' else 8
            ax.plot(x, y, marker=marker, ms=size, color=COLORS[opp],
                    mfc=colour, mec=COLORS[opp], mew=1.8, lw=0,
                    label=LABEL_CN[opp] if label == SERIES[0][0] else None)
        # link the generations of the same opponent with a faint guide line
        for opp in OPPONENTS:
            xs = [table[l][opp][-1][0] for l in table if opp in table[l]]
            ys = [table[l][opp][-1][1] for l in table if opp in table[l]]
            if len(xs) > 1:
                ax.plot(xs, ys, color=COLORS[opp], lw=1.4, ls=':', alpha=0.55)

    for label in table:
        colour, marker = styles[label]
        last = max(p[0] for opp in table[label] for p in table[label][opp])
        ax.axvspan(last * 0.9, last * 1.15, color=colour, alpha=0.05, lw=0)

    for label in ('修复后 ppo-fixed', '本轮 ppo-v2'):
        if label in table:
            pts = table[label]['v5-depth2'][-1]
            ax.annotate('%.1f' % pts[1], (pts[0], pts[1]),
                        textcoords='offset points', xytext=(0, 12),
                        ha='center', fontsize=10, color=COLORS['v5-depth2'],
                        fontweight='bold')

    ax.axhline(90, color='#1f77b4', ls=':', lw=1.0, alpha=0.6)
    ax.axhline(60, color='#2ca02c', ls=':', lw=1.0, alpha=0.6)
    ax.text(2.2e5, 91, '门控 90%', fontsize=8, color='#1f77b4')
    ax.text(2.2e5, 61, '门控 60%', fontsize=8, color='#2ca02c')
    ax.set_xscale('log')
    ax.set_xlim(1.8e5, 6e7)
    ax.set_ylim(-4, 108)
    ax.set_xlabel('累计训练量（半回合，对数轴）')
    ax.set_ylabel('得分率（%，换边，攻守各半）')
    ax.grid(alpha=0.25, which='both')
    ax.legend(loc='lower right', fontsize=9)
    ax.set_title('得分率随训练量的变化：三代模型，同一评测协议（80 局、seed 777）\n'
                 '（点＝实测；彩色虚线只是把三代之间连起来看趋势，三代配置不同，不是一次连续训练）',
                 fontsize=12, pad=10)

    # ---- learning curves of this run --------------------------------
    ax2 = fig.add_subplot(gs[1, 0])
    it = m['iter']
    ax2.plot(it, m['entropy'], color='#ff7f0e', lw=1.0, label='策略熵')
    ax2.set_xlabel('迭代')
    ax2.set_ylabel('策略熵', color='#ff7f0e')
    ax2.tick_params(axis='y', colors='#ff7f0e')
    ax2.grid(alpha=0.25)
    ax2b = ax2.twinx()
    ax2b.plot(it, m['value'], color='#17becf', lw=0.8, alpha=0.8, label='价值损失')
    ax2b.set_ylabel('价值损失 (MSE)', color='#17becf')
    ax2b.tick_params(axis='y', colors='#17becf')
    ax2.set_title('本轮学习动态：熵 4.24 → 0.61', fontsize=11)

    # ---- attack / defence split, three generations -------------------
    ax3 = fig.add_subplot(gs[1, 1])
    gens = [l for l, _, _, _ in SERIES if l in table]
    width = 0.2
    x = np.arange(len(gens))
    for k, opp in enumerate(['greedy1', 'v5-depth1', 'v5-depth2']):
        atk = [table[g][opp][-1][2] for g in gens]
        dfd = [table[g][opp][-1][3] for g in gens]
        ax3.bar(x + (k - 1) * 2 * width - width / 2, atk, width,
                color=COLORS[opp], alpha=0.95, label='%s 执攻' % LABEL_CN[opp])
        ax3.bar(x + (k - 1) * 2 * width + width / 2, dfd, width,
                color=COLORS[opp], alpha=0.45, hatch='//',
                label='%s 执守' % LABEL_CN[opp])
    ax3.set_xticks(x)
    ax3.set_xticklabels(gens, fontsize=9)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel('得分率（%）')
    ax3.grid(axis='y', alpha=0.25)
    ax3.legend(fontsize=7.5, ncol=3, loc='upper center', framealpha=0.9,
               title='实心 = 执攻　斜纹 = 执守', title_fontsize=8)
    ax3.set_title('攻守分拆（对三个非随机对手）', fontsize=11)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, 'progress-curve.png')
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    print('wrote %s' % path)

    for label in table:
        line = ['%-16s' % label]
        for opp in OPPONENTS:
            pts = table[label].get(opp)
            line.append('%s=%s' % (opp, '/'.join('%.0f' % p[1] for p in pts) if pts else '-'))
        print('  '.join(line))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
