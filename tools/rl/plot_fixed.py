"""Plots for the fixed 2000-iteration run: learning curves and score comparison.

    python -m tools.rl.plot_fixed --run ppo-fixed \
        --old <eval>/baseline-314159.json --new <eval>/fixed-314159.json

Writes one PNG with three panels: scores per opponent (old vs new, split by
role), the learning curves, and the throughput.
"""

import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from . import paths

OLD_COLOR = '#9aa0a6'
NEW_COLOR = '#1a73e8'
ATK_COLOR = '#e8710a'
DEF_COLOR = '#188038'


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


def load_eval(paths_):
    out = {}
    for tag, path in paths_.items():
        with open(path, encoding='utf-8') as fh:
            data = json.load(fh)
        for opp, row in data['opponents'].items():
            key = opp.split(os.sep)[-2] if os.sep in opp else opp
            out.setdefault(key, {})[tag] = row
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='ppo-fixed')
    ap.add_argument('--old', default=str(paths.OUT_ROOT / 'eval' / 'baseline2-314159.json'))
    ap.add_argument('--old-aux', nargs='*', default=[
        str(paths.OUT_ROOT / 'eval' / 'baseline-314159.json')])
    ap.add_argument('--new', default=str(paths.OUT_ROOT / 'eval' / 'fixed2-314159.json'))
    ap.add_argument('--new-aux', nargs='*', default=[
        str(paths.OUT_ROOT / 'eval' / 'fixed-314159.json')])
    ap.add_argument('--out', default=str(paths.OUT_ROOT / 'plots'))
    args = ap.parse_args(argv)

    m = load_metrics(str(paths.OUT_ROOT / args.run / 'metrics.jsonl'))

    old = load_eval({'old': args.old})
    for extra in args.old_aux:
        if os.path.exists(extra):
            for opp, v in load_eval({'old': extra}).items():
                old.setdefault(opp, {}).update(v)
    new = load_eval({'new': args.new})
    for extra in args.new_aux:
        if os.path.exists(extra):
            for opp, v in load_eval({'new': extra}).items():
                new.setdefault(opp, {}).update(v)

    order = [o for o in ('random', 'greedy1', 'v5-depth1', 'v5-depth2') if o in new]
    label_cn = {'random': '随机', 'greedy1': '1-ply 贪心',
                'v5-depth1': 'V5 深度1', 'v5-depth2': 'V5 深度2'}

    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    fig = plt.figure(figsize=(15, 11), dpi=130)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.85], hspace=0.30, wspace=0.20)

    # ---- scores -----------------------------------------------------
    ax = fig.add_subplot(gs[0, :])
    x = np.arange(len(order))
    w = 0.34
    old_total = [old[o]['old']['score_rate'] * 100 for o in order]
    new_total = [new[o]['new']['score_rate'] * 100 for o in order]
    b1 = ax.bar(x - w / 2, old_total, w, color=OLD_COLOR, label='修复前（1099 轮）')
    b2 = ax.bar(x + w / 2, new_total, w, color=NEW_COLOR, label='修复后（2000 轮）')
    for bars, vals in ((b1, old_total), (b2, new_total)):
        for rect, v in zip(bars, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, '%.1f' % v,
                    ha='center', fontsize=9,
                    color=rect.get_facecolor(), fontweight='bold')
    for i, o in enumerate(order):
        a_old = old[o]['old']['attack_rate'] * 100
        a_new = new[o]['new']['attack_rate'] * 100
        d_old = old[o]['old']['defend_rate'] * 100
        d_new = new[o]['new']['defend_rate'] * 100
        ax.annotate('攻 %.0f→%.0f\n守 %.0f→%.0f' % (a_old, a_new, d_old, d_new),
                    (i, min(old_total[i], new_total[i]) * 0.5), ha='center',
                    fontsize=8, color='0.25',
                    bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='0.8', alpha=0.9))
    ax.axhline(60, color='#d93025', ls=':', lw=1.2)
    ax.axhline(90, color='#1a73e8', ls=':', lw=1.2, alpha=0.6)
    ax.text(len(order) - 0.45, 91, '门控 90%（随机）', fontsize=8, color='#1a73e8', ha='right')
    ax.text(len(order) - 0.45, 61, '门控 60%（1-ply）', fontsize=8, color='#d93025', ha='right')
    ax.set_xticks(x)
    ax.set_xticklabels([label_cn[o] for o in order])
    ax.set_ylabel('得分率（%，换边，攻守各半）')
    ax.set_ylim(0, 112)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(loc='upper left', fontsize=9)
    ax.set_title('重新审视：同一组 80 个随机开局、攻守各 40 局（深度 2 上限 400 手）',
                 fontsize=12, pad=8)

    # ---- learning curves --------------------------------------------
    ax2 = fig.add_subplot(gs[1, 0])
    it = m['iter']
    ax2.plot(it, m['entropy'], color='#ff7f0e', lw=1.0, label='策略熵')
    ax2.set_xlabel('迭代')
    ax2.set_ylabel('策略熵', color='#ff7f0e')
    ax2.tick_params(axis='y', colors='#ff7f0e')
    ax2.grid(alpha=0.25)
    ax2b = ax2.twinx()
    ax2b.plot(it, m['value'], color='#17becf', lw=1.0, label='价值损失')
    ax2b.set_ylabel('价值损失 (MSE)', color='#17becf')
    ax2b.tick_params(axis='y', colors='#17becf')
    ax2.set_title('学习动态：熵 4.25 → 0.62，价值损失稳定在 0.15', fontsize=11)

    # ---- learning rate + clip fraction ------------------------------
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(it, m['lr'] * 1e4, color='#6a4c93', lw=1.6, label='学习率 ×1e-4')
    ax3.set_xlabel('迭代')
    ax3.set_ylabel('学习率 (×1e-4)', color='#6a4c93')
    ax3.tick_params(axis='y', colors='#6a4c93')
    ax3.grid(alpha=0.25)
    ax3b = ax3.twinx()
    ax3b.plot(it, m['clipfrac'], color='#c0392b', lw=0.7, alpha=0.55, label='裁剪比例')
    ax3b.set_ylabel('PPO 裁剪比例', color='#c0392b')
    ax3b.tick_params(axis='y', colors='#c0392b')
    ax3.set_title('学习率线性衰减到 3e-5；裁剪比例稳定在 0.1–0.3', fontsize=11)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, 'fixed-run-review.png')
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    print('wrote %s' % path)

    for o in order:
        print('%-10s old %.1f%% (A %.1f / D %.1f)  new %.1f%% (A %.1f / D %.1f)'
              % (o,
                 old[o]['old']['score_rate'] * 100, old[o]['old']['attack_rate'] * 100,
                 old[o]['old']['defend_rate'] * 100,
                 new[o]['new']['score_rate'] * 100, new[o]['new']['attack_rate'] * 100,
                 new[o]['new']['defend_rate'] * 100))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
