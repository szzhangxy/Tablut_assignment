"""Plot the stage-1 training curve: strength over time, and what drove it.

Two data sources are merged:

* ``<run>/metrics.jsonl`` - per-iteration training statistics (entropy, value
  loss, timings).  A resumed run appends to the same file, so repeated
  iterations keep the *later* record.
* ``eval/*.json`` - the independent staged evaluations, each tagged with the
  ``meta.iteration`` of the checkpoint it measured.  Those are the only points
  that carry a real score rate.

    python -m tools.rl.plot_training --run ppo-base --out <rl-work>/plots
"""

import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from . import paths

CURRICULUM_START = 150      # iterations: rule-opponent share starts ramping here
CURRICULUM_RAMP = 400
P_RULE_START = 0.10
P_RULE_FINAL = 0.40

GATE_RANDOM = 0.90
GATE_ONEPLY = 0.60


def load_metrics(path):
    rows = {}
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows[int(row['iter'])] = row          # later records win
    return [rows[k] for k in sorted(rows)]


def load_evals(eval_dir, prefix=None):
    """``{opponent: [(iteration, score_rate, games)]}`` from the report files.

    ``prefix`` restricts the scan to stage-1 reports (``mid*``/``it*``/``ref``):
    the style and ablation reports live in the same directory but belong to
    *different* checkpoints, and mixing them in would bend the curve.
    """
    series = {}
    if not os.path.isdir(eval_dir):
        return series
    for name in sorted(os.listdir(eval_dir)):
        if not name.endswith('.json'):
            continue
        if prefix and not any(name.startswith(p) for p in prefix):
            continue
        with open(os.path.join(eval_dir, name), encoding='utf-8') as fh:
            data = json.load(fh)
        meta = data.get('meta') or {}
        it = meta.get('iteration')
        if it is None:
            continue
        for opp, row in (data.get('opponents') or {}).items():
            key = opp.split(os.sep)[-2] if os.sep in opp else opp
            if key.startswith('model:'):
                continue
            series.setdefault(key, []).append(
                (int(it), float(row['score_rate']), int(row['games'])))
    for key in series:
        series[key].sort()
    return series


def p_rule_at(it):
    if it < CURRICULUM_START:
        return P_RULE_START
    frac = min(1.0, (it - CURRICULUM_START) / float(CURRICULUM_RAMP))
    return P_RULE_START + (P_RULE_FINAL - P_RULE_START) * frac


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='ppo-base')
    ap.add_argument('--eval-dir', default=None)
    ap.add_argument('--eval-prefix', nargs='*',
                    default=['mid', 'it', 'ref', 'base-depth2'],
                    help='only reports whose filename starts with one of these')
    ap.add_argument('--out', default=None)
    ap.add_argument('--title', default=None)
    args = ap.parse_args(argv)

    run_dir = paths.OUT_ROOT / args.run
    metrics = load_metrics(str(run_dir / 'metrics.jsonl'))
    evals = load_evals(args.eval_dir or str(paths.OUT_ROOT / 'eval'),
                       prefix=args.eval_prefix or None)
    if not metrics:
        raise SystemExit('no metrics at %s' % (run_dir / 'metrics.jsonl'))

    out_dir = args.out or str(paths.OUT_ROOT / 'plots')
    os.makedirs(out_dir, exist_ok=True)

    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    it = np.array([r['iter'] for r in metrics])
    games = np.array([r['games'] for r in metrics])
    ent = np.array([r['entropy'] for r in metrics])
    val = np.array([r['value'] for r in metrics])
    col = np.array([r.get('collect_sec', 0) for r in metrics])
    upd = np.array([r.get('update_sec', 0) for r in metrics])

    fig = plt.figure(figsize=(14, 10), dpi=130)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.32, wspace=0.22)

    # ---- top: strength over time ------------------------------------
    ax = fig.add_subplot(gs[0, :])
    ax2 = ax.twinx()
    grid_it = np.arange(int(it.min()), int(it.max()) + 1)
    ax2.fill_between(grid_it, [p_rule_at(x) for x in grid_it], color='0.75',
                     alpha=0.35, linewidth=0, label='规则对手份额（右轴）')
    ax2.set_ylim(0, 0.55)
    ax2.set_ylabel('规则对手占比', color='0.45')
    ax2.tick_params(axis='y', colors='0.45')

    colors = {'random': '#1f77b4', 'greedy1': '#d62728', 'v5-depth1': '#2ca02c',
              'v5-depth2': '#9467bd'}
    label_cn = {'random': 'vs 随机', 'greedy1': 'vs 1-ply 贪心',
                'v5-depth1': 'vs v5 深度1', 'v5-depth2': 'vs v5 深度2'}
    for opp in ('random', 'greedy1', 'v5-depth1', 'v5-depth2'):
        pts = evals.get(opp)
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ns = [p[2] for p in pts]
        small = min(ns) < 20
        ax.plot(xs, ys, 'o-' if not small else 'o--', color=colors[opp],
                linewidth=2.0 if not small else 1.3, markersize=8 if not small else 6,
                markerfacecolor='white' if small else colors[opp],
                label='%s%s' % (label_cn[opp], '（小样本）' if small else ''))
        for x, y, n in zip(xs, ys, ns):
            # keep the last two series apart: their endpoints nearly coincide
            dx, dy = ((6, -16) if opp == 'greedy1' else
                      (14, 4) if opp == 'v5-depth1' else (0, 9))
            ax.annotate('%.1f%%' % (y * 100), (x, y), textcoords='offset points',
                        xytext=(dx, dy), ha='center', fontsize=8.5,
                        color=colors[opp])

    ax.axhline(GATE_RANDOM, color='#1f77b4', linestyle=':', linewidth=1.2, alpha=0.8)
    ax.axhline(GATE_ONEPLY, color='#d62728', linestyle=':', linewidth=1.2, alpha=0.8)
    ax.text(it.min() + 8, GATE_RANDOM + 0.015, '门控线 90%', color='#1f77b4', fontsize=9)
    ax.text(it.min() + 8, GATE_ONEPLY + 0.015, '门控线 60%', color='#d62728', fontsize=9)
    ax.axvline(CURRICULUM_START, color='0.35', linestyle='--', linewidth=1.4)
    ax.text(CURRICULUM_START + 6, 0.03, '课程起点：规则对手 10%→40%',
            rotation=90, fontsize=9, color='0.3', va='bottom')

    ax.set_ylim(-0.03, 1.08)
    ax.set_xlim(it.min() - 20, it.max() + 40)
    ax.set_xlabel('训练迭代')
    ax.set_ylabel('得分率（换边，攻守各半）')
    ax.grid(alpha=0.25)
    ax.legend(loc='center right', fontsize=9, framealpha=0.9)
    ax.set_title(args.title or '阶段 1 强化学习模型：棋力成长曲线（%s）' % args.run,
                 fontsize=13, pad=10)
    top = ax.twiny()
    top.set_xlim(ax.get_xlim())
    ticks = np.linspace(it.min(), it.max(), 6).round().astype(int)
    game_at = lambda x: float(np.interp(x, it, games))
    top.set_xticks(ticks)
    top.set_xticklabels(['%dk' % (game_at(t) / 1000.0) for t in ticks], fontsize=8.5)
    top.set_xlabel('累计对局数', fontsize=9, labelpad=6)

    # ---- bottom-left: policy entropy and value loss -----------------
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(it, ent, color='#ff7f0e', linewidth=1.2, label='策略熵')
    ax3.set_xlabel('训练迭代')
    ax3.set_ylabel('策略熵', color='#ff7f0e')
    ax3.tick_params(axis='y', colors='#ff7f0e')
    ax3.axvline(CURRICULUM_START, color='0.35', linestyle='--', linewidth=1.2)
    ax3.grid(alpha=0.25)
    ax3b = ax3.twinx()
    ax3b.plot(it, val, color='#17becf', linewidth=1.2, label='价值损失')
    ax3b.set_ylabel('价值损失 (MSE)', color='#17becf')
    ax3b.tick_params(axis='y', colors='#17becf')
    ax3.set_title('学习动态：策略熵 4.25 → 2.0；价值损失在 0.1–0.3 波动', fontsize=11)
    lines = ax3.get_lines()[:1] + ax3b.get_lines()[:1]
    ax3.legend(lines, ['策略熵', '价值损失'], loc='upper right', fontsize=9)

    # ---- bottom-right: throughput -----------------------------------
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.stackplot(it, col, upd, colors=['#8c564b', '#c7c7c7'],
                  labels=['采样（对局推进）', '梯度更新'], alpha=0.85)
    ax4.set_xlabel('训练迭代')
    ax4.set_ylabel('每迭代耗时 (s)')
    half = np.array([r['half_moves'] for r in metrics])
    ax4.set_title('吞吐：约 %.0f 半回合/秒' % (
        float(half[-1] - half[0]) / max(1e-6, float(np.sum(col + upd)))),
        fontsize=11)
    ax4.grid(alpha=0.25)
    ax4.legend(loc='upper left', fontsize=9)

    path = os.path.join(out_dir, 'training-curve-%s.png' % args.run)
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    print('wrote %s' % path)

    # a compact text summary next to the figure, so the numbers are quotable
    summ = []
    for opp, pts in sorted(evals.items()):
        for x, y, n in pts:
            summ.append({'iteration': x, 'opponent': opp, 'score_rate': y,
                         'games': n})
    print(json.dumps(summ, indent=1, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
