"""Build the V4 single-factor optimization candidates from the frozen baseline.

冻结基线是 ``bots/versions/zdh-v4-search/TeamXX.py``（SHA-256 见 ``BASE_SHA``，
与 ``experiments/tune_v4_weights.py``、``docs/zdh-v4-results.md`` 记录的冻结源
一致）。本脚本**不复制正文**：每个候选都是在冻结源码上按严格锚点做最小替换后
得到的、可独立提交的单文件 ``TeamXX.py``。

单因素清单（一个候选只动一件事，``arena.py`` 直接跑换边配对）::

    zdh-v4-opt-pvs          只开 PVS（后续根候选零窗探测，失败再全窗复搜）
    zdh-v4-opt-fullorder    仅全量排序（关闭分阶段 MovePicker，回到一次全排序）
    zdh-v4-opt-stop         动态停搜独立候选：下一层预计耗时按保守系数低估，因而更容易
                            再开一层；硬截止表达式原样保留
    zdh-v4-opt-nosample     关闭根节点抽样（时间预算不变）
    zdh-v4-opt-exactsample  仅真同分抽样（SAMPLE_DELTA = 0，窗口能证明同分）
    zdh-v4-opt-c2def        只开 C2 守方阶段评价
    zdh-v4-opt-c2role       按执棋角色切**现有静态项**权重（执攻封路 / 执守机动与护卫）
    zdh-v4-opt-mlorder      冻结 V4 + 既有 ``MoveOrderModel`` 的根节点排序

奇偶步号修复候选（docs/zdh-v4-round2-plan.txt §3 T0，版本号沿用计划）::

    zdh-v4-plyfix                 只修 Player._game_ply 的奇偶偏移
    zdh-v4-opt-fullorder-plyfix   plyfix 上再关掉分阶段 MovePicker（相对 plyfix 的唯一变化）

``_game_ply`` 用 ``_opening_plies + 2 * _moves[side] + offset`` 重建"这一手是第几
半回合"，供 ``SAMPLE_MAX_PLY`` 抽样窗口使用。冻结版的 offset 恒为
``1 if side else 2``，隐含假设"续赛第一手是攻方"；当前缀为奇数时（守方先续赛）
两个角色的 offset 互换，步号整体错 1。修复后 offset 由"前缀结束后轮到谁"决定：
偶数前缀轮到攻方，奇数前缀轮到守方。候选只有这一处改动，抽样开关、剪枝、评价与
时间控制全部保持冻结版语义。

监督排序候选的模型代码**从既有实现摘取**（``bots/versions/zdh-v4-ml/TeamXX.py``
的 ``FEATURE_NAMES`` / ``model_features`` / ``MoveOrderModel`` 与方法块），按锚点
整块搬进冻结基线，所以特征契约与 ``tools/ml/train_ordering.py`` 完全一致；不沿用
那份同时打开了阶段评价的候选配置（本候选的阶段评价开关仍是冻结版的 ``False``）。
接入点只有一个：**根节点走法列表的纯置换**。同分决策、抽样、安全网、终局判定与
时间预算一律保持冻结版语义；权重缺失、损坏或特征不符时 ``MoveOrderModel.load()``
只置 ``reason``，玩家继续走纯搜索。

用法::

    py -3.12 -B experiments/build_v4_optimization.py
    py -3.12 -B experiments/build_v4_optimization.py --check          # 只校验，不写盘
    py -3.12 -B experiments/build_v4_optimization.py --only pvs stop # 只生成两个

开局口径：搜索类候选的筛选**只用偶数半回合开局**。冻结基线的 ``_game_ply`` 用
``_opening_plies + 2 * moves + (1 if side else 2)`` 重建手数，混合奇偶开局时下标
有偏差；偶数开局结束后仍由攻方先续赛，偏差不出现。冻结库 ``experiments/openings.json``
的 40 个开局（含 standard）本来就全是偶数半回合，所以单因素对照直接用它即可，
不需要再过滤；``--opening-book`` 会把传入库的偶/奇分层打印出来，方便 Codex 把奇数
开局安排到开局专项批次里（arena 的开局库校验按库内 ``generator.count`` 核对条数，
因此 ``openings-release-60.json`` / ``openings-mixed-60.json`` 这类 60 条新库可以直接
用 ``--opening-set`` 传入）。``zdh-v4-plyfix`` 与 ``zdh-v4-opt-fullorder-plyfix``
修掉这个偏差后，偶数与混合库都能直接跑。

退出码：0 生成/校验通过；1 锚点或基线校验失败；2 参数错误。

本脚本不会修改 ``bots/versions/manifest.json``（与 ``tools/ml/profile_prototypes.py``
同一约定）：它把可以直接粘贴的 manifest 条目与 arena 命令打印出来。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys


SCHEMA_VERSION = 1
ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ROOT / "bots" / "versions"

BASE_ID = "zdh-v4-search"
BASE_FILE = VERSIONS / BASE_ID / "TeamXX.py"
# 冻结基线在 tune_v4_weights.py / 结果文档里记录的 SHA-256；基线不可信时拒绝生成。
BASE_SHA = "4a3c481bf423ae538c025ddaceb64cbde3cc2c3df1f229416c96d806985dd945"
BASE_NAME = "zdh-v4-search"

ML_ID = "zdh-v4-ml"
ML_FILE = VERSIONS / ML_ID / "TeamXX.py"

OUT_ROOT = VERSIONS
SUMMARY = ROOT / "data" / "v4-opt" / "candidates.json"

# 每个候选都必须保留的战术/预算保证。生成后会逐条核对，缺一条就报错。
SAFETY_MARKERS = (
    "find_immediate_win(",
    "first_safe_move(",
    "is_instant_loss(",
    "best_score >= MATE_BOUND or best_score <= -MATE_BOUND",
    "hard_deadline = start + min(pool_left, alloc * self.hard_deadline_share)",
    "if engine.undo:",
    "self._history[side].add(engine.key(side))",
)


class AnchorError(ValueError):
    """锚点不唯一或缺失：宁可失败，也不生成来路不明的候选。"""


class Patch:
    """One replacement with a strict uniqueness contract.

    ``regex=True`` anchors the pattern per line (``re.MULTILINE``), so a constant
    assignment is matched by name and value instead of by its column padding;
    ``replacement`` may use ``\\g<1>`` back-references.  Either way the number of
    matches must equal ``count`` exactly, or the build stops: a silently
    mismatched anchor would produce a candidate that is not the factor it claims.
    """

    __slots__ = ("needle", "replacement", "count", "regex", "why")

    def __init__(self, needle, replacement, count=1, regex=False, why=""):
        self.needle = needle
        self.replacement = replacement
        self.count = int(count)
        self.regex = bool(regex)
        self.why = why


class Candidate:
    __slots__ = ("suffix", "factor", "note", "patches", "needs_ml", "version")

    def __init__(self, suffix, factor, note, patches=(), needs_ml=False, version=None):
        self.suffix = suffix
        self.factor = factor
        self.note = note
        self.patches = tuple(patches)
        self.needs_ml = bool(needs_ml)
        # ``version`` 只在候选的版本号不是 ``zdh-v4-opt-<suffix>`` 时给出；
        # T0 要求的 ``zdh-v4-plyfix`` 就不带 ``opt-`` 前缀。
        self.version = version

    @property
    def version_id(self):
        return self.version or (CANDIDATE_PREFIX + self.suffix)


CANDIDATE_PREFIX = "zdh-v4-opt-"


# ---------------------------------------------------------------------------
# 跨候选共享的锚点（同一处替换不会被写成两份，避免候选之间漂移）
# ---------------------------------------------------------------------------

FULLORDER_PATCH = Patch(
    r"^    USE_MOVE_PICKER = True\b[^\n]*$",
    "    USE_MOVE_PICKER = False      # V4-opt single factor: full re-sort, no lazy stages",
    regex=True,
)

# 冻结版公式（原文）：return self._opening_plies + 2 * self._moves[side] + (1 if side else 2)
# 修复：offset 由"前缀结束后轮到谁"决定。计划里的变量名 opening_ends_on_attacker
# 与实际语义相反（偶数前缀的*最后一步*是守方，下一步才是攻方），这里按语义改名，
# 算术与计划完全一致。
PLYFIX_PATCH = Patch(
    r"^(\s*)return self\._opening_plies \+ 2 \* self\._moves\[side\] \+ \(1 if side else 2\)$",
    r"\g<1># V4-plyfix: the side that continues after the prefix is the side that did\n"
    r"\g<1># not move last.  Even prefixes end on a defender move (attacker first),\n"
    r"\g<1># odd prefixes end on an attacker move (defender first).\n"
    r"\g<1>attacker_moves_first = (self._opening_plies % 2 == 0)\n"
    r"\g<1>is_first_mover = (side == attacker_moves_first)\n"
    r"\g<1>offset = 1 if is_first_mover else 2\n"
    r"\g<1>return self._opening_plies + 2 * self._moves[side] + offset",
    regex=True,
)


# ---------------------------------------------------------------------------
# V5：自适应时间分配器（time_v5）
# ---------------------------------------------------------------------------

# 冻结版把单手时间锁在 0.60 s 附近，实测每方整局只花 5.2 s（60 s 上限的 9%），
# 平均完成深度停在 3.28 层。下面五个常量解开"三道自加锁"：SAFETY_MARGIN 12 → 4
# 把内部池从 48 s 扩到 56 s；MAX_MOVE_BUDGET 2.5 → 6 允许关键中盘冲深度 5；
# MAX_POOL_SHARE 0.20 → 0.22；开局限高由 6 手 1.5 s 收窄成 4 手 2.5 s。
TIMEV5_CONSTANT_PATCHES = (
    Patch(r"^    SAFETY_MARGIN = 12\.0$",
          "    SAFETY_MARGIN = 4.0            # V5: 56 s internal pool, 4 s referee reserve",
          regex=True),
    Patch(r"^    MAX_MOVE_BUDGET = 2\.5$",
          "    MAX_MOVE_BUDGET = 6.0          # V5: one key middlegame move may buy depth 5-6",
          regex=True),
    Patch(r"^    MAX_POOL_SHARE = 0\.20\b[^\n]*$",
          "    MAX_POOL_SHARE = 0.22           # V5: never spend more than 22 % of what is left",
          regex=True),
    Patch(r"^    OPENING_MOVES = 6$",
          "    OPENING_MOVES = 4              # V5: only the first 4 moves stay capped",
          regex=True),
    Patch(r"^    OPENING_CAP = 1\.5$",
          "    OPENING_CAP = 2.5              # V5: high enough for a deep first move\n"
          "    TAIL_RESERVE = 7.0             # V5: the last 7 s of the pool are never planned",
          regex=True),
)

# 冻结版的固定视界 ``EST_MOVES_PER_SIDE = 80.0`` 假设每局都跑满 160 半回合，于是每手
# 只能分到 pool/80 ≈ 0.6 s。这里换成按实测局长分布（每方 p50 13、p75 16、p90 21、
# p95 25 手）分段平滑的剩余手数估计，并留出 ``TAIL_RESERVE``：极端长局（历史最长
# 258 手、每方 129 手）会把池子真的花光，Phase 1 压力回放实测 57.95 s / 池底 0.0，
# 距裁判 60 s 只剩约 2 s，所以尾部保留必须参与分配，而不只是限制单手上限。
TIMEV5_HORIZON_PATCH = Patch(
    """        remaining_moves = self.est_moves_per_side - moves_played
        if remaining_moves < 4.0:
            remaining_moves = 4.0
        if remaining_moves > self.est_moves_per_side:
            remaining_moves = self.est_moves_per_side
        share = pool / remaining_moves
        cap = pool * self.max_pool_share""",
    """        # V5 tail reserve: the last TAIL_RESERVE seconds of the pool are never
        # planned into a move, and are never spent either.  Phase 1 stress on the
        # 258-ply record showed what a bare 56 s pool does: the side spends it in
        # full (57.95 s, pool floor 0.0) and ends ~2 s from the referee's 60 s
        # line, because ~15 ms of per-call overhead sits outside every deadline.
        # Keeping the reserve out of the plan bounds the worst case at
        # 56 - 7 + overhead, which is what the <= 53 s verification line needs.
        allowed = pool - self.TAIL_RESERVE
        if allowed <= 0.0:
            return self.min_search_budget if pool > self.min_search_budget else pool

        # V5 horizon: piecewise-smooth remaining-move estimate taken from the
        # measured game-length distribution (p50 13, p75 16, p90 21, p95 25 moves
        # per side).  EST_MOVES_PER_SIDE = 80 charged every single move for a
        # 160-ply worst case, which is what held the budget at 0.6 s and the
        # completed depth at 3.2 plies.
        if moves_played <= 15:
            remaining_moves = 24.0 - moves_played
        elif moves_played <= 30:
            remaining_moves = 18.0 - 0.5 * moves_played
            if remaining_moves < 8.0:
                remaining_moves = 8.0
        else:
            remaining_moves = 10.0

        share = allowed / remaining_moves
        cap = allowed * self.max_pool_share""",
    why="V5 adaptive allocator: piecewise horizon + emergency tail guard",
)

TIMEV5_PATCHES = TIMEV5_CONSTANT_PATCHES + (TIMEV5_HORIZON_PATCH, PLYFIX_PATCH)

# PVS 在深度 3.2 下没有剪枝空间兑现（80 局 51.25% 就是那次误判），单手涨到 ~2.3 s
# 后搜索进入深度 4–5，才轮到它把 48.5%–54.3% 的节点削减换成完成深度。
TIMEV5_PVS_PATCHES = TIMEV5_PATCHES + (
    Patch(r"^    USE_PVS = False\b[^\n]*$",
          "    USE_PVS = True               # V5: PVS pays off once a move buys depth 5+",
          regex=True),
)


# ---------------------------------------------------------------------------
# 单因素候选定义（锚点全部取自冻结源码的原文）
# ---------------------------------------------------------------------------

CANDIDATES = (
    Candidate(
        "pvs", "ordering.pvs",
        "只开 PVS：根与内节点后续走法先零窗探测，失败再全窗复搜",
        (Patch(r"^    USE_PVS = False\b[^\n]*$",
               "    USE_PVS = True               # V4-opt single factor: PVS on",
               regex=True),),
    ),
    Candidate(
        "fullorder", "ordering.full_sort",
        "仅全量排序：关闭分阶段 MovePicker，每个节点把所有合法步一次性排序",
        (FULLORDER_PATCH,),
    ),
    Candidate(
        "plyfix", "sampling.game_ply_parity",
        "只修 _game_ply 的奇偶偏移：奇数半回合前缀（守方先续赛）下抽样步号与实际手数一致",
        (PLYFIX_PATCH,),
        version="zdh-v4-plyfix",
    ),
    Candidate(
        "fullorder-plyfix", "ordering.full_sort+sampling.game_ply_parity",
        "叠加候选：plyfix 之上再关掉分阶段 MovePicker（相对 plyfix 的唯一变化是全量排序）",
        (FULLORDER_PATCH, PLYFIX_PATCH),
    ),
    Candidate(
        "stop", "time.next_depth_estimate",
        "动态停搜：下一层预计耗时按保守系数低估，更容易再搜一层；硬截止不变",
        (
            Patch(
                r"^(SOFT_DEADLINE_SHARE = 0\.85[^\n]*)$",
                r"\g<1>\n"
                "STOP_ESTIMATE_SHARE = 0.85       # V4-opt: deliberately low estimate (start more depths)",
                regex=True,
            ),
            Patch(
                r"^(\s*)if now \+ estimate <= self\.soft_deadline:$",
                r"\g<1>if now + estimate * STOP_ESTIMATE_SHARE <= self.soft_deadline:",
                regex=True,
            ),
        ),
    ),
    Candidate(
        "nosample", "sampling.off",
        "关闭根节点抽样（同一时间预算；只留搜索自己的走法）",
        (Patch(r"^    USE_ROOT_SAMPLING = True\b[^\n]*$",
               "    USE_ROOT_SAMPLING = False    # V4-opt single factor: sampling off",
               regex=True),),
    ),
    Candidate(
        "exactsample", "sampling.exact_ties",
        "仅真同分抽样：Δ=0，只有分差为 0 且窗口能证明精确的候选进池",
        (Patch(r"^SAMPLE_DELTA = 12\b[^\n]*$",
               "SAMPLE_DELTA = 0                 # V4-opt single factor: true exact ties only",
               regex=True),),
    ),
    Candidate(
        "c2def", "eval.defender_phase",
        "只开 C2 守方阶段评价（双逃路 + 城堡庇护），攻方阶段项保持关闭",
        (Patch(r"^    USE_DEFENDER_PHASE_EVAL = False\b[^\n]*$",
               "    USE_DEFENDER_PHASE_EVAL = True   # V4-opt single factor: defender terms only",
               regex=True),),
    ),
    Candidate(
        "c2role", "eval.role_switched",
        "按执棋角色切现有静态项权重：执攻加强封路，执守加强机动/护卫（阶段项不开）",
        (
            Patch(
                r"^(NET_DEPLOY = 14[^\n]*)$",
                r"\g<1>\n"
                "\n"
                "# V4-opt: role-fixed weights over the *existing static* terms.  The three\n"
                "# directions are the ones docs/zdh-v4-weight-tuning.md already screened;\n"
                "# whether combining them by role pays is what the single-factor batch measures.\n"
                "ROLE_TERM_WEIGHTS = {\n"
                "    # we are the attacker: keep the frozen mobility/escort, raise the lane blocker\n"
                "    True: {'LANE_BLOCK_ATTACKER': 40, 'KING_MOBILITY': 34, 'ADJ_DEFENDER': 12},\n"
                "    # we are the defender: keep the lane blocker, raise king mobility and escorts\n"
                "    False: {'LANE_BLOCK_ATTACKER': 24, 'KING_MOBILITY': 50, 'ADJ_DEFENDER': 24},\n"
                "}",
                regex=True,
            ),
            Patch(
                r"^    __slots__ = \('board', 'hash', 'a_count', 'd_count', 'k_count', 'king_sq',\n"
                r"\s*'undo', 'eval_attacker', 'eval_defender'\)$",
                "    __slots__ = ('board', 'hash', 'a_count', 'd_count', 'k_count', 'king_sq',\n"
                "                 'undo', 'eval_attacker', 'eval_defender',\n"
                "                 'w_lane_block', 'w_king_mobility', 'w_adj_defender')",
                regex=True,
            ),
            Patch(
                r"^(    def __init__\(self, codes=None, eval_attacker=True, eval_defender=True)(\):)$",
                r"\g<1>, role=None\g<2>",
                regex=True,
            ),
            Patch(
                r"^(        self\.eval_attacker = bool\(eval_attacker\)\n"
                r"        self\.eval_defender = bool\(eval_defender\))$",
                r"\g<1>\n"
                "        # V4-opt: settle the weight set once per engine, so the whole search\n"
                "        # tree of this move uses the weights of the side we actually play.\n"
                "        table = ROLE_TERM_WEIGHTS[True if role is None else bool(role)]\n"
                "        self.w_lane_block = table['LANE_BLOCK_ATTACKER']\n"
                "        self.w_king_mobility = table['KING_MOBILITY']\n"
                "        self.w_adj_defender = table['ADJ_DEFENDER']",
                regex=True,
            ),
            Patch(
                r"^(\s*)score -= ADJ_DEFENDER \* adjacent_defenders$",
                r"\g<1>score -= self.w_adj_defender * adjacent_defenders",
                regex=True,
            ),
            Patch(
                r"^(\s*)score -= KING_MOBILITY \* king_moves$",
                r"\g<1>score -= self.w_king_mobility * king_moves",
                regex=True,
            ),
            Patch(
                r"^(\s*)score \+= LANE_BLOCK_ATTACKER$",
                r"\g<1>score += self.w_lane_block",
                regex=True,
            ),
            Patch(
                r"^(    USE_DEFENDER_PHASE_EVAL = False)$",
                r"\g<1>\n"
                "    USE_ROLE_TERM_WEIGHTS = True   # V4-opt: static weight set follows the side we play",
                regex=True,
            ),
            Patch(
                r"^    def _new_engine\(self, codes\):$",
                "    def _new_engine(self, codes, side=None):",
                regex=True,
            ),
            Patch(
                r"^        return Engine\(codes, eval_attacker=self\.use_attacker_eval,\n"
                r"\s*eval_defender=self\.use_defender_eval\)$",
                "        if getattr(self, 'USE_ROLE_TERM_WEIGHTS', False) and side is not None:\n"
                "            # V4-opt single factor: pick the static weight set for our role.\n"
                "            return Engine(codes, eval_attacker=self.use_attacker_eval,\n"
                "                          eval_defender=self.use_defender_eval, role=side)\n"
                "        return Engine(codes, eval_attacker=self.use_attacker_eval,\n"
                "                      eval_defender=self.use_defender_eval)",
                regex=True,
            ),
            Patch(
                r"^(\s*)engine = self\._new_engine\(codes\)$",
                r"\g<1>engine = self._new_engine(codes, side)",
                count=2,
                regex=True,
            ),
        ),
    ),
    Candidate(
        "mlorder", "ordering.supervised_root",
        "冻结 V4 + 既有 MoveOrderModel：只置换根节点顺序，缺权重回退，不改同分决策",
        needs_ml=True,
    ),
    Candidate(
        "timev5", "time.adaptive_allocator+sampling.game_ply_parity",
        "V5 自适应时间分配器：分段局长视界 + 尾部保命，单手 0.6 s 提升到约 2.3 s",
        TIMEV5_PATCHES,
        version="zdh-v5-timev5",
    ),
    Candidate(
        "timev5pvs", "time.adaptive_allocator+ordering.pvs+sampling.game_ply_parity",
        "叠加候选：timev5 之上开 PVS，让深度 5+ 才兑现的剪枝红利变成完成深度",
        TIMEV5_PVS_PATCHES,
        version="zdh-v5-timepvs",
    ),
)


# ---------------------------------------------------------------------------
# Phase 3 候选：在 V5 之上叠角色隔离权重
# ---------------------------------------------------------------------------
# 补丁直接取自 ``c2role`` 那一份（同一 Python 对象），不复制文本：角色权重只有一处
# 定义，Phase 3 与 V4 单因素实验之间不会静默漂移。``c2role`` 的补丁全部落在
# ``evaluate()`` / ``Engine.__init__`` / ``_new_engine``，与 timev5 改的
# ``plan_budget`` 常量区和 ``_game_ply`` 互不相交，因此可以叠加。
#
# 注意：这几个补丁只在该候选**真被生成**时才生效；主线发布件 zdh-v5-release 不含它们。

_ROLE_PATCHES = next(item for item in CANDIDATES if item.suffix == "c2role").patches

CANDIDATES = CANDIDATES + (
    Candidate(
        "v5role",
        "time.adaptive_allocator+ordering.pvs+eval.role_switched+sampling.game_ply_parity",
        "Phase 3 叠加候选：timev5+PVS 之上按执棋方固定静态权重（执守抬 KING_MOBILITY/"
        "ADJ_DEFENDER，执攻抬 LANE_BLOCK_ATTACKER），Engine 初始化一次定死、搜索内不切换",
        TIMEV5_PVS_PATCHES + _ROLE_PATCHES,
        version="zdh-v5-role",
    ),
)


# ---------------------------------------------------------------------------
# 锚点替换
# ---------------------------------------------------------------------------

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def normalize_newlines(text):
    """Normalise CRLF/CR to LF before anchoring.

    The snapshot is a Windows checkout: ``read_bytes().decode()`` keeps ``\\r\\n``,
    and a per-line anchor written as ``...:$`` does not match a line that still
    ends in ``\\r``.  Anchors therefore run on LF text; ``write_candidate`` puts
    the checkout's own newline back, so the generated file keeps the base's EOL
    style and stays byte-comparable.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n")


def detect_newline(data):
    return "\r\n" if b"\r\n" in data else "\n"


def patch_source(source, patch, where):
    """Apply one patch; missing or repeated anchors are fatal."""
    if patch.regex:
        updated, found = re.subn(patch.needle, patch.replacement, source, flags=re.M)
        if found != patch.count:
            raise AnchorError(
                "%s: pattern matched %d time(s), expected %d: %r"
                % (where, found, patch.count, patch.needle))
        return updated
    found = source.count(patch.needle)
    if found != patch.count:
        raise AnchorError(
            "%s: anchor found %d time(s), expected %d: %r"
            % (where, found, patch.count, patch.needle[:80]))
    return source.replace(patch.needle, patch.replacement)


def render_candidate(base_source, candidate, patches):
    """Return the candidate source; assert the version tag and the safety markers."""
    code = base_source
    for index, patch in enumerate(patches):
        code = patch_source(code, patch, "%s patch %d" % (candidate.version_id, index + 1))
    tag = "VERSION_ID = '%s'" % BASE_NAME
    if code.count(tag) != 1:
        raise AnchorError("%s: VERSION_ID anchor is not unique" % candidate.version_id)
    code = code.replace(tag, "VERSION_ID = '%s'" % candidate.version_id, 1)
    return code


def check_safety_markers(code, version_id):
    problems = [marker for marker in SAFETY_MARKERS if marker not in code]
    if problems:
        raise AnchorError("%s: safety marker missing: %r" % (version_id, problems[0]))
    if not code.rstrip().endswith("# ==== End of file"):
        raise AnchorError("%s: candidate is not a complete standalone TeamXX.py"
                          % version_id)
    try:
        compile(code, version_id + ".py", "exec")
    except SyntaxError as error:
        raise AnchorError("%s: generated source does not compile: %s" % (version_id, error))
    return True


# ---------------------------------------------------------------------------
# 从既有 zdh-v4-ml 摘取模型模块（不手抄）
# ---------------------------------------------------------------------------

# 只用不带分隔线的一行做起点锚：数不清的破折号是最脆的锚点。
ML_MODULE_HEADER = "# Supervised root ordering (Stage 4A)"
ML_METHODS_HEADER = "    # -- Stage 4A: supervised root ordering"


def slice_block(source, start, end, label):
    """Cut a whole-line block ``source[start_line:end_line]``.

    ``start`` / ``end`` are unambiguous substrings; the block is expanded to full
    lines so the grafted code keeps its indentation and comments intact.
    """
    begin = source.find(start)
    if begin < 0:
        raise AnchorError("cannot find %s start anchor in the ML source" % label)
    begin = source.rfind("\n", 0, begin) + 1
    stop = source.find(end, begin + len(start))
    if stop < 0:
        raise AnchorError("cannot find %s end anchor in the ML source" % label)
    stop = source.rfind("\n", 0, stop) + 1
    block = source[begin:stop]
    if not block.strip():
        raise AnchorError("%s slice is empty" % label)
    return block


def ml_patches(ml_source):
    """Build the anchor patches that graft the existing model onto the frozen base."""
    module = slice_block(ml_source, ML_MODULE_HEADER,
                         "def position_key(codes, attacker_to_move):", "MoveOrderModel")
    methods = slice_block(ml_source, ML_METHODS_HEADER,
                          "    def _model_tiebreak(self, engine, side, scored, best_score):",
                          "model methods")
    for marker in ("FEATURE_NAMES = (", "MODEL_SCHEMA = 1", "MODEL_ENV = 'TEAMXX_WEIGHTS'",
                   "def model_features(", "class MoveOrderModel:", "def order("):
        if marker not in module:
            raise AnchorError("extracted model module is missing %r" % marker)
    for marker in ("def _default_weights_path", "def _model_order"):
        if marker not in methods:
            raise AnchorError("extracted model methods are missing %r" % marker)
    if "_model_tiebreak" in methods:
        raise AnchorError("the root-only candidate must not graft the tie-break helper")

    init_model = (
        "        # V4-opt: root-ordering model.  A missing / foreign / non-finite weight\n"
        "        # file only sets ``reason``; the search then runs exactly as the frozen base.\n"
        "        self.use_model_ordering = bool(\n"
        "            self.USE_MODEL_ORDERING if use_model_ordering is None else use_model_ordering)\n"
        "        self._model = MoveOrderModel(weights_path or self._default_weights_path())\n"
        "        if self.use_model_ordering:\n"
        "            self._model.load()\n"
        "        self._model_seconds = 0.0\n"
    )
    hook = (
        "        # V4-opt hook: a pure permutation of the root move list.  It cannot add,\n"
        "        # drop or re-score a move, so legality, budgets and tactics are untouched.\n"
        "        self.pre_order = None\n"
    )
    model_spec = (
        "        model_active = bool(self.use_model_ordering and self._model.active)\n"
        "        self._model_seconds = 0.0\n"
        "        spec['model'] = {\n"
        "            'enabled': bool(self.use_model_ordering),\n"
        "            'active': bool(self._model.active),\n"
        "            'reason': self._model.reason,\n"
        "            'file': os.path.basename(self._model.path) if self._model.path else None,\n"
        "            'meta': {key: self._model.meta.get(key)\n"
        "                     for key in ('depth', 'val_top1', 'samples_train')},\n"
        "            'seconds': 0.0,\n"
        "        }\n"
    )
    model_seconds = (
        "        # Root ordering only: the model never decides a tie by itself.\n"
        "        spec['model']['seconds'] = round(self._model_seconds, 6)\n"
    )
    return (
        Patch(
            "import math\nimport random as _random\nimport time\n",
            "import json\nimport math\nimport os\nimport random as _random\nimport time\n",
            why="the model loads a plain JSON weight file",
        ),
        Patch(
            "def position_key(codes, attacker_to_move):",
            module + "def position_key(codes, attacker_to_move):",
            why="graft the existing MoveOrderModel module verbatim",
        ),
        Patch(
            r"^(    USE_DEFENDER_PHASE_EVAL = False)$",
            r"\g<1>\n"
            "    # V4-opt: supervised root ordering (a pure permutation, nothing else).\n"
            "    USE_MODEL_ORDERING = True",
            regex=True,
        ),
        Patch(
            r"(use_attacker_eval=None,\n)(\s*)(use_defender_eval=None\):)",
            r"\1\2use_defender_eval=None, use_model_ordering=None,\n"
            r"\2weights_path=None):",
            regex=True,
        ),
        Patch(
            "        self.sample_delta = int(SAMPLE_DELTA)\n",
            init_model + "        self.sample_delta = int(SAMPLE_DELTA)\n",
        ),
        Patch(
            "        self.use_tt = bool(use_tt)\n",
            "        self.use_tt = bool(use_tt)\n" + hook,
        ),
        Patch(
            "        moves = order_moves(engine, engine.gen_moves(side), side, 0, root_move, (), hist)\n",
            "        moves = order_moves(engine, engine.gen_moves(side), side, 0, root_move, (), hist)\n"
            "        if self.pre_order is not None:\n"
            "            moves = list(self.pre_order(moves))\n",
        ),
        Patch(
            "    def _play(self, board, side):",
            methods + "    def _play(self, board, side):",
            why="graft the weight-file loader and root ordering helper verbatim",
        ),
        Patch(
            r"^(        search = AlphaBetaSearch\(engine, hard_deadline, self\._tt,\n"
            r"\s*use_picker=self\.use_picker, use_pvs=self\.use_pvs\))$",
            model_spec + r"\g<1>\n"
            "        if model_active:\n"
            "            search.pre_order = lambda moves: self._model_order(engine, side, moves)",
            regex=True,
        ),
        Patch(
            "        spec['sampling'] = sampling\n"
            "        if sampled is not None and sampled in legal:\n"
            "            best = sampled\n"
            "            spec['sampling']['applied'] = True\n",
            "        spec['sampling'] = sampling\n"
            "        if sampled is not None and sampled in legal:\n"
            "            best = sampled\n"
            "            spec['sampling']['applied'] = True\n" + model_seconds,
        ),
        Patch(
            r"^(\s*)'eval_flags': spec\.get\('eval_flags'\),$",
            r"\g<1>'eval_flags': spec.get('eval_flags'),\n"
            r"\g<1>'model': spec.get('model'),",
            regex=True,
        ),
    ), module, methods


# ---------------------------------------------------------------------------
# 构建
# ---------------------------------------------------------------------------

def read_base(path, expected_sha=BASE_SHA):
    path = Path(path)
    if not path.is_file():
        raise SystemExit("找不到冻结基线源码：%s" % path)
    data = path.read_bytes()
    digest = sha256_bytes(data)
    if expected_sha and digest != expected_sha:
        raise SystemExit(
            "基线 SHA-256 不是冻结值（%s…，期望 %s…）。冻结基线不允许被改写；"
            "确认是用另一份快照时加 --allow-base-sha-mismatch。"
            % (digest[:12], expected_sha[:12]))
    return normalize_newlines(data.decode("utf-8")), digest


def selected(candidates, only):
    if not only:
        return tuple(candidates)
    wanted = set(only)
    known = {candidate.suffix for candidate in candidates}
    unknown = wanted - known
    if unknown:
        raise SystemExit("未知候选：%s（可用：%s）"
                         % (", ".join(sorted(unknown)), ", ".join(sorted(known))))
    return tuple(candidate for candidate in candidates if candidate.suffix in wanted)


def build(base_path=BASE_FILE, ml_path=ML_FILE, out_root=OUT_ROOT, only=None,
          check=False, allow_base_sha_mismatch=False):
    """Generate (or verify) the candidates; returns the machine-readable summary."""
    base_source, base_digest = read_base(
        base_path, None if allow_base_sha_mismatch else BASE_SHA)
    newline = detect_newline(Path(base_path).read_bytes())
    chosen = selected(CANDIDATES, only)
    ml_source = None
    ml_digest = None
    if any(candidate.needs_ml for candidate in chosen):
        if not Path(ml_path).is_file():
            raise SystemExit("找不到既有监督排序实现：%s" % ml_path)
        raw = Path(ml_path).read_bytes()
        ml_source = normalize_newlines(raw.decode("utf-8"))
        ml_digest = sha256_bytes(raw)

    entries = []
    for candidate in chosen:
        if candidate.needs_ml:
            patches, module, methods = ml_patches(ml_source)
        else:
            patches, module, methods = candidate.patches, None, None
        code = render_candidate(base_source, candidate, patches)
        check_safety_markers(code, candidate.version_id)
        if newline != "\n":
            code = code.replace("\n", newline)
        payload = code.encode("utf-8")
        target = Path(out_root) / candidate.version_id / "TeamXX.py"
        entry = {
            "id": candidate.version_id,
            "factor": candidate.factor,
            "note": candidate.note,
            "path": str(target),
            "sha256": sha256_bytes(payload),
            "bytes": len(payload),
            "patches": len(patches),
        }
        if module is not None:
            entry["ml_source"] = {
                "path": str(ml_path),
                "sha256": ml_digest,
                "module_sha256": sha256_bytes(module.encode("utf-8")),
                "methods_sha256": sha256_bytes(methods.encode("utf-8")),
            }
        if not check:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.read_bytes() != payload:
                    raise SystemExit(
                        "%s 已存在且内容不同：候选不是由当前冻结基线生成。"
                        "确认后手工删除该版本目录再重建。" % target)
            else:
                target.write_bytes(payload)
        entries.append(entry)

    return {
        "schema_version": SCHEMA_VERSION,
        "generator": "experiments/build_v4_optimization.py",
        "base": {"id": BASE_ID, "path": str(base_path), "sha256": base_digest},
        "checked_only": bool(check),
        "candidates": entries,
        "safety_markers": list(SAFETY_MARKERS),
        "opening_gate": {
            "search_candidates": "even opening plies only (baseline _game_ply parity)",
            "odd_opening_special": "test odd-ply openings in a dedicated opening-only batch",
            "plyfix_candidates": ("zdh-v4-plyfix / zdh-v4-opt-fullorder-plyfix: "
                                  "even or mixed books, _game_ply is parity-correct"),
            "game_ply_fix": ("offset = 1 for the side to move after the prefix, 2 for the "
                             "other side (even prefix -> attacker first, odd -> defender first)"),
            "note": ("zdh-v4-opt-fullorder-plyfix differs from zdh-v4-plyfix only by "
                     "USE_MOVE_PICKER = False; run the pair in the same batch"),
        },
        "manifest_entries": [
            {"id": entry["id"], "name": "V4 单因素优化 · " + entry["factor"],
             "module": "TeamXX.py", "path": entry["id"] + "/TeamXX.py",
             "description": entry["note"],
             "provenance": "由 experiments/build_v4_optimization.py 从冻结 %s 生成" % BASE_ID,
             "maintainer": "zdh", "status": "candidate"}
            for entry in entries
        ],
        "arena_example": (
            "py -3.12 -B experiments/arena.py batch-v4-opt-%s --versions %s %s "
            "--opening-set experiments/openings.json --pairs 16 --workers 4"
            % (entries[0]["id"].rsplit("-", 1)[-1] if entries else "x",
               BASE_ID, entries[0]["id"] if entries else "candidate")),
    }


# ---------------------------------------------------------------------------
# 开局口径
# ---------------------------------------------------------------------------

def even_ply_openings(payload):
    """Split an opening book into (even, odd) by ``plies``.

    搜索类候选的对照只用偶数开局：冻结基线的 ``_game_ply`` 在混合奇偶开局时
    下标有偏差，偶数开局不受影响（开局结束方仍是攻方）。
    """
    records = list(payload.get("openings") or [])
    even, odd = [], []
    for record in records:
        plies = record.get("plies")
        if plies is None:
            plies = len(record.get("moves") or [])
        (odd if int(plies) % 2 else even).append(record)
    return even, odd


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, default=BASE_FILE, help="冻结基线 TeamXX.py")
    parser.add_argument("--ml-source", type=Path, default=ML_FILE,
                        help="既有监督排序实现（摘取 MoveOrderModel 用）")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT,
                        help="候选版本目录的父目录（默认 bots/versions）")
    parser.add_argument("--summary", type=Path, default=None,
                        help="摘要 JSON 路径（默认 data/v4-opt/candidates.json；"
                             "--check 默认不写盘；用 - 只打印）")
    parser.add_argument("--only", nargs="+", metavar="SUFFIX",
                        help="只生成指定后缀，如 pvs stop c2role")
    parser.add_argument("--check", action="store_true", help="只构建并校验，不写盘")
    parser.add_argument("--allow-base-sha-mismatch", action="store_true",
                        help="允许基线不是冻结 SHA（仅供另一份快照自测）")
    parser.add_argument("--opening-book", type=Path,
                        help="可选：开局库 JSON，打印偶/奇开局分层，便于安排专项")
    args = parser.parse_args(argv)

    summary = build(args.base, args.ml_source, args.out_root, args.only,
                    args.check, args.allow_base_sha_mismatch)

    if args.opening_book is not None:
        try:
            payload = json.loads(Path(args.opening_book).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            parser.error("开局库不可读：%s" % error)
        even, odd = even_ply_openings(payload)
        summary["opening_book"] = {
            "path": str(args.opening_book),
            "even": [record.get("opening_id") for record in even],
            "odd": [record.get("opening_id") for record in odd],
            "even_count": len(even), "odd_count": len(odd),
        }
        print("开局库 %s：偶数 %d 个（搜索类候选用它），奇数 %d 个（只进开局专项）"
              % (args.opening_book, len(even), len(odd)), file=sys.stderr)

    summary_path = args.summary if args.summary is not None else SUMMARY
    if args.check and args.summary is None:
        summary_path = None                     # --check 只校验，不落任何文件
    if summary_path is not None and str(summary_path) != "-":
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not args.check:
        print("把上面 manifest_entries 粘进 bots/versions/manifest.json 的 versions 数组，"
              "再按 arena_example 跑单因素配对。", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
