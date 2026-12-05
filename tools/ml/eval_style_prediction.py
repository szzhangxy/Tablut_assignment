"""离线风格应手预测与突变恢复评测（计划 T2.1 / T2.2，纯标准库）。

这个脚本只做**离线回放与统计**，不训练、不改搜索、不接强化学习：

1. **逐局重放** ``data/v4-optimization/style-held-out.json`` 记录的 108 局
   （9 个风格对 × 12 个留出开局）。开局棋谱来自 ``held-out-mixed.json``，
   风格对手源码由六个权重 JSON 经 ``v4_style_models.render_agent`` 重新生成，
   再用同一个 ``play_game`` 逐手复现。结果、终局原因、``plies`` 必须与摘要逐局
   一致；任何不一致、异常、非法步都按失败上报（退出码 1），不做静默容错。
2. **三组预测对比**（每个决策点各自排序，再比较实际着法的名次）：

   * ``generic``        —— 冻结 V4 的通用 ``order_moves``（搜索前的启发式顺序）；
   * ``inferred_style`` —— 在线后验推断出的风格权重；冷启动（观测数 < 4）或
     置信度 < 0.65 时**完全回退 generic**；
   * ``oracle_style``   —— 预先给定真实风格权重（只作理想上界参照，不能用于实盘）。

   预测只读当前棋盘和**该执棋方自己已经发生过的走法**；实际着只在预测完成后
   才用于更新后验。每局、每方各自一份后验，互不共享。
3. **"偏锋着"口径与去重**：通用排序名次 > 3（即 1-based 名次 ≥ 4）、四个战术特征
   （``win_now`` / ``cap`` / ``escape_gain`` / ``blocks_lane``）至少一个为正、
   且精确一步检查证明"不立即输"。主表（含 Top-k、按风格/按执棋方）与偏锋案例都按
   "8 个 D4 变换下 ``(局面, 实际着)`` 联合最小元 + 行动方"去重（只按棋盘取最小会在
   对称局面的稳定子群上失效）；同一键只取固定遍历顺序（矩阵 → 对局 → ply）里的
   第一条，名次用那条**实际观测**到的预测名次。逐手不去重的同口径附表保存在
   ``per_move_*``，便于对照。案例保留原坐标（``board`` / ``move`` / ``prefix_moves``
   一致）并由 ``replay_case`` 校验可以逐手复盘。
4. **突变恢复**（T2.2）：合成对手 = 导出的 conservative Player（第 20 手之前）与
   aggressive Player（第 20 手起），对手固定 balanced Player，对局由课程裁判执行
   （轮换、终局、重复和棋都按裁判规则）；攻守两个角色都模拟，在线后验只吃这个
   合成对手自己的走法，统计首次恢复步数、6 步内恢复率与未恢复数，分母写清楚。
5. **完整搜索对比**（可选、有界）：对抽样的决策点直接调用冻结 ``Player``，
   记录同一时间预算参数、根候选 Top-3 的来源（最后一次完整迭代的根评分）与
   命中口径。抽样时明确记录"抽样数 / 总数"，不把抽样当全量。

用法::

    py -3.12 -B tools/ml/eval_style_prediction.py \
        --held-out data/v4-optimization/style-held-out.json \
        --models data/v4-optimization/style/models \
        --out data/v4-opt/p1-style/pred-eval.json

常用可选参数：``--limit-games N``（抽样重放，默认 0 = 全部 108 局）、
``--search-sample N``（完整搜索对比的抽样数，0 = 关闭）、``--search-budget S``、
``--mutation-games N``、``--examples N``。

退出码：0 通过；1 重放与摘要不一致或评测失败；2 输入/配置错误。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import contextlib
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time


SCHEMA_VERSION = 1
ROOT = Path(__file__).resolve().parents[2]
STYLE_MODELS_PATH = ROOT / "tools" / "ml" / "v4_style_models.py"

DEFAULT_HELD_OUT = ROOT / "data" / "v4-optimization" / "style-held-out.json"
DEFAULT_MODELS = ROOT / "data" / "v4-optimization" / "style" / "models"
DEFAULT_OPENINGS = ROOT / "data" / "v4-optimization" / "held-out-mixed.json"
DEFAULT_FROZEN = ROOT / "bots" / "versions" / "zdh-v4-search" / "TeamXX.py"
DEFAULT_OUT = ROOT / "data" / "v4-opt" / "p1-style" / "pred-eval.json"

BOARD_SIZE = 9
TOP_KS = (1, 3, 5)

# 计划 §3 T2 的在线推断参数（与伪代码一致）。
MIN_OBS = 4                # 观测数不足视为冷启动
CONFIDENCE = 0.65          # 后验最大概率低于此值视为低置信
GAMMA = 0.85               # 先验衰减指数
MIN_LEGAL_FOR_UPDATE = 8   # 强制/窄局面不更新后验，防止噪声

# "偏锋"口径：通用排序 1-based 名次 >= 4 才算被通用排序低估。
OFFSIDE_GENERIC_RANK_MIN = 4

# 突变测试（计划 T2.2）。
MUTATION_SWITCH_PLY = 20
MUTATION_BEFORE_STYLE = "conservative"
MUTATION_AFTER_STYLE = "aggressive"
MUTATION_SIX_STEP_THRESHOLD = 6

QUIET = contextlib.redirect_stdout(io.StringIO())


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, Path(path))
    if spec is None or spec.loader is None:
        raise SystemExit("cannot load module: %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STYLE = load_module(STYLE_MODELS_PATH, "v4_style_models_for_prediction")


# ---------------------------------------------------------------------------
# 小块工具
# ---------------------------------------------------------------------------

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def squares_of(move):
    """``[[r, c], [r, c]]`` / ``[sr, sc, tr, tc]`` / ``(start, target)`` -> 方块对。

    内部一律用方块对 ``(start, target)``：``v4_style_models.legal_moves`` /
    ``features`` / ``apply_move`` / ``loses_immediately`` 的走法参数都是这个形式，
    只有裁判接口和 JSON 输出用 ``[[r, c], [r, c]]``。
    """
    if len(move) == 2 and all(isinstance(value, int) for value in move):
        return (int(move[0]), int(move[1]))
    if len(move) == 4:
        return (int(move[0]) * BOARD_SIZE + int(move[1]),
                int(move[2]) * BOARD_SIZE + int(move[3]))
    return (int(move[0][0]) * BOARD_SIZE + int(move[0][1]),
            int(move[1][0]) * BOARD_SIZE + int(move[1][1]))


def public_move(move):
    """方块对 -> ``[[r, c], [r, c]]``（课程裁判接口）。"""
    start, target = move
    return [[start // BOARD_SIZE, start % BOARD_SIZE],
            [target // BOARD_SIZE, target % BOARD_SIZE]]


def public_flat(move):
    """方块对 -> ``[sr, sc, tr, tc]``（JSON 与 Player 前缀都用这个形式）。"""
    start, target = move
    return [start // BOARD_SIZE, start % BOARD_SIZE,
            target // BOARD_SIZE, target % BOARD_SIZE]


def round4(value):
    return None if value is None else round(float(value), 4)


# ---------------------------------------------------------------------------
# D4：同一变换同时作用于棋盘与走法（去重口径）
# ---------------------------------------------------------------------------

D4_TRANSFORMS = (
    ("identity", lambda r, c: (r, c)),
    ("rot90", lambda r, c: (c, BOARD_SIZE - 1 - r)),
    ("rot180", lambda r, c: (BOARD_SIZE - 1 - r, BOARD_SIZE - 1 - c)),
    ("rot270", lambda r, c: (BOARD_SIZE - 1 - c, r)),
    ("mirror_rows", lambda r, c: (BOARD_SIZE - 1 - r, c)),
    ("mirror_cols", lambda r, c: (r, BOARD_SIZE - 1 - c)),
    ("transpose", lambda r, c: (c, r)),
    ("anti_transpose", lambda r, c: (BOARD_SIZE - 1 - c, BOARD_SIZE - 1 - r)),
)


def transform_rows(rows, index):
    """按第 ``index`` 个 D4 变换重排棋盘（9 行字符串）。"""
    func = D4_TRANSFORMS[index][1]
    grid = [["."] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    for row in range(BOARD_SIZE):
        line = rows[row]
        for column in range(BOARD_SIZE):
            target_row, target_column = func(row, column)
            grid[target_row][target_column] = line[column]
    return ["".join(line) for line in grid]


def transform_square(square, index):
    func = D4_TRANSFORMS[index][1]
    row, column = square // BOARD_SIZE, square % BOARD_SIZE
    target_row, target_column = func(row, column)
    return target_row * BOARD_SIZE + target_column


def transform_square_pair(move, index):
    """方块对用同一个 D4 变换映射到新棋盘。"""
    start, target = move
    return (transform_square(start, index), transform_square(target, index))


def transform_move(move, index):
    """``[sr, sc, tr, tc]`` 形式（可读性/测试用）的同一变换。"""
    moved = transform_square_pair(squares_of(move), index)
    return public_flat(moved)


def d4_canonical_case(rows, move):
    """``(canonical_rows, canonical_move)``：8 个变换下 ``(棋盘, 实际着)`` 联合最小。

    只按棋盘取最小在**稳定子群**上会失效：例如标准起始局面在 8 个变换下完全相同，
    若只比较棋盘，所有朝向都会挑到同一个变换下标，实际着却各不相同，去重就失效。
    所以这里把走法一起放进比较键，取整对 ``(rows, move)`` 的最小元。
    """
    move = squares_of(move)
    best_key = None
    best_rows = None
    best_move = None
    for index in range(len(D4_TRANSFORMS)):
        candidate_rows = tuple(transform_rows(rows, index))
        candidate_move = transform_square_pair(move, index)
        candidate = (candidate_rows, candidate_move)
        if best_key is None or candidate < best_key:
            best_key = candidate
            best_rows = candidate_rows
            best_move = candidate_move
    return best_rows, best_move


def case_key(rows, side, move):
    """局面 + 行动方 + 同一 D4 变换后的实际着，作为去重键（联合最小元）。"""
    canonical_rows, canonical_move = d4_canonical_case(rows, move)
    return (canonical_rows, bool(side), canonical_move)


# ---------------------------------------------------------------------------
# 权重：六个已导出 JSON（不重新训练）
# ---------------------------------------------------------------------------

def load_models(models_dir):
    """读取 6 个 ``style-side.json``；特征契约不符直接报错。"""
    models = {}
    meta = {}
    models_dir = Path(models_dir)
    for style in STYLE.STYLES:
        for side in STYLE.SIDES:
            path = models_dir / ("%s-%s.json" % (style, side))
            if not path.is_file():
                raise ValueError("缺少权重文件：%s" % path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("schema") != SCHEMA_VERSION:
                raise ValueError("%s: schema 不是 %d" % (path, SCHEMA_VERSION))
            if tuple(payload.get("feature_names") or ()) != STYLE.FEATURE_NAMES:
                raise ValueError("%s: feature_names 与 v4_style_models 不一致" % path)
            if payload.get("style") != style or payload.get("side") != side:
                raise ValueError("%s: style/side 字段与文件名不一致" % path)
            weights = [float(value) for value in payload.get("weights") or ()]
            if len(weights) != len(STYLE.FEATURE_NAMES):
                raise ValueError("%s: 权重维数 %d != %d"
                                 % (path, len(weights), len(STYLE.FEATURE_NAMES)))
            key = "%s|%s" % (style, side)
            models[key] = {"style": style, "side": side,
                           "weights": weights, "bias": float(payload.get("bias") or 0.0)}
            meta[key] = {"path": str(path), "sha256": sha256_file(path)}
    return models, meta


def side_name(side):
    """布尔侧 -> 权重键里的 ``attacker`` / ``defender``。

    ``v4_style_models`` 的权重键是 ``"<style>|attacker"`` / ``"<style>|defender"``
    （``SIDES`` 是字符串元组），而搜索/特征接口用的是布尔 ``side``。所有
    ``model_score`` 调用都必须经过这里，否则会拼出 ``"aggressive|True"``。
    """
    return "attacker" if side else "defender"


def model_score(models, style, side, vector):
    model = models["%s|%s" % (style, side_name(side))]
    return model["bias"] + sum(weight * value
                               for weight, value in zip(model["weights"], vector))


def softmax(values):
    if not values:
        return []
    best = max(values)
    exps = [math.exp(value - best) for value in values]
    total = sum(exps)
    return [value / total for value in exps]


def style_probabilities(models, style, side, legal, vectors):
    """该风格在合法着法上的 softmax 概率（用于后验似然）。"""
    return softmax([model_score(models, style, side, vectors[move]) for move in legal])


# ---------------------------------------------------------------------------
# 在线推断：先验 -> 似然 -> 后验；只在观测后更新
# ---------------------------------------------------------------------------

def initial_posterior():
    share = 1.0 / len(STYLE.STYLES)
    return {style: share for style in STYLE.STYLES}


def update_posterior(posterior, legal, vectors, actual, models, side,
                     gamma=GAMMA, min_legal=MIN_LEGAL_FOR_UPDATE):
    """计划 §3 T2 的伪代码：窄局面不更新；``actual`` 的似然取该模型概率。"""
    if actual not in legal or len(legal) < min_legal:
        return dict(posterior)
    position = legal.index(actual)
    likelihood = {}
    for style in STYLE.STYLES:
        probabilities = style_probabilities(models, style, side, legal, vectors)
        likelihood[style] = max(probabilities[position], 1e-6)
    raw = {style: (posterior[style] ** gamma) * likelihood[style] for style in STYLE.STYLES}
    total = sum(raw.values())
    if total <= 0.0:
        return dict(posterior)
    return {style: raw[style] / total for style in STYLE.STYLES}


def active_style(posterior, observations, min_obs=MIN_OBS, confidence=CONFIDENCE):
    """``(style, fallback_reason)``；``style is None`` 表示完全回退 generic。

    计划的 ``get_active_style`` 用字符串 ``"balanced"`` 同时表示"推断结果就是均衡"
    与"回退"，两者混在一起时无法统计回退率。这里阈值与判据完全沿用计划，但把
    回退原因单独返回：``cold_start`` / ``low_confidence``，置信充分时 ``None``。
    """
    order = STYLE.STYLES
    best = max(order, key=lambda style: (posterior[style], -order.index(style)))
    if observations >= min_obs and posterior[best] >= confidence:
        return best, None
    return None, ("cold_start" if observations < min_obs else "low_confidence")


class Predictor:
    """每局、每方各一份后验；``predict`` 不写状态，``observe`` 才写。"""

    def __init__(self, models, min_obs=MIN_OBS, confidence=CONFIDENCE, gamma=GAMMA,
                 min_legal=MIN_LEGAL_FOR_UPDATE):
        self.models = models
        self.min_obs = int(min_obs)
        self.confidence = float(confidence)
        self.gamma = float(gamma)
        self.min_legal = int(min_legal)
        self.state = {True: {"posterior": initial_posterior(), "observations": 0,
                             "updates": 0},
                      False: {"posterior": initial_posterior(), "observations": 0,
                              "updates": 0}}

    def snapshot(self, side):
        state = self.state[bool(side)]
        return {"posterior": dict(state["posterior"]),
                "observations": int(state["observations"]),
                "updates": int(state["updates"])}

    def predict(self, side, legal, ranks, vectors, true_style):
        """用**当前**后验排序三组候选；只读状态。"""
        snapshot = self.snapshot(side)
        style, reason = active_style(snapshot["posterior"], snapshot["observations"],
                                     self.min_obs, self.confidence)
        generic = generic_order(legal, ranks)
        orders = {
            "generic": generic,
            "inferred_style": (generic if style is None else
                               style_order(legal, ranks, vectors, self.models,
                                           style, side)),
            "oracle_style": style_order(legal, ranks, vectors, self.models,
                                        true_style, side),
        }
        return {
            "orders": orders,
            "active_style": style,
            "fallback_reason": reason,
            "inferred_source": "generic_fallback" if style is None else "style:" + style,
            "posterior_used": snapshot["posterior"],
            "observations": snapshot["observations"],
        }

    def observe(self, legal, vectors, actual, side):
        """实际着被看到之后才更新后验（同一方，独立于另一方）。"""
        state = self.state[bool(side)]
        state["observations"] += 1
        if actual not in legal or len(legal) < self.min_legal:
            return False
        state["posterior"] = update_posterior(state["posterior"], legal, vectors,
                                              actual, self.models, side,
                                              self.gamma, self.min_legal)
        state["updates"] += 1
        return True


# ---------------------------------------------------------------------------
# 排序与名次
# ---------------------------------------------------------------------------

def generic_order(legal, ranks):
    """按冻结 V4 的通用顺序排；缺失的着法放到末尾（保持确定性）。"""
    limit = len(legal) + 1
    return sorted(legal, key=lambda move: (ranks.get(move, limit), move))


def style_order(legal, ranks, vectors, models, style, side):
    """按某个风格模型的分数排；同分用通用名次、再按走法字典序破平。"""
    limit = len(legal) + 1
    return sorted(legal, key=lambda move: (-model_score(models, style, side, vectors[move]),
                                           ranks.get(move, limit), move))


def rank_of(move, ordering):
    """1-based 名次；不在列表里返回 ``len + 1``。"""
    try:
        return ordering.index(move) + 1
    except ValueError:
        return len(ordering) + 1


# ---------------------------------------------------------------------------
# 偏锋着口径
# ---------------------------------------------------------------------------

def tactical_purpose(vector):
    """四个战术特征里**为正**的那些（顺序固定，便于输出）。"""
    names = ("win_now", "cap", "escape_gain", "blocks_lane")
    indices = (0, 1, 3, 9)
    return [name for name, index in zip(names, indices) if vector[index] > 0.0]


def offside_label(generic_rank, purpose, safe):
    """计划口径：通用名次 > 3、至少一个战术特征为正、精确检查不立即输。"""
    return (generic_rank >= OFFSIDE_GENERIC_RANK_MIN and bool(purpose) and bool(safe))


# ---------------------------------------------------------------------------
# 累加器
# ---------------------------------------------------------------------------

GROUPS = ("generic", "inferred_style", "oracle_style")


def empty_group_stats():
    return {group: {"decisions": 0, "top1": 0, "top3": 0, "top5": 0,
                    "rank_sum": 0.0}
            for group in GROUPS}


def add_decision(stats, ranks_by_group):
    for group, rank in ranks_by_group.items():
        entry = stats[group]
        entry["decisions"] += 1
        entry["rank_sum"] += rank
        for k in TOP_KS:
            if rank <= k:
                entry["top%d" % k] += 1


def finalize_group_stats(stats):
    out = {}
    for group, entry in stats.items():
        count = entry["decisions"]
        out[group] = {
            "decisions": count,
            "top1": entry["top1"],
            "top3": entry["top3"],
            "top5": entry["top5"],
            "top1_rate": round4(entry["top1"] / count) if count else None,
            "top3_rate": round4(entry["top3"] / count) if count else None,
            "top5_rate": round4(entry["top5"] / count) if count else None,
            "mean_rank": round4(entry["rank_sum"] / count) if count else None,
        }
    return out


def new_collectors():
    return {
        # 主表：按 D4 联合键去重，取遍历顺序里的第一条观测
        "stats": empty_group_stats(),
        "by_style": {style: empty_group_stats() for style in STYLE.STYLES},
        "by_side": {side: empty_group_stats() for side in STYLE.SIDES},
        # 附表：逐手、不去重，便于与主表对照
        "raw_stats": empty_group_stats(),
        "raw_by_style": {style: empty_group_stats() for style in STYLE.STYLES},
        "raw_by_side": {side: empty_group_stats() for side in STYLE.SIDES},
        "fallback": {"cold_start": 0, "low_confidence": 0},
        "confident": 0,
        "style_correct": 0,
        "active_counts": {style: 0 for style in STYLE.STYLES},
        "choice": 0,
        "forced": 0,
        "legal_total": 0,
        "seen_keys": {},
        "duplicate_decisions": 0,
        "offside": [],
        "offside_occurrences": 0,
        "offside_duplicates": 0,
        "anomalies": [],
    }


# ---------------------------------------------------------------------------
# 单局：重放好的 trace -> 在线预测
# ---------------------------------------------------------------------------

def analyse_trace(trace, opening, cell, models, frozen, predictor, collectors):
    """对一局已经重放好的 trace 做在线预测，并把统计写进 ``collectors``。

    时序契约：先 ``predict``（只读当前棋盘与该方历史），记录三组名次；然后用这
    一手 ``observe`` 更新该方后验。另一方的后验完全不动。

    去重口径：主表按 ``case_key``（D4 联合最小元 + 行动方 + 实际着）去重，同一键
    只取**遍历顺序**（矩阵 → 对局 → ply）里的第一条，名次就用那条实际观测到的
    预测名次；逐手不去重的版本写进 ``raw_*`` 附表。回退率/风格正确率按决策点
    统计（它们描述在线运行，不描述局面），因此不进 D4 去重。
    """
    prefix = [[sr, sc, tr, tc] for sr, sc, tr, tc in opening["moves"]]
    style_of_side = {True: cell["attacker"], False: cell["defender"]}
    for entry in trace:
        side = bool(entry["side"])
        rows = [str(row) for row in entry["board"]]
        try:
            actual = squares_of(entry["move"])
        except (TypeError, IndexError, ValueError):
            collectors["anomalies"].append(
                {"opening_id": opening["opening_id"],
                 "cell": [cell["attacker"], cell["defender"]],
                 "ply": len(prefix) + 1, "problem": "malformed move"})
            continue
        codes = STYLE.decode(rows)
        legal = STYLE.legal_moves(codes, side) if codes is not None else []
        if codes is None or actual not in legal:
            collectors["anomalies"].append(
                {"opening_id": opening["opening_id"],
                 "cell": [cell["attacker"], cell["defender"]],
                 "ply": len(prefix) + 1, "problem": "trace move not legal"})
            prefix.append(public_flat(actual))
            continue
        ranks = STYLE.generic_ranks(frozen, codes, side, legal)
        vectors = {move: STYLE.features(codes, side, move) for move in legal}
        prediction = predictor.predict(side, legal, ranks, vectors,
                                       style_of_side[side])
        ranks_by_group = {group: rank_of(actual, order)
                          for group, order in prediction["orders"].items()}
        collectors["legal_total"] += 1
        if len(legal) < 2:
            collectors["forced"] += 1
        else:
            collectors["choice"] += 1
            true_style = style_of_side[side]
            side_key = side_name(side)
            if prediction["fallback_reason"] is None:
                collectors["confident"] += 1
                if prediction["active_style"] == true_style:
                    collectors["style_correct"] += 1
                collectors["active_counts"][prediction["active_style"]] += 1
            else:
                collectors["fallback"][prediction["fallback_reason"]] += 1

            vector = vectors[actual]
            purpose = tactical_purpose(vector)
            safe = not STYLE.loses_immediately(codes, side, actual)
            is_offside = offside_label(ranks_by_group["generic"], purpose, safe)
            case = None
            if is_offside:
                case = make_offside_case(
                    rows, side, actual, vector, purpose, safe, ranks_by_group,
                    prediction, cell, opening, len(prefix) + 1, true_style,
                    list(prefix))
            register_decision(collectors, ranks_by_group,
                              case_key(rows, side, actual), true_style, side_key,
                              is_offside, case)
        predictor.observe(legal, vectors, actual, side)
        prefix.append(public_flat(actual))


def register_decision(collectors, ranks_by_group, key, true_style, side_key,
                      is_offside, case=None):
    """主表（D4 去重）与附表（逐手）的唯一写入点；返回是否计入主表。

    同一键只认**第一次**出现（遍历顺序固定），后续出现只累加附表并计入
    ``duplicate_decisions``；这也是“同一键不同在线历史”时固定取首条的显式规则。
    """
    add_decision(collectors["raw_stats"], ranks_by_group)
    add_decision(collectors["raw_by_style"][true_style], ranks_by_group)
    add_decision(collectors["raw_by_side"][side_key], ranks_by_group)
    if is_offside:
        collectors["offside_occurrences"] += 1
    if key in collectors["seen_keys"]:
        collectors["duplicate_decisions"] += 1
        if is_offside:
            collectors["offside_duplicates"] += 1
        return False
    collectors["seen_keys"][key] = True
    add_decision(collectors["stats"], ranks_by_group)
    add_decision(collectors["by_style"][true_style], ranks_by_group)
    add_decision(collectors["by_side"][side_key], ranks_by_group)
    if is_offside and case is not None:
        collectors["offside"].append(case)
    return True


def make_offside_case(rows, side, actual, vector, purpose, safe, ranks_by_group,
                      prediction, cell, opening, ply, true_style, prefix):
    """真实局案例：**全部保留原坐标**（board / move / prefix_moves 一致），
    三组名次也是该次实际观测到的名次；D4 规范代表只用于统计键，不参与复盘。
    """
    canonical_rows, canonical_move = d4_canonical_case(rows, actual)
    return {
        "opening_id": opening["opening_id"],
        "cell": {"attacker": cell["attacker"], "defender": cell["defender"]},
        "ply": ply,
        "side": side_name(side),
        "true_style": true_style,
        "board": [str(row) for row in rows],
        "move": public_flat(actual),
        "prefix_moves": prefix,
        "generic_rank": ranks_by_group["generic"],
        "inferred_rank": ranks_by_group["inferred_style"],
        "oracle_rank": ranks_by_group["oracle_style"],
        "inferred_source": prediction["inferred_source"],
        "features": dict(zip(STYLE.FEATURE_NAMES,
                             [round(value, 4) for value in vector])),
        "purpose": purpose,
        "safe": safe,
        "top_moves": {group: [public_flat(move) for move in order[:3]]
                      for group, order in prediction["orders"].items()},
        "dedupe_key": {"canonical_board": list(canonical_rows),
                       "canonical_move": public_flat(canonical_move)},
    }


def replay_case(case):
    """用 ``prefix_moves`` 从标准初始局面重放案例，校验 board / side / move。

    ``board``、``move``、``prefix_moves`` 都在同一套（原始）坐标里，所以这是
    真正的逐手复盘；返回 ``(ok, problem)``。
    """
    codes = STYLE.decode(STYLE.START_ROWS)
    if codes is None:
        return False, "标准初始局面不可读"
    for index, move in enumerate(case.get("prefix_moves") or ()):
        try:
            move = squares_of(move)
        except (TypeError, IndexError, ValueError):
            return False, "prefix 第 %d 手格式不可读" % (index + 1)
        side = index % 2 == 0
        if move not in STYLE.legal_moves(codes, side):
            return False, "prefix 第 %d 手不合法" % (index + 1)
        codes, _captured = STYLE.apply_move(codes, side, move)
    if STYLE.encode(codes) != [str(row) for row in case.get("board") or ()]:
        return False, "prefix 重放出的棋盘与 board 不一致"
    side = case.get("side") == "attacker"
    if side != (len(case.get("prefix_moves") or ()) % 2 == 0):
        return False, "side 与 prefix 的轮换不一致"
    try:
        actual = squares_of(case.get("move") or ())
    except (TypeError, IndexError, ValueError):
        return False, "move 格式不可读"
    if actual not in STYLE.legal_moves(codes, side):
        return False, "move 在案例局面不合法"
    return True, None


# ---------------------------------------------------------------------------
# 重放 108 局（严格对齐摘要）
# ---------------------------------------------------------------------------

def load_summary(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    evaluation = payload.get("evaluation") or {}
    matrix = evaluation.get("matrix") or []
    if not matrix or not evaluation.get("openings"):
        raise ValueError("%s: 不是预期的风格留出摘要（缺 evaluation.matrix）" % path)
    return payload


def flatten_games(summary):
    games = []
    for cell in summary["evaluation"]["matrix"]:
        for detail in cell.get("games_detail") or []:
            games.append((cell, detail))
    return games


def select_indices(total, limit):
    """按等距抽样选 ``limit`` 个下标（``limit <= 0`` 表示全量）。"""
    if limit <= 0 or limit >= total:
        return list(range(total)), 1
    stride = max(1, total // limit)
    return list(range(0, total, stride))[:limit], stride


def check_outcome(expected, outcome):
    problems = []
    for key in ("result", "end_reason", "plies"):
        if expected.get(key) != outcome.get(key):
            problems.append("%s: 摘要 %r != 重放 %r"
                            % (key, expected.get(key), outcome.get(key)))
    reason = str(outcome.get("end_reason") or "")
    if reason == "illegal_move" or reason.startswith("exception"):
        problems.append("重放出现异常/非法步：%s" % reason)
    return problems


def replay_games(games, openings, classes, max_plies, limit_games, models, frozen,
                 expected_traced=None):
    """逐局重放并做在线预测；返回 (replay 报告, 重放好的局列表, 统计)。"""
    total = len(games)
    indices, stride = select_indices(total, limit_games)
    selected = set(indices)
    collectors = new_collectors()
    replay = {
        "expected_games": total,
        "replayed_games": 0,
        "sampled": len(indices) < total,
        "stride": stride,
        "selected_indices": indices if len(indices) < total else [],
        "traced_moves": 0,
        "traced_moves_expected": expected_traced,
        "by_cell": [],
        "mismatches": [],
        "anomalies": [],
        "expected": {
            "matrix_cells": len({(cell["attacker"], cell["defender"]) for cell, _ in games}),
            "openings": len({detail["opening_id"] for _cell, detail in games}),
        },
    }
    cell_reports = {}
    played = []
    for index, (cell, detail) in enumerate(games):
        if index not in selected:
            continue
        key = (cell["attacker"], cell["defender"])
        if key not in cell_reports:
            cell_reports[key] = {"attacker": cell["attacker"],
                                 "defender": cell["defender"],
                                 "planned": cell.get("games"),
                                 "replayed": 0, "mismatches": 0,
                                 "outcomes": {}}
        report = cell_reports[key]
        opening = openings.get(detail["opening_id"])
        if opening is None:
            replay["mismatches"].append(
                {"opening_id": detail["opening_id"], "problem": "开局不在开局库里"})
            report["mismatches"] += 1
            continue
        trace = []
        try:
            outcome = STYLE.play_game(classes[cell["attacker"]], classes[cell["defender"]],
                                      opening, max_plies, trace=trace,
                                      attacker_tag=cell["attacker"],
                                      defender_tag=cell["defender"])
        except Exception as error:              # noqa: BLE001 - 严格识别异常
            replay["mismatches"].append(
                {"opening_id": detail["opening_id"],
                 "cell": [cell["attacker"], cell["defender"]],
                 "problem": "重放异常：%s: %s" % (type(error).__name__, error)})
            report["mismatches"] += 1
            continue
        problems = check_outcome(detail, outcome)
        if problems:
            replay["mismatches"].append(
                {"opening_id": detail["opening_id"],
                 "cell": [cell["attacker"], cell["defender"]],
                 "problem": "；".join(problems)})
            report["mismatches"] += 1
        report["replayed"] += 1
        report["outcomes"][outcome["result"]] = report["outcomes"].get(
            outcome["result"], 0) + 1
        replay["replayed_games"] += 1
        replay["traced_moves"] += len(trace)
        predictor = Predictor(models)
        analyse_trace(trace, opening, cell, models, frozen, predictor, collectors)
        played.append({"cell": cell, "opening": opening, "trace": trace,
                       "outcome": outcome})
    replay["by_cell"] = [cell_reports[key] for key in sorted(cell_reports)]
    replay["anomalies"] = collectors["anomalies"]
    if expected_traced is not None and not replay["sampled"]:
        replay["traced_moves_match"] = replay["traced_moves"] == expected_traced
        if not replay["traced_moves_match"]:
            replay["mismatches"].append(
                {"opening_id": None,
                 "problem": "traced_moves 总数 %d != 摘要 %d"
                            % (replay["traced_moves"], expected_traced)})
    else:
        replay["traced_moves_match"] = None
    return replay, played, collectors


# ---------------------------------------------------------------------------
# 完整搜索对比（有界抽样，调用冻结 Player）
# ---------------------------------------------------------------------------

def make_search_player(frozen, budget, depth_cap):
    """把冻结 ``Player`` 的预算固定成"这一手最多约 ``budget`` 秒"。

    ``plan_budget`` 的下限是"剩余 4 手"，所以池子取 ``4 * budget``、规划手数取 4，
    单步分配才正好是 ``budget``；再关掉根节点抽样，避免随机性污染对照。
    """
    total = max(0.5, 4.0 * budget)
    player = frozen.Player(total_budget=total, safety_margin=0.0,
                           max_move_budget=total, max_depth=depth_cap,
                           use_root_sampling=False)
    player.est_moves_per_side = 4.0
    player.max_pool_share = 1.0
    player.opening_moves = 0
    player.opening_cap = total
    player.min_search_budget = 0.0
    return player, total


def search_config(frozen, budget, depth_cap, frozen_path):
    _player, total = make_search_player(frozen, budget, depth_cap)
    return {
        "engine": "frozen Player (zdh-v4-search)",
        "frozen_path": str(frozen_path),
        "frozen_sha256": sha256_file(frozen_path) if Path(frozen_path).is_file() else None,
        "target_budget_seconds": budget,
        "pool_seconds": round(total, 4),
        "planned_moves_per_side": 4.0,
        "alloc_seconds": round(min(budget, total), 4),
        "hard_deadline_share": round(float(getattr(_player, "hard_deadline_share", 0.0)), 4),
        "effective_hard_seconds": round(budget * float(
            getattr(_player, "hard_deadline_share", 0.0)), 4),
        "max_depth": depth_cap,
        "use_root_sampling": False,
        "note": ("单步分配 = pool / 4；硬截止再乘 hard_deadline_share。"
                 "抽样点之间互不共享棋钟（每个决策点一个全新 Player）。"),
    }


def run_search_comparison(frozen, frozen_path, games, sample, budget, depth_cap):
    """对抽样的决策点直接跑冻结搜索，看实际着是否进根候选 Top-3。"""
    refs = []
    for game_index, game in enumerate(games):
        for trace_index, entry in enumerate(game["trace"]):
            codes = STYLE.decode(entry["board"])
            if codes is None:
                continue
            if len(STYLE.legal_moves(codes, bool(entry["side"]))) >= 2:
                refs.append((game_index, trace_index))
    total = len(refs)
    if sample <= 0:
        return ({"enabled": False,
                 "scope": "disabled",
                 "total_choice_decisions": total,
                 "reason": "--search-sample 为 0：没有跑完整搜索对比"},
                [])
    picked, stride = select_indices(total, sample)
    rows = []
    for position in picked:
        game_index, trace_index = refs[position]
        game = games[game_index]
        opening, trace, cell = game["opening"], game["trace"], game["cell"]
        entry = trace[trace_index]
        rows.append(search_one(frozen, budget, depth_cap, opening, trace, trace_index,
                               [str(row) for row in entry["board"]],
                               bool(entry["side"]),
                               public_flat(squares_of(entry["move"])), cell))
    ok_rows = [row for row in rows if not row.get("problem")]
    hits = [row for row in ok_rows if row.get("top3")]
    reported = [row for row in ok_rows if row.get("reported")]
    depths = [row["completed_depth"] for row in ok_rows
              if row.get("completed_depth") is not None]
    elapsed = [row["elapsed_seconds"] for row in ok_rows
               if row.get("elapsed_seconds") is not None]
    summary = {
        "enabled": True,
        "scope": "bounded_sample",
        "sampled": len(rows),
        "evaluated": len(ok_rows),
        "errors": len(rows) - len(ok_rows),
        "total_choice_decisions": total,
        "stride": stride,
        "skipped_no_candidates": len([row for row in ok_rows
                                      if not row.get("candidates")]),
        "top3_hit": len(hits),
        "top3_rate": round4(len(hits) / len(ok_rows)) if ok_rows else None,
        "reported_hit": len(reported),
        "reported_rate": round4(len(reported) / len(ok_rows)) if ok_rows else None,
        "completed_depth_mean": round4(statistics.mean(depths)) if depths else None,
        "elapsed_seconds_mean": round4(statistics.mean(elapsed)) if elapsed else None,
        "elapsed_seconds_max": round4(max(elapsed)) if elapsed else None,
        "config": search_config(frozen, budget, depth_cap, frozen_path),
        "hit_definition": ("top3 = 冻结 Player 最后一次完整迭代报出的根候选前三个"
                           "（同一 completed_depth）；reported = 出现在它报出的全部候选里"),
        "candidate_source": ("Player.decisions[-1]['candidates']：根节点对每个候选"
                             "全窗/零窗搜索后的 (move, score, bound, depth)，"
                             "bound ∈ {EXACT, UPPER, LOWER}；只取前 5 个"),
        "samples": rows,
    }
    return summary, rows


def search_one(frozen, budget, depth_cap, opening, trace, trace_index, rows, side,
               actual, cell):
    prefix = [[sr, sc, tr, tc] for sr, sc, tr, tc in opening["moves"]]
    for entry in trace[:trace_index]:
        prefix.append(public_flat(squares_of(entry["move"])))
    actual = tuple(public_flat(squares_of(actual)))     # 与冻结 Player 的 4 元组对齐
    player, _total = make_search_player(frozen, budget, depth_cap)
    record = {
        "opening_id": opening["opening_id"],
        "cell": {"attacker": cell["attacker"], "defender": cell["defender"]},
        "ply": trace_index + 1 + opening["plies"],
        "side": "attacker" if side else "defender",
        "actual": public_move(squares_of(actual)),
        "top1": False, "top3": False, "reported": False,
        "candidates": [], "completed_depth": None, "nodes": None,
        "elapsed_seconds": None, "fallback_used": None, "stop_reason": None,
        "candidates_depth_ok": None, "problem": None,
    }
    try:
        player.load_opening_history({"moves": prefix})
        board = [row[:] for row in rows]
        player.play_attacker(board) if side else player.play_defender(board)
        spec = player.decisions[-1]
    except Exception as error:                  # noqa: BLE001 - 保留可见失败
        record["problem"] = "%s: %s" % (type(error).__name__, error)
        return record
    candidates = list(spec.get("candidates") or [])
    record["candidates"] = [
        {"move": item.get("move"), "score": item.get("score"),
         "bound": item.get("bound"), "depth": item.get("depth")}
        for item in candidates[:3]]
    moves = [tuple(item.get("move") or ()) for item in candidates]
    record["reported"] = actual in moves
    record["top3"] = actual in moves[:3]
    record["top1"] = bool(moves) and moves[0] == actual
    record["completed_depth"] = spec.get("completed_depth")
    record["nodes"] = spec.get("nodes")
    record["elapsed_seconds"] = round4(spec.get("elapsed_seconds"))
    record["fallback_used"] = spec.get("fallback_used")
    record["stop_reason"] = spec.get("stop_reason")
    record["candidates_depth_ok"] = all(
        item.get("depth") == record["completed_depth"] for item in candidates)
    return record


# ---------------------------------------------------------------------------
# 风格突变（T2.2）
# ---------------------------------------------------------------------------

def new_referee():
    """课程裁判实例，且不扰动调用方的全局 ``random``（与 v4_style_models 同做法）。"""
    referee_dir = str(ROOT / "required_files")
    if referee_dir not in sys.path:
        sys.path.insert(0, referee_dir)
    from Tablut import Tablut
    state = random.getstate()
    try:
        return Tablut()
    finally:
        random.setstate(state)


def _squares_or_none(move):
    try:
        squares = squares_of(move)
    except (TypeError, IndexError, ValueError, KeyError):
        return None
    if len(squares) != 2 or not all(isinstance(value, int) for value in squares):
        return None
    return squares


def _mutation_error(opening, synthetic_side, problem, ply=None):
    return {"opening_id": opening["opening_id"],
            "role": "attacker" if synthetic_side else "defender",
            "error": problem, "end": "error",
            "post_switch_moves": 0, "first_recovery_step": None,
            "events": [], "plies": opening["plies"] if ply is None else ply}


def simulate_mutation_game(models, classes, opening, synthetic_side, max_plies,
                           switch_ply=MUTATION_SWITCH_PLY):
    """一个合成对手（先 conservative 后 aggressive）对固定 balanced 对手的一局。

    两边都用**真实导出的 Player 类**（`render_agent`/`load_agent` 得到的那个），
    对局由课程裁判执行：轮换、立即胜负、无子可动、重复和棋全部按裁判规则。
    突变点按**实际总 ply** 判定（``ply + 1 < switch_ply`` 用 conservative）。
    """
    game = new_referee()
    game.past_positions = [game.compute_zobrist_hash(True)]
    for index, (sr, sc, tr, tc) in enumerate(opening["moves"]):
        side = index % 2 == 0
        if not game.make_move(side, [[sr, sc], [tr, tc]]):
            return _mutation_error(opening, synthetic_side, "opening move rejected")
        with QUIET:
            over = game.check_if_game_over(not side)
        if over:
            return _mutation_error(opening, synthetic_side, "opening already decided")
    players = {style: classes[style]() for style in STYLE.STYLES}
    predictor = Predictor(models)
    events = []
    ply = len(opening["moves"])
    ended = None
    winner = None
    while ply < max_plies:
        side = ply % 2 == 0
        move_number = ply + 1
        board = [row[:] for row in game.board]
        rows = ["".join(row) for row in game.board]
        codes = STYLE.decode(rows)
        if codes is None:
            return _mutation_error(opening, synthetic_side, "unreadable board", ply)
        legal = STYLE.legal_moves(codes, side)
        if not legal:
            ended = "draw_no_move"
            break
        if side == synthetic_side:
            style = (MUTATION_BEFORE_STYLE if move_number < switch_ply
                     else MUTATION_AFTER_STYLE)
            player = players[style]
        else:
            style = "balanced"
            player = players["balanced"]
        try:
            move = player.play_attacker(board) if side else player.play_defender(board)
        except Exception as error:              # noqa: BLE001 - 策略崩溃要可见
            return _mutation_error(opening, synthetic_side,
                                   "player exception: %s" % type(error).__name__, ply)
        move = _squares_or_none(move)
        if move is None or move not in legal:
            return _mutation_error(opening, synthetic_side,
                                   "illegal or malformed move", ply)
        if side == synthetic_side:
            vectors = {mv: STYLE.features(codes, side, mv) for mv in legal}
            predictor.observe(legal, vectors, move, side)
            snapshot = predictor.snapshot(side)
            active, reason = active_style(snapshot["posterior"],
                                          snapshot["observations"])
            events.append({"move_number": move_number, "style": style,
                           "active_style": active, "fallback_reason": reason,
                           "observations": snapshot["observations"],
                           "posterior": {style_name: round(value, 4)
                                         for style_name, value in
                                         snapshot["posterior"].items()}})
        if not game.make_move(side, public_move(move)):
            return _mutation_error(opening, synthetic_side, "referee rejected move", ply)
        ply += 1
        with QUIET:
            over = game.check_if_game_over(not side)
        if over:
            ended = "referee"
            winner = game.winner
            break
    record = {
        "opening_id": opening["opening_id"],
        "role": "attacker" if synthetic_side else "defender",
        "plies": ply,
        "end": ended or "max_plies",
        "result": ({"A": "attacker_win", "D": "defender_win"}.get(winner, "draw")
                   if ended == "referee" else "max_plies"),
        "post_switch_moves": 0,
        "first_recovery_step": None,
        "events": events,
    }
    post = [event for event in events if event["move_number"] >= switch_ply]
    record["post_switch_moves"] = len(post)
    for step, event in enumerate(post, 1):
        if event["active_style"] == MUTATION_AFTER_STYLE and event["fallback_reason"] is None:
            record["first_recovery_step"] = step
            break
    return record


def mutation_summary(records, threshold=MUTATION_SIX_STEP_THRESHOLD):
    """首次恢复步数 / 6 步率 / 未恢复数，分母显式写成"有突变后走法的局数"。"""
    total = len(records)
    with_moves = [record for record in records if record["post_switch_moves"] > 0]
    no_moves = total - len(with_moves)
    recovered = [record for record in with_moves
                 if record["first_recovery_step"] is not None]
    unrecovered = [record for record in with_moves
                   if record["first_recovery_step"] is None]
    steps = [record["first_recovery_step"] for record in recovered]
    within = [step for step in steps if step <= threshold]
    denominator = len(with_moves)
    summary = {
        "games": total,
        "errors": len([record for record in records if record.get("error")]),
        "denominator": {
            "games_with_post_switch_moves": denominator,
            "no_post_switch_moves": no_moves,
            "note": ("恢复指标的分母只含『突变后有走法』的局；突变前就结束或没有轮到"
                     "该方的局单独计数，不混进分母。"),
        },
        "recovered": len(recovered),
        "unrecovered": len(unrecovered),
        "recovered_rate": round4(len(recovered) / denominator) if denominator else None,
        "first_recovery_steps": {
            "values": steps,
            "mean": round4(statistics.mean(steps)) if steps else None,
            "median": round4(statistics.median(steps)) if steps else None,
            "max": max(steps) if steps else None,
            "min": min(steps) if steps else None,
        },
        "six_step_threshold": threshold,
        "recovered_within_threshold": len(within),
        "six_step_rate": round4(len(within) / denominator) if denominator else None,
        "six_step_definition": ("分子 = 突变后 <= %d 个自身走法内恢复的局数；"
                                "分母 = 有突变后走法的局数（未恢复计为失败）" % threshold),
    }
    by_role = {}
    for role in ("attacker", "defender"):
        subset = [record for record in records if record["role"] == role]
        by_role[role] = mutation_summary_for(list(subset), threshold)
    summary["by_role"] = by_role
    return summary


def mutation_summary_for(records, threshold):
    with_moves = [record for record in records if record["post_switch_moves"] > 0]
    recovered = [record for record in with_moves
                 if record["first_recovery_step"] is not None]
    steps = [record["first_recovery_step"] for record in recovered]
    within = [step for step in steps if step <= threshold]
    return {
        "games": len(records),
        "denominator": len(with_moves),
        "no_post_switch_moves": len(records) - len(with_moves),
        "recovered": len(recovered),
        "unrecovered": len(with_moves) - len(recovered),
        "first_recovery_steps_mean": round4(statistics.mean(steps)) if steps else None,
        "six_step_rate": (round4(len(within) / len(with_moves)) if with_moves else None),
    }


def run_mutation(models, classes, openings, max_plies, switch_ply, limit):
    """按 (开局, 角色) 生成突变对局；``limit`` 上限，前几局就覆盖攻守两个角色。"""
    plan = []
    for opening in openings:
        for synthetic_side in (True, False):
            plan.append((opening, synthetic_side))
    if limit > 0:
        plan = plan[:max(1, limit)]
    records = []
    for opening, synthetic_side in plan:
        records.append(simulate_mutation_game(models, classes, opening,
                                              synthetic_side, max_plies, switch_ply))
    return records


# ---------------------------------------------------------------------------
# 汇总与报告
# ---------------------------------------------------------------------------

def example_selection(cases, limit):
    """按风格轮转取案例，保证三种风格都有代表；不足则补足。"""
    if limit <= 0:
        return []
    buckets = defaultdict(list)
    for case in cases:
        buckets[case["true_style"]].append(case)
    selected = []
    order = [style for style in STYLE.STYLES if buckets.get(style)]
    while len(selected) < limit and any(buckets[style] for style in order):
        for style in order:
            if buckets[style] and len(selected) < limit:
                selected.append(buckets[style].pop(0))
    return selected


def offside_metrics(cases):
    stats = empty_group_stats()
    for case in cases:
        add_decision(stats, {"generic": case["generic_rank"],
                             "inferred_style": case["inferred_rank"],
                             "oracle_style": case["oracle_rank"]})
    return finalize_group_stats(stats)


def build_report(args, summary, model_meta, replay, collectors,
                 mutation_records, search_summary):
    choice = collectors["choice"]
    fallback_total = sum(collectors["fallback"].values())
    examples = annotated_examples(collectors["offside"], args.examples)
    report = {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/ml/eval_style_prediction.py",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ok": (not replay["mismatches"]) and (not replay["anomalies"]),
        "inputs": {
            "held_out": {"path": str(args.held_out),
                         "sha256": sha256_file(args.held_out)},
            "models": model_meta,
            "openings": {"path": str(args.openings),
                         "sha256": sha256_file(args.openings)},
            "frozen": {"path": str(args.frozen),
                       "sha256": sha256_file(args.frozen)},
            "held_out_seed": summary["evaluation"].get("seed"),
            "held_out_max_plies": summary["evaluation"].get("max_plies"),
        },
        "replay": replay,
        "config": {
            "min_obs": MIN_OBS,
            "confidence": CONFIDENCE,
            "gamma": GAMMA,
            "min_legal_for_update": MIN_LEGAL_FOR_UPDATE,
            "offside_generic_rank_min": OFFSIDE_GENERIC_RANK_MIN,
            "top_ks": list(TOP_KS),
            "mutation": {"switch_ply": MUTATION_SWITCH_PLY,
                         "before": MUTATION_BEFORE_STYLE,
                         "after": MUTATION_AFTER_STYLE,
                         "six_step_threshold": MUTATION_SIX_STEP_THRESHOLD},
            "search_comparison": search_summary.get("config"),
        },
        "definitions": {
            "decision": "trace 中的一手；choice = 该手至少 2 个合法着，forced 单独计数、"
                        "不计入 Top-k/平均名次",
            "rank": "1-based 名次；实际着不在该组排序里时记为 len+1",
            "top_k": "名次 <= k",
            "generic": "冻结 V4 的 order_moves（根节点搜索前的全量启发式排序）",
            "inferred_style": "在线后验选出的风格模型排序；冷启动/低置信时**完全**用 generic",
            "oracle_style": "真实风格模型排序（理想上界，仅离线参照）",
            "fallback": "观测数 < min_obs 记 cold_start；最大后验 < confidence 记 "
                        "low_confidence；两者都回退 generic",
            "offside": "通用名次 >= 4 且 win_now/cap/escape_gain/blocks_lane 至少一个 > 0 "
                       "且 loses_immediately() == False",
            "dedupe": ("主表按 (局面, 实际着) 在 8 个 D4 变换下的**联合最小元** + 行动方"
                       "去重（只按棋盘取最小会在对称局面的稳定子群上失效）；同一键只取"
                       "遍历顺序（矩阵 → 对局 → ply）里的第一条，名次用该条实际观测到的"
                       "预测名次，不做代表元重算"),
            "dedupe_appendix": "per_move_* 是逐手不去重的同口径附表，只用于对照",
            "prediction_boundary": "预测只读当前棋盘与该执棋方自己已发生的走法；"
                                   "实际着在预测完成后才更新该方后验；每局/每方独立",
        },
        "scope": {
            "data": ("style-held-out.json 只有 108 局摘要（结果/终局/plies），没有逐手；"
                     "逐手 trace 由本工具用同一个 play_game 重放得到"),
            "trust": ("只有 replay.mismatches 为空且 ok=True 时，prediction / offside / "
                      "mutation 的数字才可引用；ok=False 说明重放已经偏离原摘要"),
            "labels": ("偏锋标签由通用排序名次 + 四个战术特征 + 精确一步检查算出，"
                       "不读对手风格标签；但依赖冻结 V4 源码作为通用排序"),
            "prediction": ("inferred_style 只用该执棋方自己的历史；oracle_style 使用真实"
                           "风格标签，只是离线上界"),
            "search_comparison": "有界抽样，不是全量；抽样数与总数都写在报告里",
            "mutation": ("合成对手直接用导出的 Player 类（先 conservative、后 aggressive），"
                         "对局由课程裁判执行，因此轮换/终局/重复和棋都按裁判规则；"
                         "分母只含突变后仍有走法的局"),
        },
        "prediction": {
            "denominator": {"choice_decisions": choice,
                            "unique_decisions": len(collectors["seen_keys"]),
                            "duplicate_decisions": collectors["duplicate_decisions"],
                            "forced_decisions": collectors["forced"],
                            "legal_decisions": collectors["legal_total"]},
            "dedupe": {
                "key": "D4 联合最小元(局面, 实际着) + 行动方",
                "primary": "groups / by_style / by_side / offside 用去重后的首条观测",
                "traversal_order": "matrix → games_detail → trace（固定顺序）",
                "duplicates_removed": collectors["duplicate_decisions"],
                "appendix": "per_move_* 为逐手不去重版本",
            },
            "groups": finalize_group_stats(collectors["stats"]),
            "by_style": {style: finalize_group_stats(stats)
                         for style, stats in collectors["by_style"].items()},
            "by_side": {side: finalize_group_stats(stats)
                        for side, stats in collectors["by_side"].items()},
            "per_move_groups": finalize_group_stats(collectors["raw_stats"]),
            "per_move_by_style": {style: finalize_group_stats(stats)
                                  for style, stats in collectors["raw_by_style"].items()},
            "per_move_by_side": {side: finalize_group_stats(stats)
                                 for side, stats in collectors["raw_by_side"].items()},
            "fallback": {
                "cold_start": collectors["fallback"]["cold_start"],
                "low_confidence": collectors["fallback"]["low_confidence"],
                "fallback_total": fallback_total,
                "fallback_rate": round4(fallback_total / choice) if choice else None,
                "confident": collectors["confident"],
                "denominator": "choice_decisions（逐手；回退率描述在线运行，不按局面去重）",
            },
            "inferred_style_accuracy": {
                "confident_decisions": collectors["confident"],
                "correct": collectors["style_correct"],
                "rate": (round4(collectors["style_correct"] / collectors["confident"])
                         if collectors["confident"] else None),
                "active_style_counts": dict(collectors["active_counts"]),
                "note": "只在置信充分（未回退）的决策上统计，回退样本不计入正确率",
            },
            "offside": {
                "occurrences": collectors["offside_occurrences"],
                "unique_cases": len(collectors["offside"]),
                "duplicate_occurrences": collectors["offside_duplicates"],
                "groups": offside_metrics(collectors["offside"]),
                "note": ("occurrences 是逐手命中的次数；unique_cases 是 D4 去重后的案例数；"
                         "groups 只统计首条观测的名次，案例里保留原坐标便于复盘"),
            },
            "search_comparison": search_summary,
        },
        "mutation": {
            "label": "T2.2",
            "schedule": {"before_ply": "第 20 手之前",
                         "before_style": MUTATION_BEFORE_STYLE,
                         "from_ply": MUTATION_SWITCH_PLY,
                         "after_style": MUTATION_AFTER_STYLE,
                         "switch_rule": "按实际总 ply：ply + 1 < switch_ply 用 before",
                         "players": ("两边都是真实导出的 Player 类（render_agent/load_agent）；"
                                     "合成方在 ply 20 处换实例，对手固定 balanced"),
                         "referee": "required_files/Tablut.py（轮换、终局、重复和棋）"},
            "games": len(mutation_records),
            "roles": sorted({record["role"] for record in mutation_records}),
            "summary": mutation_summary(mutation_records),
            "per_game": [{"opening_id": record["opening_id"],
                          "role": record["role"],
                          "plies": record["plies"],
                          "end": record["end"],
                          "result": record.get("result"),
                          "post_switch_moves": record["post_switch_moves"],
                          "first_recovery_step": record["first_recovery_step"],
                          "error": record.get("error")}
                         for record in mutation_records],
            "samples": mutation_records[:2],
        },
        "examples": examples,
        "examples_replay": _examples_replay_summary(examples),
        "notes": [
            "108 局逐局重放：结果/终局/plies 与摘要逐项比对，任何不一致都让 ok=False。",
            "预测组只在 choice（合法着 >= 2）决策上统计；forced 单着另计。",
            "主表按 D4 联合键去重，同一键取固定遍历顺序的第一条观测名次；"
            "per_move_* 是逐手不去重的附表。",
            "完整搜索对比是有界抽样（见 sampled / total_choice_decisions），不是全量。",
            "突变恢复的分母只含突变后仍有走法的局；未恢复计为 6 步率的分母失败。",
            "oracle_style 只是离线上界参照，不能用于实盘决策。",
        ],
    }
    return report


def annotated_examples(cases, limit):
    """选案例并逐条做 prefix 复盘校验（board / side / move 同一套原始坐标）。"""
    selected = example_selection(cases, limit)
    out = []
    for case in selected:
        record = dict(case)
        ok, problem = replay_case(case)
        record["replay_ok"] = ok
        record["replay_problem"] = problem
        out.append(record)
    return out


def _examples_replay_summary(examples):
    return {"checked": len(examples),
            "ok": sum(1 for example in examples if example["replay_ok"]),
            "failed": [example["opening_id"] for example in examples
                       if not example["replay_ok"]]}


def compact_summary(report):
    prediction = report["prediction"]
    mutation = report["mutation"]["summary"]
    search = prediction["search_comparison"]
    return {
        "ok": report["ok"],
        "replayed_games": report["replay"]["replayed_games"],
        "expected_games": report["replay"]["expected_games"],
        "mismatches": len(report["replay"]["mismatches"]),
        "decisions": {"choice": prediction["denominator"]["choice_decisions"],
                      "unique": prediction["denominator"]["unique_decisions"],
                      "duplicates": prediction["denominator"]["duplicate_decisions"]},
        "groups": {group: {key: value[key] for key in ("decisions", "top1_rate",
                                                       "top3_rate", "top5_rate",
                                                       "mean_rank")}
                   for group, value in prediction["groups"].items()},
        "per_move_top3": {group: value["top3_rate"]
                          for group, value in prediction["per_move_groups"].items()},
        "fallback": prediction["fallback"],
        "inferred_style_accuracy": prediction["inferred_style_accuracy"]["rate"],
        "offside": {"occurrences": prediction["offside"]["occurrences"],
                    "unique": prediction["offside"]["unique_cases"]},
        "examples_replay": report["examples_replay"],
        "search_comparison": ({"sampled": search.get("sampled"),
                               "total": search.get("total_choice_decisions"),
                               "top3_rate": search.get("top3_rate")}
                              if search.get("enabled") else {"enabled": False}),
        "mutation": {"games": mutation["games"],
                     "denominator": mutation["denominator"],
                     "six_step_rate": mutation["six_step_rate"],
                     "recovered": mutation["recovered"],
                     "unrecovered": mutation["unrecovered"]},
    }


def _group_table(groups):
    header = ("group", "top1", "top3", "top5", "mean_rank", "n")
    widths = (16, 8, 8, 8, 10, 8)
    lines = ["".join(label.ljust(width) for label, width in zip(header, widths))]
    for group, value in groups.items():
        cells = (group,
                 "-" if value["top1_rate"] is None else "%.1f%%" % (100 * value["top1_rate"]),
                 "-" if value["top3_rate"] is None else "%.1f%%" % (100 * value["top3_rate"]),
                 "-" if value["top5_rate"] is None else "%.1f%%" % (100 * value["top5_rate"]),
                 "-" if value["mean_rank"] is None else "%.3f" % value["mean_rank"],
                 str(value["decisions"]))
        lines.append("".join(str(cell).ljust(width) for cell, width in zip(cells, widths)))
    return lines


def format_summary(report):
    prediction = report["prediction"]
    mutation = report["mutation"]["summary"]
    denominator = prediction["denominator"]
    lines = [
        "重放：%d / %d 局，不一致 %d"
        % (report["replay"]["replayed_games"], report["replay"]["expected_games"],
           len(report["replay"]["mismatches"])),
        "决策：choice %d（去重后 %d，重复 %d）/ forced %d"
        % (denominator["choice_decisions"], denominator["unique_decisions"],
           denominator["duplicate_decisions"], denominator["forced_decisions"]),
        "",
        "主表（D4 联合键去重，同一键取首条观测）：",
    ]
    lines.extend(_group_table(prediction["groups"]))
    lines.append("附表（逐手不去重，仅供对照）：")
    lines.extend(_group_table(prediction["per_move_groups"]))
    lines.append("回退：冷启动 %d / 低置信 %d / 回退率 %s / 置信正确率 %s"
                 % (prediction["fallback"]["cold_start"],
                    prediction["fallback"]["low_confidence"],
                    prediction["fallback"]["fallback_rate"],
                    prediction["inferred_style_accuracy"]["rate"]))
    lines.append("偏锋：逐手命中 %d / 唯一案例 %d"
                 % (prediction["offside"]["occurrences"],
                    prediction["offside"]["unique_cases"]))
    lines.append("案例复盘：%d / %d 通过"
                 % (report["examples_replay"]["ok"], report["examples_replay"]["checked"]))
    search = prediction["search_comparison"]
    if search.get("enabled"):
        lines.append("完整搜索（抽样 %d / %d）：Top-3 命中 %s，覆盖候选 %s"
                     % (search["sampled"], search["total_choice_decisions"],
                        search["top3_rate"], search["reported_rate"]))
    else:
        lines.append("完整搜索：未启用（--search-sample 0）")
    lines.append("突变：%d 局，分母 %d，6 步率 %s，未恢复 %d"
                 % (mutation["games"],
                    mutation["denominator"]["games_with_post_switch_moves"],
                    mutation["six_step_rate"], mutation["unrecovered"]))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--held-out", type=Path, default=DEFAULT_HELD_OUT,
                        help="风格留出摘要（108 局 + 逐局结果）")
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS,
                        help="六个已导出的风格权重 JSON 目录")
    parser.add_argument("--openings", type=Path, default=DEFAULT_OPENINGS,
                        help="开局库（提供 evaluation.openings 里的 12 个 ID）")
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN,
                        help="冻结 V4 源码（通用排序 + 完整搜索对比）")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="输出 JSON 路径")
    parser.add_argument("--limit-games", type=int, default=0,
                        help="抽样重放的局数（0 = 全部；>0 时报告里标记 sampled）")
    parser.add_argument("--examples", type=int, default=12,
                        help="报告里保留的可复盘偏锋案例数（0 = 不保留）")
    parser.add_argument("--search-sample", type=int, default=24,
                        help="完整搜索对比的抽样决策数（0 = 关闭）")
    parser.add_argument("--search-budget", type=float, default=0.05,
                        help="完整搜索对比里每手的单步预算（秒）")
    parser.add_argument("--search-depth", type=int, default=6,
                        help="完整搜索对比的深度上限")
    parser.add_argument("--mutation-games", type=int, default=24,
                        help="突变模拟的局数（0 = 只用前 2 局做冒烟）")
    parser.add_argument("--mutation-max-plies", type=int, default=60,
                        help="突变模拟一局最多走多少半回合")
    parser.add_argument("--format", choices=("json", "summary"), default="json",
                        help="stdout 输出格式（报告始终写到 --out）")
    args = parser.parse_args(argv)

    if args.search_sample < 0 or args.examples < 0 or args.limit_games < 0:
        parser.error("计数参数不能为负")
    if args.mutation_games < 0:
        parser.error("--mutation-games 不能为负")
    if args.mutation_max_plies < 4:
        parser.error("--mutation-max-plies 至少为 4")
    if args.search_budget <= 0.0:
        parser.error("--search-budget 必须为正")
    if args.search_depth < 1:
        parser.error("--search-depth 至少为 1")

    started = time.perf_counter()
    try:
        summary = load_summary(args.held_out)
        models, model_meta = load_models(args.models)
        opening_records = STYLE.load_openings(args.openings)
    except (OSError, ValueError) as error:
        parser.error(str(error))               # 输入/配置错误 -> 退出码 2
    frozen = STYLE.load_frozen(args.frozen)
    if frozen is None:
        parser.error("冻结 V4 源码不可用：%s" % args.frozen)
    if not hasattr(frozen, "Player"):
        parser.error("冻结 V4 源码里没有 Player：完整搜索对比无法进行")
    openings = {record["opening_id"]: record for record in opening_records}
    missing = [opening_id for opening_id in summary["evaluation"]["openings"]
               if opening_id not in openings]
    if missing:
        parser.error("开局库里找不到这些开局：%s" % ", ".join(missing))

    classes = {}
    for style in STYLE.STYLES:
        classes[style] = STYLE.load_agent(STYLE.render_agent(style, models), style)

    games = flatten_games(summary)
    replay, played, collectors = replay_games(
        games, openings, classes, int(summary["evaluation"].get("max_plies") or 160),
        args.limit_games, models, frozen,
        expected_traced=summary["evaluation"].get("traced_moves"))

    search_summary, _rows = run_search_comparison(
        frozen, args.frozen, played, args.search_sample, args.search_budget,
        args.search_depth)

    evaluation_openings = [openings[opening_id] for opening_id
                           in summary["evaluation"]["openings"]]
    mutation_records = run_mutation(
        models, classes, evaluation_openings, args.mutation_max_plies,
        MUTATION_SWITCH_PLY, 2 if args.mutation_games == 0 else args.mutation_games)

    report = build_report(args, summary, model_meta, replay,
                          collectors, mutation_records, search_summary)
    if args.limit_games:
        report["notes"].append("本次用 --limit-games %d 抽样重放，指标不是全量 108 局。"
                               % args.limit_games)
    report["seconds"] = round(time.perf_counter() - started, 3)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    if args.format == "summary":
        print(format_summary(report))
    else:
        print(json.dumps(compact_summary(report), ensure_ascii=False, indent=2))
    print("report: %s" % args.out, file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
