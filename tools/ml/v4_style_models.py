"""均衡 / 激进 / 保守风格对手：监督训练、导出与测评（Python 3.12 标准库）。

这个模块只做一件事：把"某种风格更愿意走哪些合法应手"变成一个可训练、可导出、
可对局的闭环，**不承诺提高总体棋力**。设计边界写在这里，免得被当成棋力增益：

1. **风格 = 对手自己的偏好，不是送子**。每种风格的教练策略是同一组特征的固定
   线性偏好（均衡 / 激进 / 保守），并且只在**通过精确检查的候选**里做选择：
   有立即赢就走立即赢；其余候选要先用精确的一步检查证明"下完这步对手没有立即
   获胜的应手"，才允许被计分。随机送王、硬塞已知坏着都不会进入训练数据。
2. **"偏锋"的证据分两类，且都不用胜率验收**：
   一类是**学生自己的走法**——导出的风格对手在真实裁判对局里实际走出的着法，在
   **通用排序**（冻结 V4 的 ``order_moves``）里排在前 3 之外、有明确战术目的
   （吃子 / 封逃路 / 推王出边 / 立即赢）、并通过精确一步检查；这类才是"模型提前
   识别"的直接证据。另一类是**教师短名单**指标：教练偏好选中的候选同样在通用
   排序里靠后，但它只是教师偏好，不是学生的决策，报告里单独标注、不与前者混用。
   如果某一轮没有采到学生实例，报告会明确写"只有 teacher 指标"。
3. **学习是近似的**：教练用带阶段系数的线性偏好（阶段由子力比推出），学生的特征
   里没有阶段项，所以学生只能逼近教练，而不是复述它。训练按开局分组留出，报告
   分行动方比较特征与 top-1。
4. **安全由代码保证，不由模型学**：导出的对手同样先查立即赢、再用精确一步检查
   过滤，只在这些候选里用线性权重挑一个；权重只是排序先验。
5. **对局用课程裁判**：交叉胜负矩阵由 ``required_files/Tablut.py`` 真实执裁，
   所有风格共用同一批测试开局与同一 ``--seed``（只影响开局抽样与训练打乱）。

用法::

    py -3.12 -B tools/ml/v4_style_models.py --stage all \
        --openings experiments/openings.json --out data/v4-style
    py -3.12 -B tools/ml/v4_style_models.py --stage train --epochs 60
    py -3.12 -B tools/ml/v4_style_models.py --stage evaluate --games-per-pair 2

产出：

* ``<out>/models/<style>-<side>.json``：权重与元数据（可复核、可重训）；
* ``<out>/agents/<style>/TeamXX.py``：独立、纯标准库、权重内嵌的风格对手，
  接口与课程 ``Player`` 一致（``play_attacker`` / ``play_defender``），可被
  ``experiments/arena.py`` 或裁判直接加载；
* ``<out>/style_report.json``：数据、训练指标、特征按行动方对比、交叉胜负矩阵、
  通用排序遗漏实例。

退出码：0 完成；2 数据不足（没有可训练的样本）；1 其它错误。
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
from pathlib import Path
import random
import sys
import time


SCHEMA_VERSION = 1
ROOT = Path(__file__).resolve().parents[2]
FROZEN_REL = Path("bots/versions/zdh-v4-search/TeamXX.py")
DEFAULT_OUT = ROOT / "data" / "v4-style"

BOARD_SIZE = 9
N_SQUARES = 81
CENTER = 40

EMPTY, CASTLE, ATTACKER, DEFENDER, KING = 0, 1, 2, 3, 4
CHAR_TO_CODE = {".": EMPTY, "X": CASTLE, "A": ATTACKER, "D": DEFENDER, "K": KING}
CODE_TO_CHAR = (".", "X", "A", "D", "K")
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))

ROWS = tuple(i // BOARD_SIZE for i in range(N_SQUARES))
COLS = tuple(i % BOARD_SIZE for i in range(N_SQUARES))
EDGE = tuple(ROWS[i] == 0 or ROWS[i] == BOARD_SIZE - 1
             or COLS[i] == 0 or COLS[i] == BOARD_SIZE - 1 for i in range(N_SQUARES))
EDGE_DIST = tuple(min(ROWS[i], COLS[i], BOARD_SIZE - 1 - ROWS[i],
                      BOARD_SIZE - 1 - COLS[i]) for i in range(N_SQUARES))
NEAR_CASTLE = tuple(
    (ROWS[i] == 4 and 2 < COLS[i] < 6) or (COLS[i] == 4 and 2 < ROWS[i] < 6)
    for i in range(N_SQUARES))

NEIGH = []
for _sq in range(N_SQUARES):
    _n = []
    for _dr, _dc in DIRS:
        _r, _c = ROWS[_sq] + _dr, COLS[_sq] + _dc
        _n.append(_r * BOARD_SIZE + _c if 0 <= _r < BOARD_SIZE and 0 <= _c < BOARD_SIZE else -1)
    NEIGH.append(tuple(_n))
NEIGH = tuple(NEIGH)

START_ROWS = (
    "...AAA...",
    "....A....",
    "....D....",
    "A...D...A",
    "AADDKDDAA",
    "A...D...A",
    "....D....",
    "....A....",
    "...AAA...",
)

STYLES = ("balanced", "aggressive", "conservative")
SIDES = ("attacker", "defender")

# 学生看到的特征。教练用其中若干项乘上阶段系数，学生没有阶段输入，必须逼近。
FEATURE_NAMES = (
    "win_now", "cap", "approach", "escape_gain", "shield", "enemy_adj",
    "rim", "near_castle", "king_move", "blocks_lane", "lane_open_delta", "edge_delta",
)

QUIET = contextlib.redirect_stdout(io.StringIO())


# ---------------------------------------------------------------------------
# 规则：与课程裁判逐条对齐的迷你引擎（只为特征与战术检查服务）
# ---------------------------------------------------------------------------

def decode(rows):
    """Nine string rows -> tuple of 81 codes (or ``None`` if unreadable)."""
    if not isinstance(rows, (list, tuple)) or len(rows) != BOARD_SIZE:
        return None
    codes = []
    for row in rows:
        if not isinstance(row, str) or len(row) != BOARD_SIZE:
            return None
        for char in row:
            code = CHAR_TO_CODE.get(char)
            if code is None:
                return None
            codes.append(code)
    return tuple(codes)


def encode(codes):
    return ["".join(CODE_TO_CHAR[codes[r * BOARD_SIZE + c]] for c in range(BOARD_SIZE))
            for r in range(BOARD_SIZE)]


def legal_moves(codes, side):
    """Referee move rules: slide over 'X', never land on it, stop at a piece."""
    wanted = (ATTACKER,) if side else (DEFENDER, KING)
    moves = []
    for sq in range(N_SQUARES):
        if codes[sq] not in wanted:
            continue
        row, col = ROWS[sq], COLS[sq]
        for dr, dc in DIRS:
            r, c = row + dr, col + dc
            while 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE:
                target = r * BOARD_SIZE + c
                cell = codes[target]
                if cell == EMPTY:
                    moves.append((sq, target))
                elif cell != CASTLE:
                    break
                r += dr
                c += dc
    return moves


def _captures(board, target, piece, captured):
    """The referee's ``test_captures`` on the post-move board."""
    row, col = ROWS[target], COLS[target]
    for dr, dc in DIRS:
        r1, c1 = row + dr, col + dc
        r2, c2 = row + 2 * dr, col + 2 * dc
        if not (0 <= r2 < BOARD_SIZE and 0 <= c2 < BOARD_SIZE):
            continue
        near = r1 * BOARD_SIZE + c1
        far = r2 * BOARD_SIZE + c2
        if piece in (DEFENDER, KING):
            if board[near] == ATTACKER and board[far] in (DEFENDER, KING, CASTLE):
                board[near] = EMPTY
                captured.append(ATTACKER)
        if piece == ATTACKER:
            if board[near] == DEFENDER:
                if board[far] in (ATTACKER, CASTLE):
                    board[near] = EMPTY
                    captured.append(DEFENDER)
                elif board[far] == KING and far == CENTER:
                    count = sum(1 for nb in NEIGH[CENTER]
                                if nb >= 0 and board[nb] == ATTACKER)
                    if count >= 3:
                        board[near] = EMPTY
                        captured.append(DEFENDER)
            elif board[near] == KING:
                king_sq = near
                if not NEAR_CASTLE[king_sq]:
                    if board[far] == ATTACKER:
                        board[near] = EMPTY
                        captured.append(KING)
                else:
                    count = sum(1 for nb in NEIGH[king_sq]
                                if nb >= 0 and board[nb] in (ATTACKER, CASTLE))
                    if count >= 4:
                        board[near] = EMPTY
                        captured.append(KING)


def apply_move(codes, side, move):
    """``(codes_after, captured_codes)``; never checks legality (callers do)."""
    board = list(codes)
    start, target = move
    piece = board[start]
    board[start] = CASTLE if start == CENTER else EMPTY
    board[target] = piece
    captured = []
    _captures(board, target, piece, captured)
    return tuple(board), tuple(captured)


def game_result(codes):
    """``'A'`` / ``'D'`` / ``None``: the referee's three decided conditions."""
    king = -1
    attackers = 0
    for sq in range(N_SQUARES):
        code = codes[sq]
        if code == KING:
            king = sq
        elif code == ATTACKER:
            attackers += 1
    if king < 0:
        return "A"
    if EDGE[king]:
        return "D"
    if attackers < 2:
        return "D"
    return None


def has_any_move(codes, side):
    wanted = (ATTACKER,) if side else (DEFENDER, KING)
    for sq in range(N_SQUARES):
        if codes[sq] not in wanted:
            continue
        for nb in NEIGH[sq]:
            if nb < 0:
                continue
            if codes[nb] == EMPTY:
                return True
            if codes[nb] == CASTLE:
                r, c = ROWS[sq], COLS[sq]
                dr, dc = ROWS[nb] - r, COLS[nb] - c
                r2, c2 = r + 2 * dr, c + 2 * dc
                if 0 <= r2 < BOARD_SIZE and 0 <= c2 < BOARD_SIZE \
                        and codes[r2 * BOARD_SIZE + c2] == EMPTY:
                    return True
    return False


def find_king(codes):
    for sq in range(N_SQUARES):
        if codes[sq] == KING:
            return sq
    return -1


def immediate_win(codes, side):
    """Exact: a legal move that decides the game now, or ``None``."""
    wanted = "A" if side else "D"
    for move in legal_moves(codes, side):
        after, _captured = apply_move(codes, side, move)
        if game_result(after) == wanted:
            return move
    return None


def loses_immediately(codes, side, move):
    """Exact one-ply check: does ``move`` hand the opponent a decided win?

    Referee precedence is respected: a decided result wins over the draw rules,
    and "opponent has no legal move" is a draw, not a loss.
    """
    lost_to = "D" if side else "A"
    after, _captured = apply_move(codes, side, move)
    result = game_result(after)
    if result is not None:
        return result == lost_to
    reply_side = not side
    if not has_any_move(after, reply_side):
        return False
    for reply in legal_moves(after, reply_side):
        reply_after, _ = apply_move(after, reply_side, reply)
        if game_result(reply_after) == lost_to:
            return True
    return False


def open_lanes(codes):
    """Number of king directions whose ray reaches the edge unobstructed."""
    king = find_king(codes)
    if king < 0:
        return 0
    lanes = 0
    for dr, dc in DIRS:
        r, c = ROWS[king] + dr, COLS[king] + dc
        clear = True
        while 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE:
            cell = codes[r * BOARD_SIZE + c]
            if cell not in (EMPTY, CASTLE):
                clear = False
                break
            r += dr
            c += dc
        if clear:
            lanes += 1
    return lanes


def on_open_lane(codes, target):
    """Is ``target`` on one of the king's still-open escape rays?"""
    king = find_king(codes)
    if king < 0:
        return False
    for dr, dc in DIRS:
        r, c = ROWS[king] + dr, COLS[king] + dc
        while 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE:
            sq = r * BOARD_SIZE + c
            cell = codes[sq]
            if cell not in (EMPTY, CASTLE):
                break
            if sq == target:
                return True
            r += dr
            c += dc
    return False


def phase_of(codes):
    """0..1 from the piece count (only the *teacher* sees this)."""
    pieces = sum(1 for code in codes if code in (ATTACKER, DEFENDER))
    phase = (pieces - 4) / 18.0
    return 0.0 if phase < 0.0 else 1.0 if phase > 1.0 else phase


# ---------------------------------------------------------------------------
# 特征
# ---------------------------------------------------------------------------

def features(codes, side, move):
    """The 12 student features for one (position, move); all bounded."""
    start, target = move
    piece = codes[start]
    after, captured = apply_move(codes, side, move)
    wanted = "A" if side else "D"
    win_now = 1.0 if game_result(after) == wanted else 0.0
    capture_count = sum(1 for code in captured if code != KING)
    king_before = find_king(codes)
    if king_before >= 0 and piece != KING:
        before = abs(ROWS[start] - ROWS[king_before]) + abs(COLS[start] - COLS[king_before])
        after_dist = abs(ROWS[target] - ROWS[king_before]) + abs(COLS[target] - COLS[king_before])
        approach = (before - after_dist) / 16.0
    else:
        approach = 0.0
    if piece == KING:
        escape_gain = (EDGE_DIST[start] - EDGE_DIST[target]) / 8.0
    else:
        escape_gain = 0.0
    own = (ATTACKER,) if side else (DEFENDER, KING)
    shield = 0
    enemy = 0
    for nb in NEIGH[target]:
        if nb < 0:
            continue
        cell = after[nb]
        if cell == EMPTY or cell == CASTLE:
            continue
        if cell in own:
            shield += 1
        else:
            enemy += 1
    return (
        win_now,
        capture_count / 3.0,
        approach,
        escape_gain,
        shield / 4.0,
        enemy / 4.0,
        1.0 if EDGE[target] else 0.0,
        1.0 if NEAR_CASTLE[target] else 0.0,
        1.0 if piece == KING else 0.0,
        1.0 if on_open_lane(codes, target) else 0.0,
        (open_lanes(after) - open_lanes(codes)) / 4.0,
        (EDGE_DIST[start] - EDGE_DIST[target]) / 8.0,
    )


# ---------------------------------------------------------------------------
# 教练策略（已知风格 = 固定偏好 + 阶段系数）
# ---------------------------------------------------------------------------

def teacher_score(style, side, vector, phase):
    """Style preference over the same features, scaled by the true phase.

    The student has no phase input, so it can only approximate these weights.
    """
    win_now, cap, approach, escape_gain, shield, enemy_adj, rim, near_castle, \
        king_move, blocks_lane, lane_delta, edge_delta = vector
    if style == "aggressive":
        if side:
            score = 4.0 * cap * (1.0 - phase) + 3.0 * approach + 1.2 * blocks_lane
            score += 0.4 * rim - 0.6 * enemy_adj
        else:
            # 守方激进：把王往边线冲，顺手吃攻方
            score = 4.0 * escape_gain + 2.0 * cap + 1.0 * king_move
            score += 0.3 * rim - 0.8 * enemy_adj
        return score
    if style == "conservative":
        if side:
            # 攻方保守：不主动兑子，先加固封锁与支援
            return (-2.0 * cap * phase + 0.8 * blocks_lane + 1.6 * shield
                    + 0.6 * near_castle - 1.0 * approach + 0.3 * rim)
        # 守方保守：王留在安全区，宁可被动也不开新出口
        return (-2.5 * escape_gain * phase + 2.4 * shield + 1.0 * near_castle
                - 1.4 * cap + 0.6 * edge_delta + 0.2 * rim)
    # balanced
    return (1.6 * cap + 1.4 * approach + 1.4 * escape_gain * (1.0 - phase)
            + 0.6 * shield + 0.4 * blocks_lane + 0.2 * rim - 0.3 * enemy_adj)


def teacher_pick(codes, side, style, width):
    """Return ``(target_move, candidates)`` for one position.

    ``candidates`` is a list of ``(move, vector, purpose)`` that have all passed
    the exact one-ply safety check; the target is the style's best among them.
    """
    moves = legal_moves(codes, side)
    if len(moves) < 2:
        return None, []
    won = immediate_win(codes, side)
    if won is not None:
        vector = features(codes, side, won)
        return won, [(won, vector, True)]
    phase = phase_of(codes)
    ranked = []
    for move in moves:
        vector = features(codes, side, move)
        ranked.append((teacher_score(style, side, vector, phase), move, vector))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    candidates = []
    for _score, move, vector in ranked:
        if loses_immediately(codes, side, move):
            continue
        purpose = (vector[0] > 0.0 or vector[1] > 0.0 or vector[3] != 0.0
                   or vector[9] > 0.0 or vector[8] > 0.0)
        candidates.append((move, vector, purpose))
        if len(candidates) >= width:
            break
    if not candidates:
        fallback = ranked[0][1]
        return fallback, [(fallback, ranked[0][2], False)]
    candidates.sort(key=lambda item: item[0])
    target = min(candidates, key=lambda item: -_raw_teacher_score(style, side, item[1], phase))[0]
    return target, candidates


def _raw_teacher_score(style, side, vector, phase):
    return teacher_score(style, side, vector, phase)


# ---------------------------------------------------------------------------
# 通用排序（冻结 V4 的 order_moves）与"遗漏"证据
# ---------------------------------------------------------------------------

def load_frozen(path):
    """Import the frozen V4 module for its *generic ordering* only."""
    import importlib.util
    path = Path(path).resolve()
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("style_generic_v4", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception:                        # noqa: BLE001 - optional dependency
        return None
    for name in ("Engine", "order_moves", "decode_board"):
        if not hasattr(module, name):
            return None
    return module


def generic_ranks(module, codes, side, moves):
    """``{move: rank}`` in the frozen search's own root ordering (0 = first)."""
    if module is None:
        return {}
    try:
        engine = module.Engine(bytearray(codes))
        ordered = module.order_moves(engine, list(moves), side)
    except Exception:                        # noqa: BLE001 - ordering is optional
        return {}
    return {move: index for index, move in enumerate(ordered)}


# ---------------------------------------------------------------------------
# 数据：用教练策略打真实对局并记录选择
# ---------------------------------------------------------------------------

def load_openings(path, max_openings=0):
    """Read an opening book; replay it with the local rules as a self-check."""
    records = []
    if path is not None and Path(path).is_file():
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        raw = payload.get("openings") if isinstance(payload, dict) else payload
        for record in raw or []:
            if not isinstance(record, dict):
                continue
            moves = []
            for raw_move in record.get("moves") or []:
                if len(raw_move) == 4:
                    flat = tuple(raw_move)
                else:
                    flat = (raw_move[0][0], raw_move[0][1], raw_move[1][0], raw_move[1][1])
                moves.append(flat)
            codes = decode(START_ROWS)
            playable = True
            for index, (sr, sc, tr, tc) in enumerate(moves):
                if (sr * BOARD_SIZE + sc, tr * BOARD_SIZE + tc) not in legal_moves(
                        codes, index % 2 == 0):
                    playable = False
                    break
                codes, _ = apply_move(codes, index % 2 == 0,
                                      (sr * BOARD_SIZE + sc, tr * BOARD_SIZE + tc))
            if not playable:
                continue
            final = record.get("final_board")
            if final:
                decoded = decode([str(row) for row in final])
                if decoded is not None and decoded != codes:
                    continue
            records.append({
                "opening_id": str(record.get("opening_id") or "standard"),
                "group": str(record.get("d4_canonical_hash") or record.get("opening_id")
                             or "standard"),
                "plies": len(moves),
                "moves": moves,
                "rows": encode(codes),
                "side_to_move": "attacker" if len(moves) % 2 == 0 else "defender",
            })
            if max_openings and len(records) >= max_openings:
                break
    if not records:
        records.append({"opening_id": "standard", "group": "standard", "plies": 0,
                        "moves": [], "rows": list(START_ROWS), "side_to_move": "attacker"})
    return records


def _play_coach_game(opening, style, max_plies, width, max_samples=0):
    """Deterministic coach game; returns the list of labelled positions.

    A position with fewer than two safe candidates teaches no ranking (a forced
    immediate win, a single legal move), so it is played but not recorded.
    """
    codes = decode(opening["rows"])
    side = opening["side_to_move"] == "attacker"
    played = 0
    samples = []
    while played < max_plies:
        if game_result(codes) is not None or not has_any_move(codes, side):
            break
        target, candidates = teacher_pick(codes, side, style, width)
        if target is None:
            break
        if len(candidates) < 2:
            # Forced or nearly forced: play it, but there is no preference to learn.
            codes, _ = apply_move(codes, side, target)
            side = not side
            played += 1
            continue
        rows = encode(codes)
        moves = [item[0] for item in candidates]
        vectors = [list(item[1]) for item in candidates]
        purposes = [bool(item[2]) for item in candidates]
        target_index = moves.index(target) if target in moves else 0
        samples.append({
            "style": style,
            "side": "attacker" if side else "defender",
            "group": opening["group"],
            "opening_id": opening["opening_id"],
            "ply": played + opening["plies"],
            "rows": rows,
            "moves": [[m[0] // BOARD_SIZE, m[0] % BOARD_SIZE,
                       m[1] // BOARD_SIZE, m[1] % BOARD_SIZE] for m in moves],
            "features": vectors,
            "purpose": purposes,
            "target": target_index,
        })
        codes, _ = apply_move(codes, side, target)
        side = not side
        played += 1
        if max_samples and len(samples) >= max_samples:
            break
    return samples


def build_dataset(openings, styles, positions_per_opening, max_plies, width):
    samples = []
    for style in styles:
        for opening in openings:
            samples.extend(_play_coach_game(opening, style, max_plies, width,
                                            positions_per_opening))
    return samples


def split_groups(samples, seed, val_share=0.25, test_share=0.25):
    """Group split by opening; never split one opening across sets."""
    groups = sorted({sample["group"] for sample in samples})
    rng = random.Random(seed)
    rng.shuffle(groups)
    if len(groups) < 3:
        return {group: "train" for group in groups}, groups
    val_count = max(1, int(round(len(groups) * val_share)))
    test_count = max(1, int(round(len(groups) * test_share)))
    assignment = {}
    for index, group in enumerate(groups):
        if index < val_count:
            assignment[group] = "val"
        elif index < val_count + test_count:
            assignment[group] = "test"
        else:
            assignment[group] = "train"
    return assignment, groups


# ---------------------------------------------------------------------------
# 训练：listwise softmax 回归（纯 Python，确定性）
# ---------------------------------------------------------------------------

def _softmax(scores):
    best = max(scores)
    exps = [math.exp(score - best) for score in scores]
    total = sum(exps)
    return [value / total for value in exps]


def _dot(weights, vector):
    return sum(weight * value for weight, value in zip(weights, vector))


def train_models(samples, assignment, epochs, lr, l2, seed, styles):
    """Train one linear ranker per (style, side); returns models + metrics."""
    rng = random.Random(seed)
    models = {}
    metrics = {}
    width = len(FEATURE_NAMES)
    for style in styles:
        for side in SIDES:
            bucket = [sample for sample in samples
                      if sample["style"] == style and sample["side"] == side]
            train = [sample for sample in bucket if assignment[sample["group"]] == "train"]
            val = [sample for sample in bucket if assignment[sample["group"]] == "val"]
            test = [sample for sample in bucket if assignment[sample["group"]] == "test"]
            weights = [0.0] * width
            bias = 0.0
            losses = []
            for _epoch in range(max(0, epochs)):
                order = list(range(len(train)))
                rng.shuffle(order)
                total = 0.0
                for index in order:
                    sample = train[index]
                    vectors = sample["features"]
                    if not vectors or sample["target"] >= len(vectors):
                        continue
                    scores = [_dot(weights, vector) + bias for vector in vectors]
                    probs = _softmax(scores)
                    total += -math.log(max(probs[sample["target"]], 1e-12))
                    for position, vector in enumerate(vectors):
                        coefficient = probs[position] - (1.0 if position == sample["target"] else 0.0)
                        if coefficient == 0.0:
                            continue
                        for feature in range(width):
                            weights[feature] -= lr * (coefficient * vector[feature]
                                                      + l2 * weights[feature])
                        bias -= lr * coefficient
                losses.append(total / max(1, len(train)))

            def top1(rows):
                if not rows:
                    return None, 0
                correct = 0
                for sample in rows:
                    scores = [_dot(weights, vector) + bias for vector in sample["features"]]
                    predicted = max(range(len(scores)), key=lambda i: (scores[i], -i))
                    correct += int(predicted == sample["target"])
                return correct / len(rows), len(rows)

            train_top1, train_n = top1(train)
            val_top1, val_n = top1(val)
            test_top1, test_n = top1(test)
            key = style + "|" + side
            models[key] = {"style": style, "side": side, "weights": weights, "bias": bias}
            metrics[key] = {
                "style": style, "side": side,
                "samples": {"train": train_n, "val": val_n, "test": test_n},
                "loss_first": losses[0] if losses else None,
                "loss_last": losses[-1] if losses else None,
                "top1": {"train": train_top1, "val": val_top1, "test": test_top1},
            }
    return models, metrics


def feature_means(samples, styles):
    """Mean feature vector of the teacher's chosen move, split by style and side."""
    means = {}
    for style in styles:
        means[style] = {}
        for side in SIDES:
            rows = [sample["features"][sample["target"]]
                    for sample in samples
                    if sample["style"] == style and sample["side"] == side
                    and sample["features"] and sample["target"] < len(sample["features"])]
            if not rows:
                means[style][side] = None
                continue
            means[style][side] = [round(sum(row[i] for row in rows) / len(rows), 4)
                                  for i in range(len(FEATURE_NAMES))]
    return means


# ---------------------------------------------------------------------------
# 导出：权重 JSON + 独立对手源码
# ---------------------------------------------------------------------------

AGENT_TEMPLATE = '''"""__STYLE__ style opponent, generated by tools/ml/v4_style_models.py.

Deterministic linear selection over 12 hand features with exact tactical guards:
an immediate win is always played; the candidate list is scanned in model order
and the first move proven not to lose at once is played.  The model only ranks
moves among that safe set - it can never make an unsafe move look safe.
Pure standard library, no data files beyond this source.
"""

STYLE = '__STYLE__'
BOARD_SIZE = 9
N_SQUARES = 81
CENTER = 40
EMPTY, CASTLE, ATTACKER, DEFENDER, KING = 0, 1, 2, 3, 4
CHAR_TO_CODE = {".": 0, "X": 1, "A": 2, "D": 3, "K": 4}
CODE_TO_CHAR = (".", "X", "A", "D", "K")
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
ROWS = tuple(i // BOARD_SIZE for i in range(N_SQUARES))
COLS = tuple(i % BOARD_SIZE for i in range(N_SQUARES))
EDGE = tuple(ROWS[i] == 0 or ROWS[i] == BOARD_SIZE - 1 or COLS[i] == 0
             or COLS[i] == BOARD_SIZE - 1 for i in range(N_SQUARES))
EDGE_DIST = tuple(min(ROWS[i], COLS[i], BOARD_SIZE - 1 - ROWS[i],
                      BOARD_SIZE - 1 - COLS[i]) for i in range(N_SQUARES))
NEAR_CASTLE = tuple((ROWS[i] == 4 and 2 < COLS[i] < 6)
                    or (COLS[i] == 4 and 2 < ROWS[i] < 6) for i in range(N_SQUARES))
NEIGH = []
for _sq in range(N_SQUARES):
    _list = []
    for _dr, _dc in DIRS:
        _r, _c = ROWS[_sq] + _dr, COLS[_sq] + _dc
        _list.append(_r * BOARD_SIZE + _c
                     if 0 <= _r < BOARD_SIZE and 0 <= _c < BOARD_SIZE else -1)
    NEIGH.append(tuple(_list))
NEIGH = tuple(NEIGH)

WEIGHTS = __WEIGHTS__
BIAS = __BIAS__


def _decode(board):
    codes = []
    for row in board:
        for char in row:
            codes.append(CHAR_TO_CODE[char])
    return tuple(codes)


def _legal(codes, side):
    wanted = (ATTACKER,) if side else (DEFENDER, KING)
    moves = []
    for sq in range(N_SQUARES):
        if codes[sq] not in wanted:
            continue
        row, col = ROWS[sq], COLS[sq]
        for dr, dc in DIRS:
            r, c = row + dr, col + dc
            while 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE:
                target = r * BOARD_SIZE + c
                cell = codes[target]
                if cell == EMPTY:
                    moves.append((sq, target))
                elif cell != CASTLE:
                    break
                r += dr
                c += dc
    return moves


def _captures(board, target, piece, captured):
    row, col = ROWS[target], COLS[target]
    for dr, dc in DIRS:
        r1, c1 = row + dr, col + dc
        r2, c2 = row + 2 * dr, col + 2 * dc
        if not (0 <= r2 < BOARD_SIZE and 0 <= c2 < BOARD_SIZE):
            continue
        near, far = r1 * BOARD_SIZE + c1, r2 * BOARD_SIZE + c2
        if piece in (DEFENDER, KING):
            if board[near] == ATTACKER and board[far] in (DEFENDER, KING, CASTLE):
                board[near] = EMPTY
                captured.append(ATTACKER)
        if piece == ATTACKER:
            if board[near] == DEFENDER:
                if board[far] in (ATTACKER, CASTLE):
                    board[near] = EMPTY
                    captured.append(DEFENDER)
                elif board[far] == KING and far == CENTER:
                    if sum(1 for nb in NEIGH[CENTER]
                           if nb >= 0 and board[nb] == ATTACKER) >= 3:
                        board[near] = EMPTY
                        captured.append(DEFENDER)
            elif board[near] == KING:
                if not NEAR_CASTLE[near]:
                    if board[far] == ATTACKER:
                        board[near] = EMPTY
                        captured.append(KING)
                elif sum(1 for nb in NEIGH[near]
                         if nb >= 0 and board[nb] in (ATTACKER, CASTLE)) >= 4:
                    board[near] = EMPTY
                    captured.append(KING)


def _apply(codes, side, move):
    board = list(codes)
    start, target = move
    piece = board[start]
    board[start] = CASTLE if start == CENTER else EMPTY
    board[target] = piece
    captured = []
    _captures(board, target, piece, captured)
    return tuple(board), tuple(captured)


def _result(codes):
    king = -1
    attackers = 0
    for sq in range(N_SQUARES):
        if codes[sq] == KING:
            king = sq
        elif codes[sq] == ATTACKER:
            attackers += 1
    if king < 0:
        return "A"
    if EDGE[king]:
        return "D"
    if attackers < 2:
        return "D"
    return None


def _any_move(codes, side):
    wanted = (ATTACKER,) if side else (DEFENDER, KING)
    for sq in range(N_SQUARES):
        if codes[sq] not in wanted:
            continue
        for nb in NEIGH[sq]:
            if nb < 0:
                continue
            if codes[nb] == EMPTY:
                return True
            if codes[nb] == CASTLE:
                dr, dc = ROWS[nb] - ROWS[sq], COLS[nb] - COLS[sq]
                r2, c2 = ROWS[sq] + 2 * dr, COLS[sq] + 2 * dc
                if 0 <= r2 < BOARD_SIZE and 0 <= c2 < BOARD_SIZE \\
                        and codes[r2 * BOARD_SIZE + c2] == EMPTY:
                    return True
    return False


def _king(codes):
    for sq in range(N_SQUARES):
        if codes[sq] == KING:
            return sq
    return -1


def _lanes(codes):
    king = _king(codes)
    if king < 0:
        return 0
    lanes = 0
    for dr, dc in DIRS:
        r, c = ROWS[king] + dr, COLS[king] + dc
        clear = True
        while 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE:
            if codes[r * BOARD_SIZE + c] not in (EMPTY, CASTLE):
                clear = False
                break
            r += dr
            c += dc
        if clear:
            lanes += 1
    return lanes


def _on_lane(codes, target):
    king = _king(codes)
    if king < 0:
        return False
    for dr, dc in DIRS:
        r, c = ROWS[king] + dr, COLS[king] + dc
        while 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE:
            sq = r * BOARD_SIZE + c
            if codes[sq] not in (EMPTY, CASTLE):
                break
            if sq == target:
                return True
            r += dr
            c += dc
    return False


def _wins_now(codes, side, move):
    after, _ = _apply(codes, side, move)
    return _result(after) == ("A" if side else "D")


def _loses_now(codes, side, move):
    after, _ = _apply(codes, side, move)
    result = _result(after)
    if result is not None:
        return result == ("D" if side else "A")
    reply_side = not side
    if not _any_move(after, reply_side):
        return False
    for reply in _legal(after, reply_side):
        reply_after, _ = _apply(after, reply_side, reply)
        if _result(reply_after) == ("D" if side else "A"):
            return True
    return False


def _features(codes, side, move):
    start, target = move
    piece = codes[start]
    after, captured = _apply(codes, side, move)
    cap = sum(1 for code in captured if code != KING)
    king = _king(codes)
    approach = 0.0
    if king >= 0 and piece != KING:
        before = abs(ROWS[start] - ROWS[king]) + abs(COLS[start] - COLS[king])
        later = abs(ROWS[target] - ROWS[king]) + abs(COLS[target] - COLS[king])
        approach = (before - later) / 16.0
    escape = (EDGE_DIST[start] - EDGE_DIST[target]) / 8.0 if piece == KING else 0.0
    own = (ATTACKER,) if side else (DEFENDER, KING)
    shield = enemy = 0
    for nb in NEIGH[target]:
        if nb < 0:
            continue
        cell = after[nb]
        if cell == EMPTY or cell == CASTLE:
            continue
        if cell in own:
            shield += 1
        else:
            enemy += 1
    return (
        1.0 if _wins_now(codes, side, move) else 0.0,
        cap / 3.0, approach, escape, shield / 4.0, enemy / 4.0,
        1.0 if EDGE[target] else 0.0,
        1.0 if NEAR_CASTLE[target] else 0.0,
        1.0 if piece == KING else 0.0,
        1.0 if _on_lane(codes, target) else 0.0,
        (_lanes(after) - _lanes(codes)) / 4.0,
        (EDGE_DIST[start] - EDGE_DIST[target]) / 8.0,
    )


def _score(side, vector):
    weights = WEIGHTS["attacker" if side else "defender"]
    return BIAS["attacker" if side else "defender"] + sum(
        weight * value for weight, value in zip(weights, vector))


def _public(move):
    return [[move[0] // BOARD_SIZE, move[0] % BOARD_SIZE],
            [move[1] // BOARD_SIZE, move[1] % BOARD_SIZE]]


class Player:
    """The exported style opponent; only the embedded weights differ."""

    def __init__(self):
        self.moves_played = 0

    def set_seed(self, seed):
        return self

    def _pick(self, board, side):
        codes = _decode(board)
        moves = _legal(codes, side)
        if not moves:
            return [[0, 3], [1, 3]]
        for move in moves:
            if _wins_now(codes, side, move):
                self.moves_played += 1
                return _public(move)
        ordered = sorted(moves, key=lambda move: (-_score(side, _features(codes, side, move)),
                                                  move))
        for move in ordered:
            if not _loses_now(codes, side, move):
                self.moves_played += 1
                return _public(move)
        self.moves_played += 1
        return _public(ordered[0])

    def play_attacker(self, board):
        return self._pick(board, True)

    def play_defender(self, board):
        return self._pick(board, False)
'''


def render_agent(style, models):
    weights = {}
    bias = {}
    for side in SIDES:
        model = models[style + "|" + side]
        weights[side] = [round(value, 8) for value in model["weights"]]
        bias[side] = round(model["bias"], 8)
    source = AGENT_TEMPLATE.replace("__STYLE__", style)
    source = source.replace("__WEIGHTS__", json.dumps(weights, sort_keys=True))
    source = source.replace("__BIAS__", json.dumps(bias, sort_keys=True))
    compile(source, "<style-agent-%s>" % style, "exec")
    return source


def export(models, out_dir, meta):
    out_dir = Path(out_dir)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    written = {"models": [], "agents": []}
    styles = sorted({key.split("|")[0] for key in models})
    for style in styles:
        for side in SIDES:
            model = models[style + "|" + side]
            payload = {
                "schema": SCHEMA_VERSION,
                "feature_names": list(FEATURE_NAMES),
                "style": style,
                "side": side,
                "weights": [round(value, 8) for value in model["weights"]],
                "bias": round(model["bias"], 8),
                "meta": dict(meta, style=style, side=side),
            }
            path = out_dir / "models" / ("%s-%s.json" % (style, side))
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
            written["models"].append(str(path))
        agent_dir = out_dir / "agents" / style
        agent_dir.mkdir(parents=True, exist_ok=True)
        agent_path = agent_dir / "TeamXX.py"
        agent_path.write_text(render_agent(style, models), encoding="utf-8")
        written["agents"].append(str(agent_path))
    return written


def load_agent(source, style):
    """Exec an exported agent source; returns its ``Player`` class."""
    namespace = {"__name__": "style_agent_" + style, "__file__": "<generated>"}
    exec(compile(source, "<style-agent-%s>" % style, "exec"), namespace)
    return namespace["Player"]


# ---------------------------------------------------------------------------
# 测评：课程裁判 + 交叉胜负矩阵
# ---------------------------------------------------------------------------

def _new_referee():
    """A referee that leaves the caller's global ``random`` untouched."""
    referee_dir = str(ROOT / "required_files")
    if referee_dir not in sys.path:
        sys.path.insert(0, referee_dir)
    from Tablut import Tablut
    state = random.getstate()
    try:
        return Tablut()
    finally:
        random.setstate(state)


def _valid(move):
    return (isinstance(move, (list, tuple)) and len(move) == 2
            and all(isinstance(point, (list, tuple)) and len(point) == 2
                    and all(type(value) is int and 0 <= value < BOARD_SIZE for value in point)
                    for point in move))


def play_game(attacker_cls, defender_cls, opening, max_plies, trace=None,
              attacker_tag=None, defender_tag=None):
    """Play one referee-judged game from an opening; returns a result dict.

    ``trace`` (optional list) receives one entry per accepted bot move, so the
    caller can audit what the *exported student* actually played.
    """
    game = _new_referee()
    game.past_positions = [game.compute_zobrist_hash(True)]
    over = False
    for index, (sr, sc, tr, tc) in enumerate(opening["moves"]):
        if not game.make_move(index % 2 == 0, [[sr, sc], [tr, tc]]):
            raise RuntimeError("illegal opening move in %s" % opening["opening_id"])
        with QUIET:
            over = game.check_if_game_over(not (index % 2 == 0))
        if over:
            raise RuntimeError("opening ends the game: %s" % opening["opening_id"])
    attacker = attacker_cls()
    defender = defender_cls()
    ply = len(opening["moves"])
    ended_by = "max_plies"
    while ply < max_plies:
        side = ply % 2 == 0
        board = [row[:] for row in game.board]
        player = attacker if side else defender
        try:
            move = player.play_attacker(board) if side else player.play_defender(board)
        except Exception as error:            # noqa: BLE001 - a policy crash is a loss
            return {"result": "defender_win" if side else "attacker_win",
                    "end_reason": "exception:%s" % type(error).__name__, "plies": ply}
        if not _valid(move):
            return {"result": "defender_win" if side else "attacker_win",
                    "end_reason": "illegal_move", "plies": ply}
        if not game.make_move(side, [[move[0][0], move[0][1]], [move[1][0], move[1][1]]]):
            return {"result": "defender_win" if side else "attacker_win",
                    "end_reason": "illegal_move", "plies": ply}
        if trace is not None:
            trace.append({"style": attacker_tag if side else defender_tag,
                          "board": ["".join(row) for row in board],
                          "side": side,
                          "move": [[move[0][0], move[0][1]],
                                   [move[1][0], move[1][1]]]})
        ply += 1
        with QUIET:
            over = game.check_if_game_over(not side)
        if over:
            ended_by = "referee"
            break
    if game.winner == "A" and ended_by == "referee":
        return {"result": "attacker_win", "end_reason": "king_captured", "plies": ply}
    if game.winner == "D" and ended_by == "referee":
        return {"result": "defender_win", "end_reason": "king_escaped", "plies": ply}
    if ended_by == "referee":
        return {"result": "draw", "end_reason": "draw", "plies": ply}
    return {"result": "draw", "end_reason": "max_plies", "plies": ply}


def evaluate(models, openings, styles, games_per_pair, max_plies, seed):
    """Cross-style matrix; returns ``(result, trace)``.

    The matrix is a sanity check that the exported agents play legal games - it is
    **not** the style acceptance metric.  ``trace`` holds the students' own moves
    for the evidence report.
    """
    sources = {style: render_agent(style, models) for style in styles}
    classes = {style: load_agent(sources[style], style) for style in styles}
    rng = random.Random(seed)
    selected = list(openings)
    rng.shuffle(selected)
    if games_per_pair and len(selected) > games_per_pair:
        selected = selected[:games_per_pair]
    matrix = []
    trace = []
    for attacker_style in styles:
        for defender_style in styles:
            tally = {"attacker_win": 0, "defender_win": 0, "draw": 0}
            details = []
            for opening in selected:
                outcome = play_game(classes[attacker_style], classes[defender_style],
                                    opening, max_plies, trace=trace,
                                    attacker_tag=attacker_style,
                                    defender_tag=defender_style)
                tally[outcome["result"]] += 1
                details.append({"opening_id": opening["opening_id"],
                                "result": outcome["result"],
                                "end_reason": outcome["end_reason"],
                                "plies": outcome["plies"]})
            matrix.append({
                "attacker": attacker_style,
                "defender": defender_style,
                "games": len(selected),
                "attacker_wins": tally["attacker_win"],
                "defender_wins": tally["defender_win"],
                "draws": tally["draw"],
                "attacker_point_rate": round(
                    (tally["attacker_win"] + 0.5 * tally["draw"]) / max(1, len(selected)), 4),
                "openings": [opening["opening_id"] for opening in selected],
                "games_detail": details,
            })
    result = {
        "seed": seed,
        "max_plies": max_plies,
        "openings": [opening["opening_id"] for opening in selected],
        "matrix": matrix,
        "traced_moves": len(trace),
        "notes": ["共享开局与种子；风格对手是确定性策略，重跑结果应完全一致。",
                  "矩阵只用于确认导出的对手能打完整合法对局；它不是风格验收指标。"],
    }
    return result, trace


# ---------------------------------------------------------------------------
# 通用排序遗漏实例
# ---------------------------------------------------------------------------

def find_misses(models, samples, assignment, frozen, limit, min_generic_rank=3):
    """Real positions where the generic ordering undervalued the style's choice."""
    examples = []
    if frozen is None:
        return examples, "frozen ordering unavailable"
    for sample in samples:
        if assignment[sample["group"]] == "train":
            continue
        if sample["target"] >= len(sample["moves"]):
            continue
        if not sample["purpose"][sample["target"]]:
            continue
        codes = decode(sample["rows"])
        if codes is None:
            continue
        side = sample["side"] == "attacker"
        moves = [(move[0] * BOARD_SIZE + move[1], move[2] * BOARD_SIZE + move[3])
                 for move in sample["moves"]]
        ranks = generic_ranks(frozen, codes, side, moves)
        model = models[sample["style"] + "|" + sample["side"]]
        scored = [(model["bias"] + _dot(model["weights"], vector), index)
                  for index, vector in enumerate(sample["features"])]
        model_rank = {index: rank for rank, (_value, index)
                      in enumerate(sorted(scored, key=lambda item: (-item[0], item[1])))}
        target = sample["target"]
        target_move = moves[target]
        generic = ranks.get(target_move)
        if generic is None or generic < min_generic_rank or model_rank.get(target) != 0:
            continue
        examples.append({
            "source": "teacher_shortlist",
            "style": sample["style"],
            "side": sample["side"],
            "group": sample["group"],
            "opening_id": sample["opening_id"],
            "ply": sample["ply"],
            "board": sample["rows"],
            "move": sample["moves"][target],
            "generic_rank": generic,
            "generic_top": [[move[0] // BOARD_SIZE, move[0] % BOARD_SIZE,
                             move[1] // BOARD_SIZE, move[1] % BOARD_SIZE]
                            for move in sorted(ranks, key=lambda mv: ranks[mv])[:3]],
            "model_score": round(scored[target][0], 6),
            "features": dict(zip(FEATURE_NAMES, [round(v, 4) for v in sample["features"][target]])),
            "teacher_purpose": True,
        })
        if limit and len(examples) >= limit:
            break
    return examples, None


def _square_move(move):
    """``[[r, c], [r, c]]`` or ``[sr, sc, er, ec]`` -> ``(from_sq, to_sq)``."""
    if not isinstance(move, (list, tuple)):
        return None
    try:
        if len(move) == 4:
            return (int(move[0]) * BOARD_SIZE + int(move[1]),
                    int(move[2]) * BOARD_SIZE + int(move[3]))
        if len(move) == 2:
            return (int(move[0][0]) * BOARD_SIZE + int(move[0][1]),
                    int(move[1][0]) * BOARD_SIZE + int(move[1][1]))
    except (TypeError, IndexError, ValueError):
        return None
    return None


def collect_student_evidence(trace, frozen, limit=8, min_generic_rank=3):
    """Moves the **exported students actually played** that the generic ordering missed.

    Eligibility is deliberately narrow: the move must be legal, proven safe by the
    exact one-ply check, ranked outside the generic top-``min_generic_rank``, and
    tactically purposeful (capture / lane block / king push / immediate win).  An
    unsafe move is never quoted as evidence.
    """
    examples = []
    if frozen is None:
        return examples, "frozen ordering unavailable"
    for entry in trace or []:
        codes = decode(entry.get("board"))
        if codes is None:
            continue
        side = bool(entry.get("side"))
        move = _square_move(entry.get("move"))
        if move is None:
            continue
        moves = legal_moves(codes, side)
        if move not in moves:
            continue
        ranks = generic_ranks(frozen, codes, side, moves)
        rank = ranks.get(move)
        if rank is None or rank < min_generic_rank:
            continue
        vector = features(codes, side, move)
        purpose = (vector[0] > 0.0 or vector[1] > 0.0 or vector[3] != 0.0
                   or vector[8] > 0.0 or vector[9] > 0.0)
        if not purpose:
            continue
        if loses_immediately(codes, side, move):
            continue
        examples.append({
            "source": "student_game",
            "style": entry.get("style"),
            "side": "attacker" if side else "defender",
            "board": list(entry["board"]),
            "move": [move[0] // BOARD_SIZE, move[0] % BOARD_SIZE,
                     move[1] // BOARD_SIZE, move[1] % BOARD_SIZE],
            "generic_rank": rank,
            "generic_top": [[mv[0] // BOARD_SIZE, mv[0] % BOARD_SIZE,
                             mv[1] // BOARD_SIZE, mv[1] % BOARD_SIZE]
                            for mv in sorted(ranks, key=lambda item: ranks[item])[:3]],
            "features": dict(zip(FEATURE_NAMES,
                                 [round(value, 4) for value in vector])),
        })
        if limit and len(examples) >= limit:
            break
    note = None
    if not examples:
        note = ("本轮没有出现『学生实际走法在通用排序 top-3 之外且具备战术目的』的实例；"
                "报告里只有 teacher 指标，不能据此声称学生学到了偏锋。")
    return examples, note


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument("--openings", type=Path,
                        help="开局库 JSON（缺省用标准初始局面）")
    parser.add_argument("--max-openings", type=int, default=4,
                        help="最多用几个开局（0 = 全部）")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--styles", nargs="+", default=list(STYLES), choices=STYLES)
    parser.add_argument("--positions-per-opening", type=int, default=12,
                        help="每个开局最多取几个教练局面（0 = 全部）")
    parser.add_argument("--max-plies", type=int, default=60,
                        help="一局最多走多少半回合（数据与对局共用）")
    parser.add_argument("--width", type=int, default=6,
                        help="每个局面最多保留几个通过安全检查的候选")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--games-per-pair", type=int, default=2,
                        help="每个有序风格对用几个开局（0 = 全部）")
    parser.add_argument("--miss-limit", type=int, default=8)
    parser.add_argument("--bot", type=Path, default=ROOT / FROZEN_REL,
                        help="通用排序来源（冻结 V4）；缺失时跳过遗漏报告")
    args = parser.parse_args(argv)

    if args.max_plies < 4:
        parser.error("--max-plies 至少为 4")
    if args.width < 2:
        parser.error("--width 至少为 2")
    if args.stage in ("all", "train") and args.epochs < 1:
        parser.error("--epochs 至少为 1")

    started = time.perf_counter()
    openings = load_openings(args.openings, args.max_openings)
    samples = []
    models = {}
    metrics = {}
    assignment = {}
    teacher_examples, teacher_note = [], None
    student_examples, student_note = [], None
    report = {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/ml/v4_style_models.py",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": args.seed,
        "styles": list(args.styles),
        "feature_names": list(FEATURE_NAMES),
        "config": {"max_plies": args.max_plies, "width": args.width,
                   "epochs": args.epochs, "lr": args.lr, "l2": args.l2,
                   "openings": [opening["opening_id"] for opening in openings]},
        "ok": False,
    }

    if args.stage in ("all", "train"):
        samples = build_dataset(openings, args.styles, args.positions_per_opening,
                                args.max_plies, args.width)
        if not samples:
            report["reason"] = "no_samples"
            print(json.dumps(report, ensure_ascii=False, indent=2), file=sys.stderr)
            return 2
        assignment, groups = split_groups(samples, args.seed)
        models, metrics = train_models(samples, assignment, args.epochs, args.lr,
                                       args.l2, args.seed, args.styles)
        meta = {"trained_by": "tools/ml/v4_style_models.py", "seed": args.seed,
                "epochs": args.epochs, "lr": args.lr, "l2": args.l2,
                "features": list(FEATURE_NAMES)}
        written = export(models, args.out, meta)
        frozen = load_frozen(args.bot)
        teacher_examples, teacher_note = find_misses(
            models, samples, assignment, frozen, args.miss_limit)
        report.update({
            "dataset": {
                "samples": len(samples),
                "groups": len(groups),
                "split": {name: sum(1 for sample in samples
                                    if assignment[sample["group"]] == name)
                          for name in ("train", "val", "test")},
                "by_style_side": {
                    "%s|%s" % (style, side): sum(
                        1 for sample in samples
                        if sample["style"] == style and sample["side"] == side)
                    for style in args.styles for side in SIDES},
                "group_assignment": assignment,
            },
            "training": metrics,
            "feature_means": feature_means(samples, args.styles),
            "exports": written,
        })

    if args.stage in ("all", "evaluate"):
        if not models:
            model_dir = Path(args.out) / "models"
            if not model_dir.is_dir():
                parser.error("没有可评测的模型：先跑 --stage train")
            for style in args.styles:
                for side in SIDES:
                    path = model_dir / ("%s-%s.json" % (style, side))
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    models[style + "|" + side] = {
                        "style": style, "side": side,
                        "weights": list(payload["weights"]), "bias": payload["bias"]}
        evaluation, student_trace = evaluate(models, openings, args.styles,
                                            args.games_per_pair, args.max_plies, args.seed)
        report["evaluation"] = evaluation
        student_examples, student_note = collect_student_evidence(
            student_trace, load_frozen(args.bot), args.miss_limit)

    if args.stage == "train":
        student_note = "本轮只跑训练/导出，没有学生真实对局证据；报告里只有 teacher 指标。"
    if args.stage == "evaluate":
        teacher_note = "本轮只跑评测，没有重算 teacher 指标。"

    report["evidence"] = {
        "teacher_shortlist": {
            "metric": "教师偏好，不是学生决策；只用于说明教练策略确实偏离通用排序",
            "rule": "teacher move has a tactical purpose, generic rank >= 3, "
                    "model rank 0, held-out group only",
            "examples": teacher_examples,
            "note": teacher_note,
        },
        "student_games": {
            "metric": "导出对手在真实裁判对局里实际走出的着法：通用排序 top-3 之外、"
                      "有战术目的、通过精确一步安全检查",
            "examples": student_examples,
            "note": student_note,
            "checked_moves": report.get("evaluation", {}).get("traced_moves"),
        },
        "win_rate": "交叉胜负矩阵只确认导出的对手能打完整合法对局，不是风格验收指标。",
    }

    report["ok"] = bool(models)
    report["seconds"] = round(time.perf_counter() - started, 3)
    args.out.mkdir(parents=True, exist_ok=True)
    target = Path(args.out) / "style_report.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps({
        "ok": report["ok"],
        "report": str(target),
        "samples": len(samples),
        "models": {key: value["top1"]["test"] for key, value in metrics.items()},
        "evidence": {"teacher": len(teacher_examples), "student": len(student_examples)},
        "matrix_games": sum(entry["games"] for entry in
                            report.get("evaluation", {}).get("matrix", [])),
    }, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(1)
