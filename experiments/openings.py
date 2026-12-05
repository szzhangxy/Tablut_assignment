"""可复现、经课程裁判核验的 Tablut 开局库。

这里的每一条棋谱都是**生成**出来的：固定种子 -> 浅层温度抽样 -> 课程裁判
（``required_files/Tablut.py``）逐步重放。没有任何手写走法，也没有从对局
记录里挑棋谱。生成器是 ``(count, seed_base, layers, styles)`` 的纯函数，
同样参数生成同样的 JSON（含哈希、顺序、字段），因此 ``openings.json`` 可随时
重建并 diff。

用法::

    py -3.12 -B experiments/openings.py generate
    py -3.12 -B experiments/openings.py verify experiments/openings.json
    py -3.12 -B experiments/openings.py summary

扩展后的生成/校验选项（docs/zdh-v4-round2-plan.txt §3 T0）::

    # 60 个全偶数开局：--plies 把 60 个开局均匀分到这些层，默认不含 standard
    py -3.12 -B experiments/openings.py generate --count 60 --plies 2 4 6 8 ^
        --seed-base 200000 ^
        --exclude-books experiments/openings.json data/v4-optimization/held-out-mixed.json ^
        --output experiments/openings-release-60.json

    # 60 个混合开局：30 个偶数 + 30 个奇数（攻方先续 30 / 守方先续 30）
    py -3.12 -B experiments/openings.py generate --count 60 --plies 2 4 6 3 5 7 ^
        --seed-base 210000 ^
        --exclude-books experiments/openings.json data/v4-optimization/held-out-mixed.json ^
        experiments/openings-release-60.json ^
        --output experiments/openings-mixed-60.json

    # 校验（默认按库内 generator.count 核对条数；可加 --exclude-books 查零重合）
    py -3.12 -B experiments/openings.py verify experiments/openings-release-60.json ^
        --exclude-books experiments/openings.json data/v4-optimization/held-out-mixed.json

``--exclude-books`` 的排除口径是"**含行动方**的 D4 规范哈希"：每份被排除的库
逐条按 ``final_board`` 重算 8 个二面体变换下的裁判 Zobrist 最小值，新开局只要
落在同一个（局面, 行动方）等价类里就被丢弃。``standard`` 是各库共同的锚点，
不计入重合。

设计要点（对应 docs/zdh-v4-plan.md §3.1 与 §7）：

* 长度 L ∈ {2, 4, 6, 8} 半回合，按长度与风格分层，共 40 个开局（含 standard）。
* 过滤：非终局；双方均无 1 步直接胜着；攻方 ≥ 14 且守方 ≥ 7；静态位置分
  ``|score| ≤ 180``。位置分**不含子力**，子力单独过滤，否则 1000 量级的子力
  项会让 180 的阈值失去意义。
* D4 去重：8 个二面体变换下取最小规范哈希，哈希由裁判自己的
  ``compute_zobrist_hash`` 计算并**包含行动方**，所以"同构且同行动方"才算重复。
* 每条记录保留完整 ``moves``，由 ``matches.RecordedTablut.apply_opening``
  交给真裁判逐手重放，初始局面与所有中间局面都进裁判的 ``past_positions``。
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import random
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFEREE_DIR = PROJECT_ROOT / "required_files"
if str(REFEREE_DIR) not in sys.path:
    sys.path.insert(0, str(REFEREE_DIR))

import Tablut as referee_module  # noqa: E402  (course referee)


def new_referee():
    """一个全新裁判实例，且不扰动调用方的全局 ``random`` 状态。

    ``Tablut.__init__`` 里会 ``random.seed(42)`` 来建 Zobrist 表；生成器和测试
    都用独立 ``random.Random`` 实例，所以这里恢复全局状态，避免"读一个文件就
    改了别人的随机流"。
    """
    state = random.getstate()
    try:
        return referee_module.Tablut()
    finally:
        random.setstate(state)


BOARD_SIZE = 9
START_ROWS = tuple("".join(row) for row in new_referee().board)
DIRECTIONS = ((-1, 0), (0, -1), (1, 0), (0, 1))

# ---------------------------------------------------------------
# 生成参数（改动这里等于换一代开局库，必须同时更新 openings.json）
# ---------------------------------------------------------------

OPENING_PLIES = (2, 4, 6, 8)
SUPPORTED_OPENING_PLIES = tuple(range(1, max(OPENING_PLIES) + 1))
OPENING_COUNT = 40
SEED_BASE = 10000
# 39 个分层开局 + 1 个 standard。8 半回合层少一个，总数正好 40。
DEFAULT_LAYERS = ((2, 10), (4, 10), (6, 10), (8, 9))
STYLES = ("press", "flank", "egress")
STYLE_LABELS = {
    "press": "攻方主动压迫",
    "flank": "攻方侧翼调动",
    "egress": "守方出王倾向",
    "standard": "标准初始局面",
}
TEMPERATURES = {"press": 55.0, "flank": 70.0, "egress": 55.0}
SEARCH_DEPTH = 2          # 根着 + 一轮应手；宽度受限，见 CANDIDATE_WIDTH
CANDIDATE_WIDTH = 14      # 每个半回合只对先验最好的 14 个着法做浅层评估
MIN_ATTACKERS = 14
MIN_DEFENDERS = 7
MAX_POSITIONAL_SCORE = 180
MAX_ATTEMPTS_PER_SLOT = 120
DEFAULT_OPENING_ID = "standard"
# 开局 ID 前缀：默认 ``op_04_press_01``。新库可换成 ``rel60`` / ``mix60`` 之类的
# 可辨识前缀，这样两份新库的 ID 在 arena 批次里不会互相撞名。
DEFAULT_ID_PREFIX = "op"
DEFAULT_OUTPUT = Path(__file__).with_name("openings.json")
SCHEMA_VERSION = 1

QUIET = contextlib.redirect_stdout(io.StringIO())


# ---------------------------------------------------------------
# 棋盘工具（只读字符串棋盘，走法一律交给裁判执行）
# ---------------------------------------------------------------

def _king_square(rows):
    for r in range(BOARD_SIZE):
        index = rows[r].find("K")
        if index >= 0:
            return (r, index)
    return None


def _edge_distance(row, col):
    return min(row, col, BOARD_SIZE - 1 - row, BOARD_SIZE - 1 - col)


def material(rows):
    """``(attackers, defenders)``：王不计入任何一方子力。"""
    attackers = sum(row.count("A") for row in rows)
    defenders = sum(row.count("D") for row in rows)
    return attackers, defenders


def legal_moves(rows, attacker):
    """裁判口径的合法走法：目标必须是 ``'.'``，``'X'`` 可穿不可落。"""
    wanted = ("A",) if attacker else ("D", "K")
    moves = []
    for row in range(BOARD_SIZE):
        line = rows[row]
        for column in range(BOARD_SIZE):
            if line[column] not in wanted:
                continue
            for dr, dc in DIRECTIONS:
                r, c = row + dr, column + dc
                while 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE:
                    cell = rows[r][c]
                    if cell == ".":
                        moves.append((row, column, r, c))
                    elif cell != "X":
                        break
                    r += dr
                    c += dc
    return moves


def _apply(referee, rows, attacker, move):
    """用真裁判走一步，返回新的字符串棋盘；非法走法直接抛错。"""
    referee.board = [list(row) for row in rows]
    referee.rounds_played = 0
    if not referee.make_move(attacker, [[move[0], move[1]], [move[2], move[3]]]):
        raise ValueError("illegal move %r" % (move,))
    return ["".join(row) for row in referee.board]


def _terminal_winner(rows):
    """裁判的前三条胜负判定（王到边 / 无王 / 攻方少于两个），不看和棋规则。"""
    king = None
    attackers = 0
    for row in range(BOARD_SIZE):
        line = rows[row]
        for column in range(BOARD_SIZE):
            cell = line[column]
            if cell == "K":
                if row in (0, BOARD_SIZE - 1) or column in (0, BOARD_SIZE - 1):
                    return "D"
                king = (row, column)
            elif cell == "A":
                attackers += 1
    if king is None:
        return "A"
    if attackers < 2:
        return "D"
    return None


def replay_opening(referee, moves):
    """从标准初始局面重放开局，逐手调用真裁判，返回每步之后的棋盘。

    每手之后都调用 ``check_if_game_over``，与 ``Tablut.play`` 完全一致：这样
    ``past_positions`` 里才有初始局面和全部中间局面，``rounds_played`` 也等于
    真实半回合数。开局若已终局则抛 ``ValueError``（开局库不允许终局开局）。
    """
    referee.board = [list(row) for row in START_ROWS]
    referee.rounds_played = 0
    referee.winner = None
    referee.past_positions = [referee.compute_zobrist_hash(True)]
    boards = [list(START_ROWS)]
    for index, move in enumerate(moves):
        attacker = index % 2 == 0
        if not referee.make_move(attacker, [[move[0], move[1]], [move[2], move[3]]]):
            raise ValueError("第 %d 手非法：%r" % (index + 1, (move,)))
        boards.append(["".join(row) for row in referee.board])
        with QUIET:
            over = referee.check_if_game_over(not attacker)
        if over:
            raise ValueError("第 %d 手之后开局已终局（winner=%r）" % (index + 1, referee.winner))
    return boards


# ---------------------------------------------------------------
# D4 对称
# ---------------------------------------------------------------
# 每个变换把源格 (r, c) 映射到目标格；8 个变换构成二面体群 D4。
TRANSFORMS = (
    ("identity", lambda r, c: (r, c)),
    ("rot90", lambda r, c: (c, BOARD_SIZE - 1 - r)),
    ("rot180", lambda r, c: (BOARD_SIZE - 1 - r, BOARD_SIZE - 1 - c)),
    ("rot270", lambda r, c: (BOARD_SIZE - 1 - c, r)),
    ("mirror_rows", lambda r, c: (BOARD_SIZE - 1 - r, c)),
    ("mirror_cols", lambda r, c: (r, BOARD_SIZE - 1 - c)),
    ("transpose", lambda r, c: (c, r)),
    ("anti_transpose", lambda r, c: (BOARD_SIZE - 1 - c, BOARD_SIZE - 1 - r)),
)
TRANSFORM_NAMES = tuple(name for name, _ in TRANSFORMS)


def transform_rows(rows, index):
    """按第 ``index`` 个 D4 变换重排棋盘。"""
    func = TRANSFORMS[index][1]
    grid = [["."] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    for row in range(BOARD_SIZE):
        line = rows[row]
        for column in range(BOARD_SIZE):
            target_row, target_column = func(row, column)
            grid[target_row][target_column] = line[column]
    return ["".join(line) for line in grid]


def d4_canonical_hash(referee, rows, attacker_to_move):
    """8 个变换下最小的裁判 Zobrist 哈希（含行动方），16 位十六进制。"""
    best = None
    for index in range(len(TRANSFORMS)):
        referee.board = [list(row) for row in transform_rows(rows, index)]
        value = referee.compute_zobrist_hash(attacker_to_move)
        if best is None or value < best:
            best = value
    return format(best, "016x")


def flat_move(move):
    """``[[r, c], [r, c]]`` 或 ``[sr, sc, er, ec]`` -> 四元组。"""
    if not isinstance(move, (list, tuple)):
        raise ValueError("move must be a sequence: %r" % (move,))
    if len(move) == 4 and all(type(value) is int for value in move):
        return (move[0], move[1], move[2], move[3])
    if len(move) == 2 and all(
        isinstance(point, (list, tuple)) and len(point) == 2
        and all(type(value) is int for value in point)
        for point in move
    ):
        return (move[0][0], move[0][1], move[1][0], move[1][1])
    raise ValueError("move must be [[sr, sc], [er, ec]] or [sr, sc, er, ec]: %r" % (move,))


def d4_canonical_game_key(moves, limit=None):
    """整局（或前 ``limit`` 手）在 D4 下的规范键，用于棋谱去重统计。"""
    sequence = [flat_move(move) for move in moves]
    if limit is not None:
        sequence = sequence[:limit]
    keys = []
    for _name, func in TRANSFORMS:
        mapped = []
        for sr, sc, er, ec in sequence:
            from_row, from_column = func(sr, sc)
            to_row, to_column = func(er, ec)
            mapped.append((from_row, from_column, to_row, to_column))
        keys.append(tuple(mapped))
    return min(keys)


# ---------------------------------------------------------------
# 浅层启发式（选择用；过滤用的位置分是另一支）
# ---------------------------------------------------------------

def positional_score(rows):
    """攻方视角的静态位置分，**不含子力**，钳在 ±400。

    子力由 ``MIN_ATTACKERS`` / ``MIN_DEFENDERS`` 单独过滤；否则起手盘面就有
    ~+840 的子力差，``|score| <= 180`` 这条过滤条件永远不成立。
    """
    king = _king_square(rows)
    if king is None:
        return 400
    king_row, king_column = king
    if king_row in (0, BOARD_SIZE - 1) or king_column in (0, BOARD_SIZE - 1):
        return -400

    score = 0
    open_lanes = 0
    shortest_lane = BOARD_SIZE
    for dr, dc in DIRECTIONS:
        steps = 0
        row, column = king_row, king_column
        clear = True
        while True:
            row += dr
            column += dc
            if not (0 <= row < BOARD_SIZE and 0 <= column < BOARD_SIZE):
                break
            cell = rows[row][column]
            if cell == "." or cell == "X":
                steps += 1
            else:
                clear = False
                break
        if clear and steps:
            open_lanes += 1
            if steps < shortest_lane:
                shortest_lane = steps
    score -= 45 * open_lanes
    if open_lanes and shortest_lane <= 2:
        score -= 90

    mobility = 0
    adjacent_attackers = 0
    adjacent_defenders = 0
    for dr, dc in DIRECTIONS:
        row, column = king_row + dr, king_column + dc
        if not (0 <= row < BOARD_SIZE and 0 <= column < BOARD_SIZE):
            continue
        cell = rows[row][column]
        if cell == ".":
            mobility += 1
        elif cell == "A":
            adjacent_attackers += 1
        elif cell == "D":
            adjacent_defenders += 1
    score -= 10 * mobility
    score += 28 * adjacent_attackers
    score -= 14 * adjacent_defenders

    net = 0
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            if max(abs(dr), abs(dc)) != 2:
                continue
            row, column = king_row + dr, king_column + dc
            if 0 <= row < BOARD_SIZE and 0 <= column < BOARD_SIZE and rows[row][column] == "A":
                net += 1
    score += 6 * net
    return max(-400, min(400, score))


def _move_prior(rows, mover, move):
    """便宜的排序先验：靠近王（攻方）/靠近边（守王），不做任何模拟。"""
    start_row, start_column, end_row, end_column = move
    code = rows[start_row][start_column]
    prior = 0
    if code == "K":
        prior += 40 * (_edge_distance(start_row, start_column)
                       - _edge_distance(end_row, end_column))
    else:
        king = _king_square(rows)
        if king is not None and mover:
            before = abs(start_row - king[0]) + abs(start_column - king[1])
            after = abs(end_row - king[0]) + abs(end_column - king[1])
            prior += 6 * (before - after)
    return prior


def _opens_king_lane(rows, king_row, king_column, piece_row, piece_column):
    """该子是否是王某条射线上的第一个挡子（移开就等于打开一条逃路）。"""
    for dr, dc in DIRECTIONS:
        row, column = king_row + dr, king_column + dc
        while 0 <= row < BOARD_SIZE and 0 <= column < BOARD_SIZE:
            cell = rows[row][column]
            if cell == "." or cell == "X":
                row += dr
                column += dc
                continue
            if (row, column) == (piece_row, piece_column):
                return True
            break
    return False


def _style_bias(rows, mover, move, style):
    """风格只影响被塑造一方（攻方 press/flank、守方 egress）的选着。"""
    start_row, start_column, end_row, end_column = move
    if style == "press" and mover:
        king = _king_square(rows)
        if king is None:
            return 0
        before = abs(start_row - king[0]) + abs(start_column - king[1])
        after = abs(end_row - king[0]) + abs(end_column - king[1])
        return 8 * (before - after)
    if style == "flank" and mover:
        rim = end_row in (0, BOARD_SIZE - 1) or end_column in (0, BOARD_SIZE - 1)
        second = end_row in (1, BOARD_SIZE - 2) or end_column in (1, BOARD_SIZE - 2)
        return (10 if rim else 0) + (4 if second else 0)
    if style == "egress" and not mover:
        king = _king_square(rows)
        if king is None:
            return 0
        if rows[start_row][start_column] == "K":
            gain = _edge_distance(start_row, start_column) - _edge_distance(end_row, end_column)
            return 6 * gain + (12 if _edge_distance(end_row, end_column) == 1 else 0)
        # 王一开始被自己的守方围住，动不了；先把挡在射线上的守方挪开。
        if _opens_king_lane(rows, king[0], king[1], start_row, start_column):
            return 10
        return 0
    return 0


def _search(referee, rows, mover, depth):
    """无剪枝的浅层 negamax（mover 视角）；只用于给根着打分。"""
    winner = _terminal_winner(rows)
    if winner is not None:
        return 4000 if winner == ("A" if mover else "D") else -4000
    if depth <= 0:
        value = positional_score(rows)
        return value if mover else -value
    moves = legal_moves(rows, mover)
    if not moves:
        return 0                       # 裁判：无子可动是和棋
    moves.sort(key=lambda move: -_move_prior(rows, mover, move))
    best = 0
    seen = False
    for move in moves:
        child = _apply(referee, rows, mover, move)
        value = -_search(referee, child, not mover, depth - 1)
        if not seen or value > best:
            best = value
            seen = True
    return best


def _root_scores(referee, rows, mover, style):
    """先验最好的 ``CANDIDATE_WIDTH`` 个根着 -> ``[(move, score)]``，mover 视角。"""
    moves = legal_moves(rows, mover)
    if not moves:
        return []
    moves.sort(key=lambda move: -_move_prior(rows, mover, move))
    scored = []
    for move in moves[:CANDIDATE_WIDTH]:
        child = _apply(referee, rows, mover, move)
        value = -_search(referee, child, not mover, SEARCH_DEPTH - 1)
        scored.append((move, value + _style_bias(rows, mover, move, style)))
    return scored


def _sample(scored, rng, temperature):
    """按 Softmax((score - best) / temperature) 抽样。"""
    best = max(score for _move, score in scored)
    weights = [math.exp((score - best) / temperature) for _move, score in scored]
    total = sum(weights)
    if total <= 0.0:
        return scored[0][0]
    return rng.choices([move for move, _score in scored], weights=weights, k=1)[0]


# ---------------------------------------------------------------
# 过滤条件
# ---------------------------------------------------------------

def immediate_win(referee, rows, attacker):
    """该方是否存在一手直接获胜（不吃和棋、不算无子可动）。"""
    wanted = "A" if attacker else "D"
    for move in legal_moves(rows, attacker):
        if _terminal_winner(_apply(referee, rows, attacker, move)) == wanted:
            return True
    return False


def rejection_reasons(referee, rows, side_to_move):
    """返回拒绝原因列表；空列表表示这条开局满足全部过滤条件。"""
    reasons = []
    referee.board = [list(row) for row in rows]
    referee.rounds_played = 0
    referee.winner = None
    referee.past_positions = []
    with QUIET:
        if referee.check_if_game_over(side_to_move):
            reasons.append("terminal")
    attackers, defenders = material(rows)
    if attackers < MIN_ATTACKERS:
        reasons.append("attackers<{}".format(MIN_ATTACKERS))
    if defenders < MIN_DEFENDERS:
        reasons.append("defenders<{}".format(MIN_DEFENDERS))
    if not reasons and (immediate_win(referee, rows, True) or immediate_win(referee, rows, False)):
        reasons.append("immediate_win")
    if not reasons and abs(positional_score(rows)) > MAX_POSITIONAL_SCORE:
        reasons.append("positional>{}".format(MAX_POSITIONAL_SCORE))
    return reasons


def _play_sequence(referee, plies, style, rng):
    """从标准局面走 ``plies`` 手；中途走不通就在该层重抽，仍不行返回 ``None``。

    只重抽"坏的那一手"而不是整条序列：8 半回合的守方风格很容易让王直接逃到
    边上（裁判判守方胜），整条重抽会把生成器的产出率压得很低。
    """
    rows = list(START_ROWS)
    moves = []
    for ply in range(plies):
        mover = ply % 2 == 0
        if _terminal_winner(rows) is not None:
            return None
        scored = _root_scores(referee, rows, mover, style)
        if not scored:
            return None
        remaining = list(scored)
        chosen = None
        for _attempt in range(4):
            move = _sample(remaining, rng, TEMPERATURES[style])
            child = _apply(referee, rows, mover, move)
            if _terminal_winner(child) is None and legal_moves(child, not mover):
                chosen = (move, child)
                break
            remaining = [(candidate, score) for candidate, score in remaining
                         if candidate != move]
            if not remaining:
                return None
        if chosen is None:
            return None
        moves.append(chosen[0])
        rows = chosen[1]
    return moves, rows


# ---------------------------------------------------------------
# 记录与生成
# ---------------------------------------------------------------

def _record(rows, moves, style, plies, canonical, opening_seed, opening_id):
    attackers, defenders = material(rows)
    return {
        "opening_id": opening_id,
        "plies": plies,
        "moves": [[[move[0], move[1]], [move[2], move[3]]] for move in moves],
        "side_to_move": "attacker" if plies % 2 == 0 else "defender",
        "d4_canonical_hash": canonical,
        "style": style,
        "layer": plies,
        "opening_seed": opening_seed,
        "final_board": list(rows),
        "material": {"attackers": attackers, "defenders": defenders},
        "positional_score": positional_score(rows),
        "checks": {
            "terminal": False,
            "immediate_win": False,
            "attackers": attackers,
            "defenders": defenders,
            "positional_score": positional_score(rows),
            "d4_canonical_hash": canonical,
        },
    }


def standard_opening(referee=None):
    """``standard`` 开局：空 ``moves``，就是课程初始盘面。"""
    referee = referee or new_referee()
    rows = list(START_ROWS)
    attackers, defenders = material(rows)
    return {
        "opening_id": DEFAULT_OPENING_ID,
        "plies": 0,
        "moves": [],
        "side_to_move": "attacker",
        "d4_canonical_hash": d4_canonical_hash(referee, rows, True),
        "style": "standard",
        "layer": 0,
        "opening_seed": None,
        "final_board": rows,
        "material": {"attackers": attackers, "defenders": defenders},
        "positional_score": positional_score(rows),
        "checks": {
            "terminal": False,
            "immediate_win": False,
            "attackers": attackers,
            "defenders": defenders,
            "positional_score": positional_score(rows),
            "d4_canonical_hash": d4_canonical_hash(referee, rows, True),
        },
    }


def parse_layer_specs(values):
    """``["2:15", "4:15"]`` -> ``((2, 15), (4, 15))``；格式错误抛 ``ValueError``。"""
    layers = []
    for text in values or ():
        if ":" not in str(text):
            raise ValueError("层规格必须是 PLIES:COUNT：%r" % (text,))
        plies_text, count_text = str(text).split(":", 1)
        try:
            plies, number = int(plies_text), int(count_text)
        except ValueError:
            raise ValueError("层规格必须是两个整数：%r" % (text,))
        if number < 0:
            raise ValueError("层的开局数不能为负：%r" % (text,))
        layers.append((plies, number))
    return tuple(layers)


def _check_plies(plies, where):
    if plies not in SUPPORTED_OPENING_PLIES:
        raise ValueError("%s: plies %r 不在 %r" % (where, plies, SUPPORTED_OPENING_PLIES))


def layer_plan(count, plies=None, layers=None, include_standard=None):
    """把 ``--plies`` / ``--layers`` 与 ``--count`` 解析成显式分层计划。

    返回 ``{"count", "include_standard", "layers"}``；``layers`` 是
    ``((plies, number), ...)``，其和加上 standard（若包含）正好等于 ``count``。

    * ``plies``：这些层共同装下全部开局，按给定顺序均匀分配、余数从前往后；
      默认**不含** standard（``--standard`` 可显式要求含）。计划里的
      ``--plies 2 4 6 8`` 就是这样得到 60 个全偶数开局的。
    * ``layers``：显式 ``plies:number``；含不含 standard 由 ``count`` 推断
      （``count == 分层和 + 1`` 含，``count == 分层和`` 不含），也可显式指定。
    * 都不给：退回 ``DEFAULT_LAYERS``，只允许 ``count == OPENING_COUNT``。
    """
    if plies is not None and layers is not None:
        raise ValueError("--plies 与 --layers 只能给一个")

    if plies is not None:
        plies = tuple(int(value) for value in plies)
        if not plies:
            raise ValueError("--plies 不能为空")
        for value in plies:
            _check_plies(value, "--plies")
        if len(set(plies)) != len(plies):
            raise ValueError("--plies 有重复层：%r" % (plies,))
        include = False if include_standard is None else bool(include_standard)
        total = count - (1 if include else 0)
        if total < len(plies):
            raise ValueError("--count %d 不足以给 %d 层各分一个开局"
                             % (count, len(plies)))
        base, extra = divmod(total, len(plies))
        planned = tuple((value, base + (1 if index < extra else 0))
                        for index, value in enumerate(plies))
        return {"count": count, "include_standard": include,
                "layers": tuple(item for item in planned if item[1])}

    if layers is not None:
        planned = tuple((int(value), int(number)) for value, number in layers)
        if not planned:
            raise ValueError("--layers 不能为空")
        for value, number in planned:
            _check_plies(value, "--layers")
            if number < 0:
                raise ValueError("--layers 的开局数不能为负：%r" % ((value, number),))
        layered = sum(number for _plies_value, number in planned)
        if include_standard is None:
            if count not in (layered, layered + 1):
                raise ValueError("分层开局 %d 个（不含 standard）或 %d 个（含）!= count %d"
                                 % (layered, layered + 1, count))
            include = count == layered + 1
        else:
            include = bool(include_standard)
            if layered + (1 if include else 0) != count:
                raise ValueError("分层开局 %d 个 + standard %d != count %d"
                                 % (layered, 1 if include else 0, count))
        return {"count": count, "include_standard": include,
                "layers": tuple(item for item in planned if item[1])}

    if count != OPENING_COUNT:
        raise ValueError("count %d 不是默认 %d：请用 --plies 或 --layers 指定分层"
                         % (count, OPENING_COUNT))
    if include_standard is False:
        raise ValueError("默认分层 %d 个与 --no-standard 不匹配"
                         % sum(number for _plies_value, number in DEFAULT_LAYERS))
    return {"count": count, "include_standard": True, "layers": tuple(DEFAULT_LAYERS)}


def record_canonical_hash(referee, record):
    """单条记录的 D4 规范哈希（含行动方）；优先用 ``final_board`` 重算。

    重算而不是直接信任 ``d4_canonical_hash`` 字段，是为了让"零重合"校验
    对旧库同样有效：旧库的哈希字段可能来自不同版本的生成器。
    """
    opening = normalized_opening(record)
    rows = record.get("final_board")
    if not rows:
        rows = replay_opening(referee, opening["moves"])[-1]
    return d4_canonical_hash(referee, [str(row) for row in rows],
                             opening["side_to_move"] == "attacker")


def book_hashes(payload, referee=None):
    """``{d4_canonical_hash: opening_id}``：整库按（局面, 行动方）归一后的键。"""
    referee = referee or new_referee()
    hashes = {}
    for record in payload.get("openings") or []:
        if not isinstance(record, dict):
            continue
        try:
            key = record_canonical_hash(referee, record)
        except (ValueError, KeyError, IndexError):
            continue
        hashes.setdefault(key, record.get("opening_id"))
    return hashes


def book_overlaps(payload, other_books):
    """``other_books``: ``[(label, payload), ...]``；返回重合说明（空 = 零重合）。

    口径是"含行动方的 D4 规范哈希"，与 ``--exclude-books`` 的生成期排除一致。
    ``standard`` 是所有库共同的锚点，单独跳过。
    """
    referee = new_referee()
    mine = book_hashes(payload, referee)
    problems = []
    for label, other in other_books or ():
        theirs = book_hashes(other, referee)
        for key, opening_id in mine.items():
            if opening_id == DEFAULT_OPENING_ID:
                continue
            if key in theirs:
                problems.append("%s: 与 %s 的开局 %s 在 D4 下同构（含行动方，%s）"
                                % (opening_id, label, theirs[key], key))
    return problems


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _generator_meta(seed_base, count, layers, styles, include_standard=True,
                    id_prefix=DEFAULT_ID_PREFIX, exclude_meta=None):
    notes = [
        "开局长度为奇数时由守方先续赛，偶数时由攻方先续赛。",
        "standard 另计，不计入 39 个分层开局。",
        "本文件由生成器产出，不手工编辑。",
    ]
    meta = {
        "script": "experiments/openings.py",
        "referee": "required_files/Tablut.py",
        "seed_base": seed_base,
        "count": count,
        "search_depth": SEARCH_DEPTH,
        "candidate_width": CANDIDATE_WIDTH,
        "temperatures": dict(TEMPERATURES),
        "styles": list(styles),
        "layers": [{"plies": plies, "openings": number} for plies, number in layers],
        "filters": {
            "terminal": "referee.check_if_game_over() must be False",
            "immediate_win": "no one-move win for either side",
            "material": {"attackers_min": MIN_ATTACKERS, "defenders_min": MIN_DEFENDERS},
            "positional": {"excluded": False, "abs_max": MAX_POSITIONAL_SCORE,
                           "note": "位置分不含子力，子力单独过滤"},
            "d4": "8 transforms; referee Zobrist of the canonical form, side to move included",
        },
        "notes": notes,
    }
    # 只有非默认选项才写进 meta：默认参数生成的 payload 必须与冻结的
    # experiments/openings.json 逐字节一致（可随时重建并 diff）。
    if not include_standard:
        meta["include_standard"] = False
        notes.append("本库不含 standard 开局：generator.include_standard 为 false。")
    if id_prefix != DEFAULT_ID_PREFIX:
        meta["id_prefix"] = id_prefix
    if exclude_meta:
        meta["exclude_books"] = [dict(entry) for entry in exclude_meta]
        meta["notes"] = notes + [
            "生成时已按 --exclude-books 排除：%s。"
            % "；".join(str(entry.get("path")) for entry in exclude_meta),
        ]
    return meta



def generate_openings(count=OPENING_COUNT, seed_base=SEED_BASE, layers=None, styles=STYLES,
                      max_attempts=MAX_ATTEMPTS_PER_SLOT, exclude_books=None,
                      exclude_meta=None, include_standard=None,
                      id_prefix=DEFAULT_ID_PREFIX):
    """生成完整开局库 payload（纯函数：同参数 -> 同结果）。

    ``exclude_books`` 是若干份已加载的库 payload；它们（以及新库自身）的
    "含行动方的 D4 规范哈希"共同构成去重集合，因此新库与它们的开局零重合。
    ``exclude_meta`` 只用于把排除来源写进 ``generator.exclude_books`` 便于追溯，
    ``id_prefix`` 决定开局 ID 的前缀（默认 ``op``）。
    """
    if layers is None and count == OPENING_COUNT:
        layers = DEFAULT_LAYERS
    plan = layer_plan(count, layers=layers, include_standard=include_standard)
    layers = plan["layers"]
    if not layers:
        raise ValueError("layers must not be empty")
    id_prefix = str(id_prefix or "")
    if not id_prefix or not id_prefix.replace("-", "").isalnum():
        raise ValueError("id_prefix 只能用字母/数字/连字符：%r" % (id_prefix,))

    referee = new_referee()
    openings = [standard_opening(referee)] if plan["include_standard"] else []
    seen = {record["d4_canonical_hash"] for record in openings}
    for book in exclude_books or ():
        seen.update(book_hashes(book, referee))
    attempt = 0

    for plies, number in layers:
        if plies not in SUPPORTED_OPENING_PLIES:
            raise ValueError("plies %r is not in %r" % (plies, SUPPORTED_OPENING_PLIES))
        for slot in range(number):
            style = styles[slot % len(styles)]
            for _try in range(max_attempts):
                attempt += 1
                seed = seed_base + attempt
                sequence = _play_sequence(referee, plies, style, random.Random(seed))
                if sequence is None:
                    continue
                moves, rows = sequence
                if rejection_reasons(referee, rows, plies % 2 == 0):
                    continue
                try:
                    replay_opening(referee, moves)
                except ValueError:
                    continue
                canonical = d4_canonical_hash(referee, rows, plies % 2 == 0)
                if canonical in seen:
                    continue
                seen.add(canonical)
                opening_id = "{}_{:02d}_{}_{:02d}".format(id_prefix, plies, style, slot + 1)
                openings.append(_record(rows, moves, style, plies, canonical,
                                        seed, opening_id))
                break
            else:
                raise RuntimeError(
                    "第 %d 层第 %d 个 %s 开局在 %d 次尝试内没有找到合法且 D4 唯一的位置"
                    % (plies, slot + 1, style, max_attempts))

    plies_count = {}
    style_count = {}
    side_count = {}
    for record in openings:
        plies_count[str(record["plies"])] = plies_count.get(str(record["plies"]), 0) + 1
        style_count[record["style"]] = style_count.get(record["style"], 0) + 1
        side_count[record["side_to_move"]] = side_count.get(record["side_to_move"], 0) + 1

    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "tablut-opening-book",
        "frozen": True,
        "generator": _generator_meta(seed_base, count, layers, styles,
                                     include_standard=plan["include_standard"],
                                     id_prefix=id_prefix,
                                     exclude_meta=exclude_meta),
        "summary": {
            "openings": len(openings),
            "standard": 1 if plan["include_standard"] else 0,
            "plies": plies_count,
            "styles": style_count,
            "side_to_move": side_count,
            "d4_unique": len({record["d4_canonical_hash"] for record in openings}),
            "attempts": attempt,
        },
        "openings": openings,
    }


# ---------------------------------------------------------------
# 读取、校验、写盘
# ---------------------------------------------------------------

def load_openings(path=DEFAULT_OUTPUT):
    """读取开局库；缺失时给出可直接执行的生成命令。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            "%s 不存在。先运行：py -3.12 -B experiments/openings.py generate" % path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("openings"), list):
        raise ValueError("%s 不是开局库（缺 openings 列表）" % path)
    return payload


def openings_by_id(payload):
    return {record["opening_id"]: record for record in payload.get("openings", [])}


def normalized_opening(record):
    """统一成 arena / matches 使用的最小结构；``moves`` 是四元组序列。"""
    record = record or {}
    raw_moves = record.get("moves") or []
    moves = tuple(flat_move(move) for move in raw_moves)
    return {
        "opening_id": str(record.get("opening_id") or DEFAULT_OPENING_ID),
        "plies": len(moves),
        "moves": moves,
        "side_to_move": "attacker" if len(moves) % 2 == 0 else "defender",
        "d4_canonical_hash": record.get("d4_canonical_hash"),
        "style": record.get("style"),
        "opening_seed": record.get("opening_seed"),
        "final_board": list(record.get("final_board") or []),
    }


def opening_problems(record, referee=None, seen=None):
    """单条开局的自检问题列表（空表示通过）。"""
    referee = referee or new_referee()
    problems = []
    opening_id = record.get("opening_id")
    if not isinstance(opening_id, str) or not opening_id:
        return ["opening_id 缺失或不是字符串"]
    try:
        opening = normalized_opening(record)
    except ValueError as error:
        return ["%s: moves 格式错误（%s）" % (opening_id, error)]

    plies = opening["plies"]
    if plies not in (0,) + SUPPORTED_OPENING_PLIES:
        problems.append("%s: plies=%r 不在 0–8" % (opening_id, plies))
    if opening_id != DEFAULT_OPENING_ID and plies == 0:
        problems.append("%s: 非 standard 开局不允许 0 手" % opening_id)
    if opening_id == DEFAULT_OPENING_ID and opening["moves"]:
        problems.append("%s: standard 必须没有 moves" % opening_id)

    try:
        boards = replay_opening(referee, opening["moves"])
    except ValueError as error:
        problems.append("%s: 裁判重放失败（%s）" % (opening_id, error))
        return problems

    final_board = record.get("final_board")
    if final_board and [list(row) for row in final_board] != [list(row) for row in boards[-1]]:
        problems.append("%s: final_board 与裁判重放结果不一致" % opening_id)

    reasons = rejection_reasons(referee, boards[-1], plies % 2 == 0)
    if reasons:
        problems.append("%s: 过滤条件不满足 %s" % (opening_id, ", ".join(reasons)))

    expected = d4_canonical_hash(referee, boards[-1], plies % 2 == 0)
    if record.get("d4_canonical_hash") != expected:
        problems.append("%s: d4_canonical_hash 与重算值不一致" % opening_id)
    if seen is not None:
        if expected in seen:
            problems.append("%s: 与已有开局在 D4 下同构（含行动方）" % opening_id)
        seen.add(expected)
    expected_side = "attacker" if plies % 2 == 0 else "defender"
    if record.get("side_to_move") != expected_side:
        problems.append("%s: side_to_move 应为 %s" % (opening_id, expected_side))
    return problems


def verify_openings(payload, expect_count=None):
    """整库校验，返回问题字符串列表（空表示通过）。

    ``expect_count`` 为 ``None`` 时按库内 ``generator.count`` 核对条数（旧库缺
    该字段才退回 ``OPENING_COUNT``）。这样可以校验不带 ``standard`` 的新库
    （``generator.include_standard`` 为 ``false``），又不会放松对冻结
    ``openings.json`` 的 40 条/1 个 standard 约束：旧库的 ``generator.count``
    就是 40。
    """
    problems = []
    if not isinstance(payload, dict):
        return ["payload 不是对象"]
    if payload.get("schema_version") != SCHEMA_VERSION:
        problems.append("schema_version 不是 %d" % SCHEMA_VERSION)
    records = payload.get("openings")
    if not isinstance(records, list):
        return problems + ["openings 不是列表"]
    meta = payload.get("generator") or {}
    include_standard = bool(meta.get("include_standard", True))
    if expect_count is None:
        declared = meta.get("count")
        expect_count = declared if isinstance(declared, int) else OPENING_COUNT
    if len(records) != expect_count:
        problems.append("开局数量 %d != %d" % (len(records), expect_count))

    ids = [record.get("opening_id") for record in records if isinstance(record, dict)]
    if len(set(ids)) != len(ids):
        problems.append("opening_id 有重复")
    if include_standard:
        if ids.count(DEFAULT_OPENING_ID) != 1:
            problems.append("必须恰好有 1 个 standard 开局")
    elif DEFAULT_OPENING_ID in ids:
        problems.append("generator.include_standard 为 false，却出现了 standard 开局")

    referee = new_referee()
    seen = set()
    for record in records:
        if not isinstance(record, dict):
            problems.append("openings 里有非对象条目")
            continue
        problems.extend(opening_problems(record, referee, seen))

    layered = [record for record in records
               if isinstance(record, dict) and record.get("opening_id") != DEFAULT_OPENING_ID]
    counts = {}
    for record in layered:
        counts[record.get("plies")] = counts.get(record.get("plies"), 0) + 1
    meta_layers = (payload.get("generator") or {}).get("layers") or []
    expected = {entry.get("plies"): entry.get("openings") for entry in meta_layers}
    if expected and counts != expected:
        problems.append("分层数量 %r 与 generator.layers %r 不一致" % (counts, expected))
    summary = payload.get("summary") or {}
    if summary.get("openings") != len(records):
        problems.append("summary.openings 与实际数量不一致")
    if summary.get("d4_unique") != len(records):
        problems.append("summary.d4_unique 与实际数量不一致")
    return problems


def dumps(payload):
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def write_openings(payload, path=DEFAULT_OUTPUT):
    """原子写盘：先写临时文件再替换，避免半个 JSON。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".%s.tmp" % uuid.uuid4().hex)
    try:
        temporary.write_text(dumps(payload), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


# ---------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------

def _summary_text(payload):
    summary = payload.get("summary") or {}
    meta = payload.get("generator") or {}
    records = payload.get("openings") or []
    even = sum(1 for record in records if int(record.get("plies") or 0) % 2 == 0)
    lines = ["开局库：%s 个（standard %s 个）"
             % (summary.get("openings"), summary.get("standard")),
             "分层：%s" % (summary.get("plies") or {}),
             "奇偶：偶 %d（含 standard）/ 奇 %d" % (even, len(records) - even),
             "风格：%s" % (summary.get("styles") or {}),
             "行动方：%s" % (summary.get("side_to_move") or {}),
             "D4 唯一：%s" % summary.get("d4_unique"),
             "生成尝试：%s" % summary.get("attempts")]
    if meta.get("include_standard") is False:
        lines.append("含 standard：否（generator.include_standard = false）")
    if meta.get("id_prefix"):
        lines.append("开局 ID 前缀：%s" % meta.get("id_prefix"))
    if meta.get("exclude_books"):
        lines.append("已排除的开局库：%s"
                     % "；".join(str(entry.get("path")) for entry in meta["exclude_books"]))
    return "\n".join(lines)


def _load_excludes(paths):
    """``--exclude-books`` 的路径 -> ``[(label, payload), ...]``。"""
    books = []
    for path in paths or ():
        books.append((str(path), load_openings(path)))
    return books


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command")
    generate = subparsers.add_parser("generate", help="生成开局库")
    generate.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    generate.add_argument("--count", type=int, default=OPENING_COUNT)
    generate.add_argument("--seed-base", type=int, default=SEED_BASE)
    generate.add_argument("--plies", type=int, nargs="+", metavar="P",
                          help="按这些层生成；--count 个开局在层间均匀分配（默认不含 standard）")
    generate.add_argument("--layers", nargs="+", metavar="P:COUNT",
                          help="显式分层，如 2:15 4:15 3:10")
    generate.add_argument("--exclude-books", type=Path, nargs="+", metavar="PATH",
                          help="已有开局库；新库按含行动方的 D4 规范哈希与它们零重合")
    generate.add_argument("--id-prefix", default=DEFAULT_ID_PREFIX,
                          help="开局 ID 前缀（默认 op，例如 op_04_press_01）")
    generate.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS_PER_SLOT)
    polarity = generate.add_mutually_exclusive_group()
    polarity.add_argument("--standard", dest="include_standard", action="store_true",
                          default=None, help="强制包含 standard 开局")
    polarity.add_argument("--no-standard", dest="include_standard", action="store_false",
                          default=None, help="强制不含 standard 开局")
    verify = subparsers.add_parser("verify", help="用真裁判重放并校验开局库")
    verify.add_argument("path", type=Path, nargs="?", default=DEFAULT_OUTPUT)
    verify.add_argument("--expect", type=int, default=None,
                        help="期望条数（默认取库内 generator.count，旧库退回 40）")
    verify.add_argument("--exclude-books", type=Path, nargs="+", metavar="PATH",
                        help="额外核对与这些库零重合")
    summary = subparsers.add_parser("summary", help="打印开局库摘要")
    summary.add_argument("path", type=Path, nargs="?", default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    command = args.command or "summary"

    if command == "generate":
        try:
            specs = parse_layer_specs(args.layers) if args.layers else None
            plan = layer_plan(args.count, plies=args.plies, layers=specs,
                              include_standard=args.include_standard)
        except ValueError as error:
            print("参数错误：" + str(error), file=sys.stderr)
            return 2
        try:
            books = _load_excludes(args.exclude_books)
        except (OSError, ValueError) as error:
            print(error, file=sys.stderr)
            return 1
        try:
            payload = generate_openings(
                count=args.count, seed_base=args.seed_base, layers=plan["layers"],
                max_attempts=args.max_attempts,
                exclude_books=[book for _label, book in books],
                exclude_meta=[{"path": label, "sha256": sha256_file(label),
                               "openings": len(book.get("openings") or [])}
                              for label, book in books],
                include_standard=plan["include_standard"],
                id_prefix=args.id_prefix)
        except (ValueError, RuntimeError) as error:
            print("生成失败：" + str(error), file=sys.stderr)
            return 1
        problems = verify_openings(payload, expect_count=args.count)
        problems += book_overlaps(payload, books)
        if problems:
            for problem in problems:
                print("自检失败：" + problem, file=sys.stderr)
            return 1
        path = write_openings(payload, args.output)
        print(_summary_text(payload))
        print("已写入 %s" % path)
        return 0

    path = getattr(args, "path", DEFAULT_OUTPUT)
    try:
        payload = load_openings(path)
        books = _load_excludes(getattr(args, "exclude_books", None))
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    problems = verify_openings(payload, expect_count=getattr(args, "expect", None))
    problems += book_overlaps(payload, books)
    print(_summary_text(payload))
    print("路径：%s" % path)
    if problems:
        for problem in problems:
            print("校验失败：" + problem, file=sys.stderr)
        return 1
    print("校验通过：%d 个开局全部经真裁判重放、过滤、D4 去重。" % len(payload["openings"]))
    if books:
        print("零重合：与 %d 份排除库（含行动方的 D4 规范哈希）无重合。" % len(books))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
