"""Stage 2 固定深度对照：Stage 1 / 正确键 / 排序 / PVS / 无 TT oracle。

只做**固定深度**比较（不碰墙钟与软停时），因此根分数必须逐位相同——这就是
"排序/PVS/TT 只改变效率、不改变搜索结果"的回归判据。

关键背景（本阶段返工的直接原因）：旧实现把 ``key ^ context`` 当作唯一键存表，
这个混合值**不是单射**。context 本身是访问过局面的键的 XOR，所以"访问过同一
集合、但当前停在不同成员上"的两个节点（例如同一对走法的两种先后）会得到完全
相同的混合键，表里存的分数与着法就被跨 position/context 复用了，实测表现为
一个非法 TT 着法被直接 ``make``。Stage 2 现在把 (position key, context digest)
两个完整整数一起存、一起校验，混合低位只当槽位索引。

用法::

    py -3.12 -B experiments/profile_v4.py --depth 3 --format table   # 调试
    py -3.12 -B experiments/profile_v4.py --depth 5 --format table   # 验收
    py -3.12 -B experiments/profile_v4.py --format table --profile midgame

变体（全部固定同深度、同一套修正键策略，除 stage1 是历史参照）：

* ``stage1``          —— ``zdh-v4-search`` 原样（旧混合键，参照线，可能偏离 oracle）
* ``stage2_tt_off``   —— 新版本、关 TT、关排序：**oracle**，无表复用的纯 alpha-beta
* ``stage2_baseline`` —— 新版本、旧 ``order_moves``、TT 开：验证"修正键不改变分数"
* ``order``           —— 新版本、MovePicker、TT 开
* ``order_pvs``       —— 新版本、MovePicker + PVS、TT 开

fullorder 的归因（docs/zdh-v4-round2-plan.txt §3 T1/T3）
--------------------------------------------------------
候选 ``zdh-v4-opt-fullorder`` 的玩家级开关是 ``USE_MOVE_PICKER = False``，它落到
内核上就是"``use_picker=False`` / ``use_pvs=False`` / ``use_tt=True``"。这正是
``stage2_baseline`` 的配置，所以**不新增第二份一模一样的运行**：``fullorder`` 直接
投影到 ``stage2_baseline``（见 ``FULLORDER`` / ``FULLORDER_PROJECTION``）。相对
oracle 它只多一个 TT，因此根分数必须逐位一致；相对 ``order`` 它只差 MovePicker。
若要对**生成出来的候选源码**做同样的固定深度剖视，用
``--extra-variant bots/versions/zdh-v4-opt-fullorder/TeamXX.py``；它按 fullorder
配置跑，变体名形如 ``fullorder@zdh-v4-opt-fullorder``，并与 oracle 比对分数。

每个固定深度记录同时给出：``nodes``、``cutoffs``、``tt``（``probes`` / ``hits`` /
``stores`` / ``hit_rate``）、``ordering``（``order_moves`` 计时 + MovePicker 静着排序
计时，两段互不重叠）与 ``ordering_share``；原有的 ``picker`` / ``sort_share`` /
``depth_stats`` 一律保留，命令与 JSON 结构向后兼容。

判据（退出码非 0 即失败）：

1. 三个 Stage 2 变体（含 oracle 自身）的根分数必须等于 oracle；
2. 每个 Stage 2 变体的最佳着与全部根候选都要经**真裁判**逐个校验合法；
3. 根候选 bound 标注必须合法（最优着 EXACT，同分的后续候选 UPPER）。

``stage1`` 是历史参照：它与 oracle 的分数差异、以及它返回的非法走法，都是旧
``key ^ context`` 键缺陷的证据，单独记录在 ``stage1_vs_oracle`` 里，不隐藏，
也不当成 Stage 2 的失败。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import contextlib
import cProfile
from importlib import util as importlib_util
import inspect
import io
import json
import pstats
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _entry in (str(ROOT / "required_files"), str(ROOT / "experiments")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import openings  # noqa: E402  (只用于重放合法局面 / 读取冻结开局库)

STAGE1_PATH = ROOT / "bots" / "versions" / "zdh-v4-stage1" / "TeamXX.py"
STAGE2_PATH = ROOT / "bots" / "versions" / "zdh-v4-order-time" / "TeamXX.py"
OPENINGS_PATH = ROOT / "experiments" / "openings.json"

# 固定深度模式：把时间限制推到够不着的地方，让搜索完整跑到 --depth。
RUN_AWAY_SECONDS = 3600.0
BOARD_SIZE = 9

# name, module path, use_picker, use_pvs, use_tt      (None = 该模块没有这个开关)
VARIANTS = (
    ("stage1", STAGE1_PATH, None, None, None),
    ("stage2_tt_off", STAGE2_PATH, False, False, False),
    ("stage2_baseline", STAGE2_PATH, False, False, True),
    ("order", STAGE2_PATH, True, False, True),
    ("order_pvs", STAGE2_PATH, True, True, True),
)
ORACLE = "stage2_tt_off"
STAGE2_CONSISTENT = ("stage2_baseline", "order", "order_pvs")
ORDERING_VARIANTS = ("stage2_baseline", "order")

# fullorder 候选在**搜索内核**上的等价配置：关 MovePicker、关 PVS、开 TT。
# ``stage2_baseline`` 跑的就是这套，所以归因直接投影过去，不再重复跑一遍。
FULLORDER = "stage2_baseline"
FULLORDER_PROJECTION = {
    "fullorder": FULLORDER,
    "candidate": "zdh-v4-opt-fullorder / zdh-v4-opt-fullorder-plyfix（玩家级 USE_MOVE_PICKER=False）",
    "kernel_config": {"use_picker": False, "use_pvs": False, "use_tt": True},
    "vs_oracle": {"differs_by": ["transposition table"],
                  "must_match": "root score at the same fixed depth"},
    "vs_picker": {"variant": "order", "differs_by": ["MovePicker (lazy staged ordering)"]},
}


def variant_configs(extra_paths=()):
    """``VARIANTS`` + 额外的 fullorder 配置候选源码（``--extra-variant``）。

    额外变体固定按 fullorder 配置跑（picker off / PVS off / TT on），这样它既能
    和 oracle 比"根分数是否一致"，也能和 ``stage2_baseline`` 比"换不换源码是否
    影响效率"。
    """
    configs = list(VARIANTS)
    known = {name for name, _path, _picker, _pvs, _tt in VARIANTS}
    for path in extra_paths or ():
        path = Path(path)
        name = "fullorder@" + (path.parent.name or path.stem)
        if name in known:
            name = name + "#" + str(len(configs))
        known.add(name)
        configs.append((name, path, False, False, True))
    return tuple(configs)


# ---------------------------------------------------------------------------
# 载入与局面构造
# ---------------------------------------------------------------------------

def load_module(path: Path, name: str):
    spec = importlib_util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load %s" % path)
    module = importlib_util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def display_path(path):
    """仓库内的路径写成相对路径，仓库外的原样返回（--extra-variant 可能在外面）。"""
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def rows_from(pieces):
    grid = [["."] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    for row, column, char in pieces:
        grid[row][column] = char
    return ["".join(line) for line in grid]


def scripted_boards(plies):
    """按裁判规则走一条确定性合法序列（不是棋谱库，只是构造测试局面）。"""
    referee = openings.new_referee()
    referee.board = [list(row) for row in openings.START_ROWS]
    referee.rounds_played = 0
    referee.winner = None
    referee.past_positions = []
    boards = [["".join(row) for row in referee.board]]
    for index in range(plies):
        side = index % 2 == 0
        legal = openings.legal_moves(boards[-1], side)
        if not legal:
            break
        move = legal[0] if side else legal[-1]
        if not referee.make_move(side, [[move[0], move[1]], [move[2], move[3]]]):
            break
        with contextlib.redirect_stdout(io.StringIO()):
            over = referee.check_if_game_over(not side)
        if over:
            break
        boards.append(["".join(row) for row in referee.board])
    return boards


def book_boards(plies=6):
    """冻结开局库里第一条该长度的开局（缺失时返回 None）。"""
    if not OPENINGS_PATH.is_file():
        return None
    payload = openings.load_openings(OPENINGS_PATH)
    for record in payload["openings"]:
        if record.get("plies") == plies:
            moves = [openings.flat_move(move) for move in record["moves"]]
            return openings.replay_opening(openings.new_referee(), moves)
    return None


def prefix_of(boards):
    """棋盘序列 -> ``[(rows, attacker_to_move), ...]``，供各模块自己算哈希键。"""
    return [(boards[index], index % 2 == 0) for index in range(len(boards))]


def positions():
    """五个代表局面：开局、中盘、王外围、少子、重复历史。"""
    midgame_boards = book_boards(6) or scripted_boards(6)
    long_boards = scripted_boards(16)
    if len(long_boards) < 3:
        long_boards = midgame_boards

    king_periphery = rows_from([
        (1, 4, "K"),
        (0, 4, "A"), (1, 3, "A"), (1, 5, "A"),
        (2, 4, "D"), (2, 3, "D"), (5, 4, "D"),
        (3, 4, "A"), (0, 2, "A"), (6, 6, "A"),
    ])
    few_pieces = rows_from([
        (4, 4, "K"),
        (4, 2, "A"), (2, 4, "A"), (4, 6, "A"), (6, 4, "A"),
        (3, 4, "D"), (5, 4, "D"),
    ])
    return [
        {"name": "opening", "rows": list(openings.START_ROWS), "side": True,
         "history": []},
        {"name": "midgame", "rows": midgame_boards[-1],
         "side": (len(midgame_boards) - 1) % 2 == 0,
         "history": prefix_of(midgame_boards)},
        {"name": "king_periphery", "rows": king_periphery, "side": True,
         "history": []},
        {"name": "few_pieces", "rows": few_pieces, "side": False,
         "history": []},
        {"name": "repetition", "rows": long_boards[-1],
         "side": (len(long_boards) - 1) % 2 == 0,
         "history": prefix_of(long_boards)},
    ]


def history_keys(module, prefix):
    return {module.position_key(module.decode_board(rows), attacker_to_move)
            for rows, attacker_to_move in prefix}


# ---------------------------------------------------------------------------
# 单次固定深度搜索
# ---------------------------------------------------------------------------

def new_search(module, engine, deadline, use_picker, use_pvs, use_tt):
    parameters = inspect.signature(module.AlphaBetaSearch.__init__).parameters
    kwargs = {}
    for name, value in (("use_picker", use_picker), ("use_pvs", use_pvs),
                        ("use_tt", use_tt)):
        if name in parameters and value is not None:
            kwargs[name] = value
    return module.AlphaBetaSearch(engine, deadline, **kwargs)


def flat_move(square_move):
    start, target = square_move
    return [start // BOARD_SIZE, start % BOARD_SIZE,
            target // BOARD_SIZE, target % BOARD_SIZE]


class MoveChecker:
    """用真裁判校验一个**完整**走法（起点、终点、路径、执棋方）。"""

    def __init__(self):
        self.referee = openings.new_referee()

    def accepts(self, rows, side, move):
        self.referee.board = [list(row) for row in rows]
        self.referee.rounds_played = 0
        self.referee.winner = None
        self.referee.past_positions = []
        return self.referee.make_move(
            side, [[move[0], move[1]], [move[2], move[3]]])


def bound_report(scored):
    """根候选的 bound 自检：最优着必须 EXACT，同分的后续候选必须 UPPER。"""
    if not scored:
        return {"best_bound": None, "bounds_ok": True, "exact": 0, "upper": 0,
                "lower": 0, "best_score": None}
    best = max(item[0] for item in scored)
    counts = {"EXACT": 0, "UPPER": 0, "LOWER": 0}
    ok = True
    for index, item in enumerate(scored):
        label = item[2]
        if label in counts:
            counts[label] += 1
        else:
            ok = False
        if index == 0 and label != "EXACT":
            ok = False
        if index and item[0] == best and label != "UPPER":
            ok = False            # 剪枝得到的同分不能标成 EXACT
    return {
        "best_bound": scored[0][2],
        "bounds_ok": ok,
        "exact": counts["EXACT"],
        "upper": counts["UPPER"],
        "lower": counts["LOWER"],
        "best_score": scored[0][0],
    }


def timed_order_moves(module):
    """把 ``module.order_moves`` 换成计时包装，返回 ``(stats, restore)``。

    MovePicker 的静着排序走它自己的 ``_timed_sort``（记进 ``picker_stats``），
    与这个包装**互不重叠**：``order_moves`` 只在"全量排序"路径和两种路径共用的
    根节点排序里被调用。包装额外开销只有一次 ``perf_counter`` 调用，量级远小于
    一次排序本身。
    """
    original = module.order_moves
    stats = {"calls": 0, "seconds": 0.0}

    def wrapper(*args, **kwargs):
        started = module.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            stats["calls"] += 1
            stats["seconds"] += module.perf_counter() - started

    module.order_moves = wrapper

    def restore():
        module.order_moves = original

    return stats, restore


def tt_report(search):
    """TT 计数：``probes`` / ``hits`` / ``stores`` 都来自表自己的计数器。

    ``hit_rate`` 的分母是**本次固定深度搜索的全部探测**（含迭代加深各层的重复
    探测），不是节点数；``use_tt=False`` 时表不会收到探测，三个计数都是 0。
    """
    table = getattr(search, "tt", None) or getattr(search, "_tt", None)
    if table is None:
        return {"enabled": bool(getattr(search, "use_tt", False)), "size": 0,
                "probes": 0, "hits": 0, "stores": 0, "hit_rate": None}
    probes = int(getattr(table, "probes", 0) or 0)
    hits = int(getattr(table, "hits", 0) or 0)
    return {
        "enabled": bool(getattr(search, "use_tt", False)),
        "size": int(getattr(table, "size", 0) or 0),
        "probes": probes,
        "hits": hits,
        "stores": int(getattr(table, "stores", 0) or 0),
        "hit_rate": (hits / probes) if probes else None,
    }


def run_variant(module, position, depth, use_picker, use_pvs, use_tt):
    engine = module.Engine(module.decode_board(position["rows"]))
    deadline = module.perf_counter() + RUN_AWAY_SECONDS
    search = new_search(module, engine, deadline, use_picker, use_pvs, use_tt)
    keys = history_keys(module, position["history"])
    order_stats, restore = timed_order_moves(module)
    started = module.perf_counter()
    try:
        best, score, depth_reached, scored = search.run(position["side"], keys, depth)
    finally:
        seconds = module.perf_counter() - started
        restore()
    picker = getattr(search, "picker_stats", None) or {}
    depth_stats = [dict(entry) for entry in getattr(search, "depth_stats", [])]

    # 排序成本：全量排序（包装计时）+ MovePicker 自己的静着排序（它自己计时）。
    order_seconds = float(order_stats["seconds"])
    picker_seconds = float(picker.get("sort_seconds", 0.0) or 0.0)
    ordering_seconds = order_seconds + picker_seconds
    ordering = {
        "order_moves_calls": int(order_stats["calls"]),
        "order_moves_seconds": round(order_seconds, 6),
        "picker_sort_seconds": round(picker_seconds, 6),
        "total_seconds": round(ordering_seconds, 6),
        "share_of_wall": round(ordering_seconds / seconds, 5) if seconds else None,
    }
    tt = tt_report(search)
    nodes = int(search.nodes)
    cutoffs = int(getattr(search, "cutoffs", 0) or 0)

    checker = MoveChecker()
    illegal = []
    if best is None:
        illegal.append("搜索没有返回最佳着")
    else:
        chosen = flat_move(best)
        if not checker.accepts(position["rows"], position["side"], chosen):
            illegal.append("最佳着 %r 在根局面不合法" % (chosen,))
    for item in scored:
        candidate = flat_move(item[1])
        if not checker.accepts(position["rows"], position["side"], candidate):
            illegal.append("根候选 %r 在根局面不合法" % (candidate,))

    return {
        "position": position["name"],
        "variant": None,
        "side": "attacker" if position["side"] else "defender",
        "depth": depth,
        "depth_reached": depth_reached,
        "score": None if score is None else int(score),
        "best_move": None if best is None else flat_move(best),
        "nodes": nodes,
        "seconds": round(seconds, 4),
        "nodes_per_second": round(nodes / seconds) if seconds else None,
        "stop_reason": getattr(search, "stop_reason", None),
        "depth_stats": depth_stats,
        "picker": dict(picker) if picker else None,
        # 向后兼容：sort_share 仍然只是 MovePicker 的静着排序占比。
        "sort_share": (round(picker_seconds / seconds, 4)
                       if picker and seconds else None),
        "cutoffs": cutoffs,
        "cutoffs_per_node": round(cutoffs / nodes, 6) if nodes else None,
        "tt": tt,
        "tt_hits": tt["hits"],
        "tt_hit_rate": tt["hit_rate"],
        "ordering": ordering,
        "ordering_share": ordering["share_of_wall"],
        "bounds": bound_report(scored),
        "legal": not illegal,
        "illegal": illegal,
    }


# ---------------------------------------------------------------------------
# 排序全成本（cProfile，cumulative）
# ---------------------------------------------------------------------------

def profile_ordering(module, position, depth, use_picker, use_pvs, use_tt, top):
    """cProfile 下的排序成本：旧 ``order_moves`` 对新 ``MovePicker._generate``。

    两条路径都**不把生成着法算进排序开销**：旧路径的 ``gen_moves`` 在
    ``_negamax`` 里独立调用，新路径的 ``gen_moves`` 在 picker 内部调用，因此
    排序开销 = ``order_moves`` cumulative（旧）或 ``_generate`` cumulative 减去
    它内部的 ``gen_moves`` cumulative（新）。
    """
    engine = module.Engine(module.decode_board(position["rows"]))
    search = new_search(module, engine, module.perf_counter() + RUN_AWAY_SECONDS,
                        use_picker, use_pvs, use_tt)
    keys = history_keys(module, position["history"])
    profiler = cProfile.Profile()
    started = module.perf_counter()
    profiler.enable()
    search.run(position["side"], keys, depth)
    profiler.disable()
    wall = module.perf_counter() - started
    stats = pstats.Stats(profiler)

    def totals(name):
        calls = own = cumulative = 0
        for (_filename, _line, function), data in stats.stats.items():
            if function != name:
                continue
            calls += data[0]
            own += data[2]
            cumulative += data[3]
        return {"calls": calls, "tottime": round(own, 4),
                "cumtime": round(cumulative, 4)}

    order_moves = totals("order_moves")
    generate = totals("_generate")
    gen_moves = totals("gen_moves")
    if use_picker:
        inside_picker = sum(
            times[3]
            for (_file, _line, name), data in stats.stats.items() if name == "gen_moves"
            for (_caller_file, _caller_line, caller), times in data[4].items()
            if caller == "_prepare"
        )
        ordering = order_moves["cumtime"] + generate["cumtime"] - inside_picker
    else:
        ordering = order_moves["cumtime"]
    total = round(stats.total_tt, 4)
    functions = sorted(stats.stats.items(), key=lambda item: -item[1][2])[:top]
    return {
        "position": position["name"],
        "variant": None,
        "depth": depth,
        "nodes": search.nodes,
        "wall_seconds": round(wall, 4),
        "profile_total_tt": total,
        "order_moves": order_moves,
        "move_picker_generate": generate,
        "gen_moves": gen_moves,
        "ordering_seconds": round(ordering, 4),
        "ordering_share": round(ordering / total, 5) if total else None,
        "top": [
            {"function": "%s:%d(%s)" % (function[0].rsplit("/", 1)[-1], function[1],
                                       function[2]),
             "tottime": round(data[2], 4), "cumtime": round(data[3], 4),
             "calls": data[0]}
            for function, data in functions
        ],
    }


# ---------------------------------------------------------------------------
# 判据与报告
# ---------------------------------------------------------------------------

def checks(records, extra=()):
    by_position = defaultdict(dict)
    for record in records:
        by_position[record["position"]][record["variant"]] = record

    failures = []
    warnings = []
    stage1_notes = []
    consistent = STAGE2_CONSISTENT + tuple(extra)
    stage2_variants = (ORACLE,) + consistent
    for name in sorted(by_position):
        variants = by_position[name]
        oracle = variants[ORACLE]
        for variant in consistent:
            row = variants[variant]
            if row["score"] != oracle["score"]:
                failures.append(
                    "%s/%s: 根分数 %r != oracle(TT off) 的 %r"
                    % (name, variant, row["score"], oracle["score"]))
        for variant in stage2_variants:
            row = variants[variant]
            if not row["legal"]:
                failures.append("%s/%s: 走法校验失败：%s"
                                % (name, variant, "；".join(row["illegal"])))
            if not row["bounds"]["bounds_ok"]:
                failures.append("%s/%s: 根候选 bound 标注不合法" % (name, variant))
        # stage1 是历史参照：它的差异与非法着法都是旧键缺陷的证据，单独记录。
        stage1 = variants["stage1"]
        if stage1["score"] != oracle["score"]:
            stage1_notes.append(
                "%s: stage1 %r != oracle %r（旧 key^context 混合键跨 position/context 复用）"
                % (name, stage1["score"], oracle["score"]))
        if not stage1["legal"]:
            stage1_notes.append("%s: stage1 返回非法走法（%s）"
                                % (name, "；".join(stage1["illegal"])))
        if not stage1["bounds"]["bounds_ok"]:
            stage1_notes.append("%s: stage1 的根候选 bound 标注不合法" % name)
        baseline_nodes = variants["stage2_baseline"]["nodes"]
        for variant in consistent:
            if variant == "stage2_baseline":
                continue
            row = variants[variant]
            if row["nodes"] > baseline_nodes:
                warnings.append("%s/%s: 节点数 %d 多于旧排序的 %d"
                                % (name, variant, row["nodes"], baseline_nodes))
    return {
        "ok": not failures,
        "failures": failures,
        "warnings": warnings,
        "stage1_vs_oracle": {"match": not stage1_notes,
                             "differences": stage1_notes},
    }


def fullorder_report(records, extra=()):
    """把 fullorder 投影与（可选的）候选源码变体逐局面摆出来。"""
    by_position = defaultdict(dict)
    for record in records:
        by_position[record["position"]][record["variant"]] = record
    rows = []
    for name in sorted(by_position):
        variants = by_position[name]
        oracle = variants[ORACLE]
        baseline = variants[FULLORDER]
        rows.append({
            "position": name,
            "oracle_score": oracle["score"],
            "fullorder_variant": FULLORDER,
            "fullorder_score": baseline["score"],
            "score_equal_to_oracle": baseline["score"] == oracle["score"],
            "nodes": baseline["nodes"],
            "nodes_vs_oracle": baseline["nodes"] - oracle["nodes"],
            "ordering_share": baseline.get("ordering_share"),
            "cutoffs": baseline.get("cutoffs"),
            "tt_hits": baseline.get("tt_hits"),
            "extra_variants": [
                {"variant": variant,
                 "score": variants[variant]["score"],
                 "score_equal_to_oracle": variants[variant]["score"] == oracle["score"],
                 "nodes": variants[variant]["nodes"]}
                for variant in extra if variant in variants
            ],
        })
    return {"projection": dict(FULLORDER_PROJECTION), "positions": rows}


def fixed_depth_table(report):
    header = ("position", "variant", "score", "depth", "nodes", "seconds",
              "nps", "sort_s", "sort_share", "order_s", "order_share",
              "cutoffs", "tt_hits", "legal", "stop")
    widths = (15, 16, 9, 6, 9, 9, 10, 9, 10, 9, 12, 8, 8, 6, 13)
    lines = ["".join(label.ljust(width) for label, width in zip(header, widths)),
             "-" * sum(widths)]
    for position in report["positions"]:
        for variant, row in position["variants"].items():
            picker = row.get("picker") or {}
            ordering = row.get("ordering") or {}
            tt = row.get("tt") or {}
            cells = (
                position["name"], variant,
                "-" if row["score"] is None else str(row["score"]),
                str(row["depth_reached"]),
                str(row["nodes"]),
                "%.3f" % row["seconds"],
                str(row["nodes_per_second"]),
                "%.4f" % picker.get("sort_seconds", 0.0),
                "-" if row["sort_share"] is None else "%.1f%%" % (100 * row["sort_share"]),
                "%.4f" % ordering.get("total_seconds", 0.0),
                "-" if row.get("ordering_share") is None
                else "%.1f%%" % (100 * row["ordering_share"]),
                str(row.get("cutoffs")),
                str(tt.get("hits")),
                "yes" if row["legal"] else "NO",
                str(row["stop_reason"]),
            )
            lines.append("".join(str(cell).ljust(width) for cell, width in zip(cells, widths)))
    return "\n".join(lines)


def ordering_table(report):
    cost = report["ordering_cost"]
    header = ("position", "variant", "nodes", "order_moves_s", "gen_moves_s",
              "ordering_s", "ordering_share", "picker_generate_s")
    widths = (15, 16, 9, 14, 12, 12, 15, 18)
    lines = ["排序全成本（cProfile，depth %d；ordering_s 已排除着法生成）" % cost["depth"],
             "".join(label.ljust(width) for label, width in zip(header, widths)),
             "-" * sum(widths)]
    for row in cost["positions"]:
        cells = (
            row["position"], row["variant"], str(row["nodes"]),
            "%.4f" % row["order_moves"]["cumtime"],
            "%.4f" % row["gen_moves"]["cumtime"],
            "%.4f" % row["ordering_seconds"],
            "-" if row["ordering_share"] is None else "%.1f%%" % (100 * row["ordering_share"]),
            "%.4f" % row["move_picker_generate"]["cumtime"],
        )
        lines.append("".join(str(cell).ljust(width) for cell, width in zip(cells, widths)))
    return "\n".join(lines)


def summary_table(report):
    lines = [fixed_depth_table(report), "", ordering_table(report), ""]
    block = report["checks"]
    lines.append("Stage 2 内部一致（对比无 TT oracle）：%s" % ("通过" if block["ok"] else "失败"))
    for failure in block["failures"]:
        lines.append("  失败：" + failure)
    for warning in block["warnings"]:
        lines.append("  提醒：" + warning)
    stage1 = block["stage1_vs_oracle"]
    lines.append("stage1 对比 oracle：%s" % ("一致" if stage1["match"] else "存在差异（已记录）"))
    for note in stage1["differences"]:
        lines.append("  差异：" + note)
    fullorder = report.get("fullorder") or {}
    if fullorder:
        lines.append("fullorder 投影：%s（相对 oracle 只多 TT；不重复跑同一配置）"
                     % fullorder.get("projection", {}).get("fullorder"))
        for row in fullorder.get("positions", []):
            lines.append("  %s: score %s / oracle %s（一致：%s），nodes %s"
                         % (row["position"], row["fullorder_score"], row["oracle_score"],
                            "yes" if row["score_equal_to_oracle"] else "NO", row["nodes"]))
            for extra in row.get("extra_variants") or ():
                lines.append("    %s: score %s（一致：%s），nodes %s"
                             % (extra["variant"], extra["score"],
                                "yes" if extra["score_equal_to_oracle"] else "NO",
                                extra["nodes"]))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--depth", type=int, default=5,
                        help="固定搜索深度（调试可用 3）")
    parser.add_argument("--ordering-depth", type=int, default=3,
                        help="cProfile 排序成本对照的深度（默认 3，成本比例与 5 相近）")
    parser.add_argument("--format", choices=("json", "table"), default="json")
    parser.add_argument("--profile", metavar="POSITION", default=None,
                        help="在表格模式额外打印该局面的 cProfile 前 N 函数")
    parser.add_argument("--top", type=int, default=8, help="每个 cProfile 记录的函数数")
    parser.add_argument("--extra-variant", type=Path, action="append", default=None,
                        metavar="PATH",
                        help="额外的 fullorder 配置候选源码（可多次），"
                             "按 picker off / pvs off / tt on 跑并与 oracle 比根分数")
    args = parser.parse_args(argv)
    if args.depth < 1 or args.ordering_depth < 1:
        parser.error("depths must be positive")
    extra_paths = list(args.extra_variant or ())
    for extra in extra_paths:
        if not Path(extra).is_file():
            parser.error("找不到 --extra-variant 源码：%s" % extra)

    configs = variant_configs(extra_paths)
    extra_names = [name for name, _path, _picker, _pvs, _tt in configs
                   if name not in {entry[0] for entry in VARIANTS}]
    modules = {}
    for _name, path, _picker, _pvs, _tt in configs:
        if path not in modules:
            modules[path] = load_module(path, "profile_bot_%d" % len(modules))

    table = positions()
    records = []
    for position in table:
        for name, path, use_picker, use_pvs, use_tt in configs:
            record = run_variant(modules[path], position, args.depth,
                                 use_picker, use_pvs, use_tt)
            record["variant"] = name
            records.append(record)

    costing = []
    for position in table:
        for name in ORDERING_VARIANTS:
            entry = next(item for item in VARIANTS if item[0] == name)
            record = profile_ordering(modules[entry[1]], position,
                                      args.ordering_depth, entry[2], entry[3],
                                      entry[4], args.top)
            record["variant"] = name
            costing.append(record)

    grouped = defaultdict(dict)
    for record in records:
        grouped[record["position"]][record["variant"]] = record
    report = {
        "depth": args.depth,
        "positions": [
            {"name": name, "side": next(iter(grouped[name].values()))["side"],
             "variants": grouped[name]}
            for name in sorted(grouped)
        ],
        "ordering_cost": {"depth": args.ordering_depth, "positions": costing},
        "checks": checks(records, extra_names),
        "fullorder": fullorder_report(records, extra_names),
        "variants": {
            name: {"module": display_path(path),
                   "move_picker": picker, "pvs": pvs, "tt": tt,
                   "answers_for": "fullorder" if name == FULLORDER else None}
            for name, path, picker, pvs, tt in configs
        },
        "metrics": {
            "cutoffs": "beta 截断次数，只统计 _negamax（根层不计）",
            "cutoffs_per_node": "cutoffs / nodes；nodes 含根层节点，所以该比例略偏低",
            "tt_hits": "TT 命中次数；tt.hit_rate 的分母是 tt.probes（含迭代加深各层）",
            "ordering_seconds": "order_moves 包装计时 + MovePicker 静着排序计时，两段不重叠",
            "ordering_share": "ordering_seconds / 本次固定深度搜索的墙钟",
            "sort_share": "仅 MovePicker 的静着排序占比（向后兼容字段）",
        },
        "notes": [
            "固定深度比较：Stage 2 三个变体的根分数必须等于无 TT oracle。",
            "oracle 关掉 TT 与 MovePicker，是纯 alpha-beta + 旧全量排序；排序不影响值。",
            "ordering_s 已排除 gen_moves：旧路径取 order_moves cumulative，"
            "新路径取 _generate cumulative 减去其内部 gen_moves cumulative。",
            "stage1 的差异是旧 key^context 混合键跨 position/context 复用的证据，单独列出。",
            "fullorder 投影到 stage2_baseline（picker off / PVS off / TT on），"
            "相对 oracle 只多 TT；不再重复跑同一配置。",
            "cutoffs 只来自 _negamax；tt.hit_rate = hits / probes；"
            "ordering 的两段时间互不重叠，share_of_wall 的分母是整次搜索墙钟。",
        ],
    }

    if args.format == "table":
        print(summary_table(report))
        if args.profile:
            for row in costing:
                if row["position"] != args.profile:
                    continue
                print()
                print("cProfile %s / %s（depth %d, tottime）"
                      % (row["position"], row["variant"], row["depth"]))
                for item in row["top"]:
                    print("  %-52s tottime=%.4f cumtime=%.4f calls=%d"
                          % (item["function"], item["tottime"], item["cumtime"],
                             item["calls"]))
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["checks"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
