"""Stage 1 回归测试：开局库、裁判重放、种子/历史注入、根节点 bound 口径。

运行::

    py -3.12 -B -m unittest discover -s tests -p "test_v4_openings.py" -v

不跑真实的 60 秒对局：对局级测试用"固定走法 + 记录型钩子"的假机器人，
``openings.json`` 只做真裁判重放与校验，生成器测试只生成极少量候选，
因此整套测试应在十几秒内完成。
"""

from __future__ import annotations

import argparse
import contextlib
from functools import lru_cache
import hashlib
import importlib.util
import io
import json
import random
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _entry in (str(ROOT), str(ROOT / "required_files"),
               str(ROOT / "experiments"), str(ROOT / "tools" / "observer")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import Tablut as referee_module  # noqa: E402  (required_files/Tablut.py)
import arena  # noqa: E402
import matches  # noqa: E402
import openings  # noqa: E402
import records  # noqa: E402

OPENINGS_FILE = ROOT / "experiments" / "openings.json"
V4_PATH = ROOT / "bots" / "versions" / "zdh-v4-search" / "TeamXX.py"
STAGE1_PATH = ROOT / "bots" / "versions" / "zdh-v4-stage1" / "TeamXX.py"
V3_PATH = ROOT / "bots" / "versions" / "zdh-v3-context-search" / "TeamXX.py"

DIRECTIONS = ((-1, 0), (0, -1), (1, 0), (0, 1))


# ---------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------

def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V4 = load_module(V4_PATH, "test_zdh_v4_search")
V3 = load_module(V3_PATH, "test_zdh_v3_context_search")


def first_move(rows, attacker: bool):
    """裁判扫描顺序下的第一手合法走法，格式 ``[[r, c], [r, c]]``。"""
    wanted = ("A",) if attacker else ("D", "K")
    for row in range(9):
        for column in range(9):
            if rows[row][column] not in wanted:
                continue
            for dr, dc in DIRECTIONS:
                r, c = row + dr, column + dc
                while 0 <= r < 9 and 0 <= c < 9:
                    cell = rows[r][c]
                    if cell == ".":
                        return [[row, column], [r, c]]
                    if cell != "X":
                        break
                    r += dr
                    c += dc
    return [[0, 3], [1, 3]]


class ScriptedPlayer:
    """确定性假机器人：永远走第一条合法走法。"""

    def play_attacker(self, board):
        return first_move(board, True)

    def play_defender(self, board):
        return first_move(board, False)


def board_from(pieces):
    """``[(row, col, char), ...]`` -> 9 个 9 字符串的棋盘。"""
    grid = [["."] * 9 for _ in range(9)]
    for row, column, char in pieces:
        grid[row][column] = char
    return ["".join(line) for line in grid]


@lru_cache(maxsize=1)
def generated_opening():
    """一条真实的 2 半回合开局（由生成器产出，不手写棋谱）。"""
    payload = openings.generate_openings(count=3, seed_base=32000, layers=((2, 2),))
    record = payload["openings"][1]
    return {"opening_id": record["opening_id"],
            "moves": record["moves"],
            "plies": record["plies"],
            "d4_canonical_hash": record["d4_canonical_hash"]}


def opening_flat(opening):
    return [openings.flat_move(move) for move in opening["moves"]]


MODERN_BOT = textwrap.dedent('''
    """假机器人：带 set_seed / load_opening_history 钩子。"""
    import random

    RANDOM_AT_IMPORT = random


    def _first(board, wanted):
        for row in range(9):
            for column in range(9):
                if board[row][column] not in wanted:
                    continue
                for dr, dc in ((-1, 0), (0, -1), (1, 0), (0, 1)):
                    r, c = row + dr, column + dc
                    while 0 <= r < 9 and 0 <= c < 9:
                        cell = board[r][c]
                        if cell == ".":
                            return [[row, column], [r, c]]
                        if cell != "X":
                            break
                        r += dr
                        c += dc
        return [[0, 3], [1, 3]]


    class Player:
        def __init__(self):
            self.seed = None
            self.set_seed_calls = []
            self.opening_calls = []
            self.module_untouched = random is RANDOM_AT_IMPORT

        def set_seed(self, seed):
            self.set_seed_calls.append(seed)
            self.seed = seed
            return self

        def load_opening_history(self, opening):
            self.opening_calls.append(opening)
            return len(opening.get("moves") or [])

        def play_attacker(self, board):
            return _first(board, ("A",))

        def play_defender(self, board):
            return _first(board, ("D", "K"))
''').lstrip()

LEGACY_BOT = textwrap.dedent('''
    """假机器人：只有模块级 random，没有 set_seed（旧路径）。"""
    import random


    def _first(board, wanted):
        for row in range(9):
            for column in range(9):
                if board[row][column] not in wanted:
                    continue
                for dr, dc in ((-1, 0), (0, -1), (1, 0), (0, 1)):
                    r, c = row + dr, column + dc
                    while 0 <= r < 9 and 0 <= c < 9:
                        cell = board[r][c]
                        if cell == ".":
                            return [[row, column], [r, c]]
                        if cell != "X":
                            break
                        r += dr
                        c += dc
        return [[0, 3], [1, 3]]


    class Player:
        def __init__(self):
            self.sample = random.random()

        def play_attacker(self, board):
            return _first(board, ("A",))

        def play_defender(self, board):
            return _first(board, ("D", "K"))
''').lstrip()


# ---------------------------------------------------------------
# 生成器与过滤条件
# ---------------------------------------------------------------

class OpeningGeneratorTests(unittest.TestCase):
    def test_generator_is_deterministic_and_referee_verified(self):
        layers = ((2, 2),)
        first = openings.generate_openings(count=3, seed_base=31000, layers=layers)
        second = openings.generate_openings(count=3, seed_base=31000, layers=layers)
        self.assertEqual(openings.dumps(first), openings.dumps(second),
                         "同参数必须生成逐字节相同的开局库")
        self.assertEqual(openings.verify_openings(first, expect_count=3), [])
        self.assertEqual(first["summary"]["d4_unique"], 3)
        self.assertEqual(first["openings"][0]["opening_id"], "standard")
        self.assertEqual(first["openings"][0]["moves"], [])

    def test_layer_count_must_match_the_total(self):
        with self.assertRaises(ValueError):
            openings.generate_openings(count=5, layers=((2, 1),))

    def test_immediate_win_detection_matches_the_referee(self):
        # 王在 (3,5)（非近城堡格），攻方在 (3,3) 与 (3,6)：3,3 -> 3,4 两面夹王。
        rows = board_from([(3, 5, "K"), (3, 3, "A"), (3, 6, "A"), (8, 8, "A")])
        referee = openings.new_referee()
        self.assertTrue(openings.immediate_win(referee, rows, True))
        # 用真裁判确认这一步确实直接终局。
        referee.board = [list(line) for line in rows]
        self.assertTrue(referee.make_move(True, [[3, 3], [3, 4]]))
        self.assertTrue(referee.check_if_game_over(False))
        self.assertEqual(referee.winner, "A")
        # 标准初始局面没有一步胜着。
        self.assertFalse(openings.immediate_win(referee, list(openings.START_ROWS), True))
        self.assertFalse(openings.immediate_win(referee, list(openings.START_ROWS), False))

    def test_rejection_reasons_cover_terminal_and_material(self):
        referee = openings.new_referee()
        self.assertEqual(openings.rejection_reasons(referee, list(openings.START_ROWS), True), [])

        escaped = board_from([(0, 4, "K"), (8, 0, "A"), (8, 8, "A")]
                             + [(6, column, "D") for column in range(8)])
        self.assertIn("terminal", openings.rejection_reasons(referee, escaped, True))

        sparse = board_from([(4, 4, "K"), (4, 2, "A"), (4, 6, "A")])
        reasons = openings.rejection_reasons(referee, sparse, True)
        self.assertTrue(any(reason.startswith("attackers<") for reason in reasons), reasons)
        self.assertTrue(any(reason.startswith("defenders<") for reason in reasons), reasons)

    def test_positional_score_excludes_material(self):
        start = openings.positional_score(list(openings.START_ROWS))
        self.assertLessEqual(abs(start), openings.MAX_POSITIONAL_SCORE)

    def test_verify_catches_a_tampered_record(self):
        payload = openings.generate_openings(count=3, seed_base=33000, layers=((2, 2),))
        record = payload["openings"][1]
        record["d4_canonical_hash"] = "0" * 16
        self.assertTrue(openings.verify_openings(payload, expect_count=3))

        payload = openings.generate_openings(count=3, seed_base=33000, layers=((2, 2),))
        payload["openings"][1]["moves"][0] = [[4, 4], [4, 3]]   # 明显非法（起点是王）
        self.assertTrue(any("重放失败" in problem for problem in
                            openings.verify_openings(payload, expect_count=3)))


# ---------------------------------------------------------------
# 分层计划、独立开局库扩展、零重合
# ---------------------------------------------------------------

class BookPlanTests(unittest.TestCase):
    def test_plies_plan_distributes_the_count_evenly(self):
        plan = openings.layer_plan(count=60, plies=(2, 4, 6, 8))
        self.assertFalse(plan["include_standard"])
        self.assertEqual(plan["layers"], ((2, 15), (4, 15), (6, 15), (8, 15)))

        mixed = openings.layer_plan(count=60, plies=(2, 4, 6, 3, 5, 7))
        even = sum(number for plies, number in mixed["layers"] if plies % 2 == 0)
        odd = sum(number for plies, number in mixed["layers"] if plies % 2 == 1)
        self.assertEqual((even, odd), (30, 30))

    def test_remainder_explicit_layers_and_standard_inference(self):
        plan = openings.layer_plan(count=3, plies=(2, 4))
        self.assertEqual(plan["layers"], ((2, 2), (4, 1)))

        legacy = openings.layer_plan(count=40, layers=openings.DEFAULT_LAYERS)
        self.assertTrue(legacy["include_standard"])
        self.assertEqual(legacy["layers"], openings.DEFAULT_LAYERS)

        layered = openings.layer_plan(count=39, layers=openings.DEFAULT_LAYERS)
        self.assertFalse(layered["include_standard"])

        forced = openings.layer_plan(count=40, layers=openings.DEFAULT_LAYERS,
                                     include_standard=True)
        self.assertTrue(forced["include_standard"])

    def test_bad_plans_are_rejected(self):
        with self.assertRaises(ValueError):
            openings.layer_plan(count=5, layers=((2, 1),))
        with self.assertRaises(ValueError):
            openings.layer_plan(count=6, plies=(2,), layers=((2, 5),))
        with self.assertRaises(ValueError):
            openings.layer_plan(count=6, plies=(2, 2))
        with self.assertRaises(ValueError):
            openings.layer_plan(count=2, plies=(2, 4, 6))
        with self.assertRaises(ValueError):
            openings.layer_plan(count=40, include_standard=False)
        with self.assertRaises(ValueError):
            openings.layer_plan(count=6, plies=(10,))


class BookGenerationTests(unittest.TestCase):
    def test_book_without_standard_verifies_and_reports_parity(self):
        book = openings.generate_openings(count=4, seed_base=34000,
                                          layers=((2, 2), (3, 2)))
        self.assertEqual(openings.verify_openings(book), [])
        self.assertFalse(book["generator"]["include_standard"])
        self.assertEqual(book["summary"]["standard"], 0)
        self.assertEqual(len(book["openings"]), 4)
        self.assertEqual(book["summary"]["side_to_move"], {"attacker": 2, "defender": 2})
        self.assertIsNone(openings.openings_by_id(book).get("standard"))

    def test_legacy_book_still_requires_exactly_one_standard(self):
        book = openings.generate_openings(count=4, seed_base=35000,
                                          layers=((2, 2), (3, 2)))
        book["generator"].pop("include_standard")
        self.assertTrue(any("standard" in problem
                            for problem in openings.verify_openings(book)))

    def test_excluded_books_are_removed_and_detected(self):
        first = openings.generate_openings(count=3, seed_base=36000, layers=((2, 3),))
        second = openings.generate_openings(count=3, seed_base=37000, layers=((2, 3),),
                                            exclude_books=[first])
        self.assertEqual(openings.book_overlaps(second, [("first", first)]), [])
        self.assertFalse({record["d4_canonical_hash"] for record in first["openings"]}
                         & {record["d4_canonical_hash"] for record in second["openings"]})
        # 探测器本身必须能看见重合：把 first 原样当成另一份库比较。
        overlaps = openings.book_overlaps(first, [("first", first)])
        self.assertEqual(len(overlaps), len(first["openings"]))

    def test_id_prefix_is_visible_in_every_opening_id(self):
        book = openings.generate_openings(count=3, seed_base=38000, layers=((2, 2),),
                                          id_prefix="rel60")
        ids = [record["opening_id"] for record in book["openings"]]
        self.assertEqual(ids[0], "standard")
        for opening_id in ids[1:]:
            self.assertTrue(opening_id.startswith("rel60_"), opening_id)
        self.assertEqual(book["generator"]["id_prefix"], "rel60")
        self.assertEqual(openings.verify_openings(book), [])

    def test_generation_is_deterministic_with_exclusions(self):
        first = openings.generate_openings(count=3, seed_base=39000, layers=((2, 3),),
                                           id_prefix="mix60")
        second = openings.generate_openings(count=3, seed_base=39000, layers=((2, 3),),
                                            id_prefix="mix60", exclude_books=[first])
        third = openings.generate_openings(count=3, seed_base=39000, layers=((2, 3),),
                                           id_prefix="mix60", exclude_books=[first])
        self.assertEqual(openings.dumps(second), openings.dumps(third))

    def test_default_parameters_keep_the_frozen_payload_shape(self):
        """默认参数必须仍能重建冻结库（40 条、含 standard、ID 前缀 op）。

        ``generator.include_standard`` 属于"非默认选项才写"的键：默认生成的库
        必须**没有**这个键（与冻结 ``openings.json`` 逐字节一致），语义上按
        ``True`` 处理。所以这里断言键不存在，再用行为检查确认 standard 仍然在。
        """
        payload = openings.generate_openings(count=3, seed_base=40000, layers=((2, 2),))
        self.assertNotIn("include_standard", payload["generator"],
                         "默认格式必须省略 include_standard（冻结库就是省略的）")
        self.assertEqual(payload["summary"]["standard"], 1)
        self.assertEqual(payload["openings"][0]["opening_id"], "standard")
        self.assertEqual(payload["openings"][0]["plies"], 0)
        self.assertNotIn("id_prefix", payload["generator"])
        self.assertNotIn("exclude_books", payload["generator"])
        self.assertEqual(payload["openings"][1]["opening_id"].split("_")[0], "op")
        self.assertEqual(openings.verify_openings(payload), [],
                         "省略 include_standard 的默认库必须按旧语义校验通过")


class GenerateCommandTests(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = openings.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_cli_generates_two_disjoint_books_and_verifies_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            even = base / "even.json"
            code, _out, err = self.run_cli([
                "generate", "--count", "3", "--plies", "2", "--seed-base", "41000",
                "--id-prefix", "ev", "--output", str(even)])
            self.assertEqual(code, 0, err)

            mixed = base / "mixed.json"
            code, _out, err = self.run_cli([
                "generate", "--count", "3", "--plies", "3", "--seed-base", "42000",
                "--id-prefix", "mx", "--exclude-books", str(even),
                "--output", str(mixed)])
            self.assertEqual(code, 0, err)

            code, out, err = self.run_cli([
                "verify", str(mixed), "--exclude-books", str(even)])
            self.assertEqual(code, 0, err)
            self.assertIn("奇偶", out)
            self.assertIn("零重合", out)

            payload = openings.load_openings(mixed)
            self.assertEqual(openings.verify_openings(payload), [])
            self.assertFalse({record["d4_canonical_hash"] for record in payload["openings"]}
                             & {record["d4_canonical_hash"]
                                for record in openings.load_openings(even)["openings"]})

    def test_cli_rejects_an_inconsistent_plan(self):
        code, _out, err = self.run_cli([
            "generate", "--count", "5", "--plies", "2", "--layers", "2:5"])
        self.assertEqual(code, 2)
        self.assertIn("只能给一个", err)


# ---------------------------------------------------------------
# D4 对称
# ---------------------------------------------------------------

class D4Tests(unittest.TestCase):
    def test_transforms_keep_the_symmetric_start_position(self):
        for index in range(len(openings.TRANSFORMS)):
            self.assertEqual(openings.transform_rows(list(openings.START_ROWS), index),
                             list(openings.START_ROWS),
                             "初始局面在 D4 下必须不变：%s"
                             % openings.TRANSFORM_NAMES[index])

    def test_canonical_hash_covers_symmetry_and_side_to_move(self):
        opening = generated_opening()
        referee = openings.new_referee()
        boards = openings.replay_opening(referee, opening_flat(opening))
        final = boards[-1]
        canonical = openings.d4_canonical_hash(referee, final, True)
        for index in range(len(openings.TRANSFORMS)):
            rotated = openings.transform_rows(final, index)
            self.assertEqual(openings.d4_canonical_hash(referee, rotated, True), canonical)
        self.assertNotEqual(openings.d4_canonical_hash(referee, final, True),
                            openings.d4_canonical_hash(referee, final, False),
                            "规范哈希必须包含行动方")

    def test_game_key_dedups_rotated_games(self):
        opening = generated_opening()
        sequence = opening_flat(opening)
        keys = set()
        for index in range(len(openings.TRANSFORMS)):
            func = openings.TRANSFORMS[index][1]
            rotated = []
            for sr, sc, er, ec in sequence:
                from_row, from_column = func(sr, sc)
                to_row, to_column = func(er, ec)
                rotated.append((from_row, from_column, to_row, to_column))
            keys.add(openings.d4_canonical_game_key(rotated))
        self.assertEqual(len(keys), 1, "旋转/镜像后的棋谱必须归一到同一个键")


# ---------------------------------------------------------------
# 冻结开局库（Codex 生成后自动启用）
# ---------------------------------------------------------------

@unittest.skipUnless(OPENINGS_FILE.is_file(),
                     "未生成 experiments/openings.json：先运行 "
                     "py -3.12 -B experiments/openings.py generate")
class OpeningsFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = openings.load_openings(OPENINGS_FILE)

    def test_book_is_frozen_and_verifiable(self):
        self.assertTrue(self.payload.get("frozen"))
        self.assertEqual(openings.verify_openings(self.payload), [])
        self.assertEqual(len(self.payload["openings"]), openings.OPENING_COUNT)

    def test_layers_styles_and_standard(self):
        records_ = self.payload["openings"]
        standard = [record for record in records_ if record["opening_id"] == "standard"]
        self.assertEqual(len(standard), 1)
        self.assertEqual(standard[0]["moves"], [])
        self.assertEqual(standard[0]["plies"], 0)

        layered = [record for record in records_ if record["opening_id"] != "standard"]
        self.assertEqual(len(layered), openings.OPENING_COUNT - 1)
        counts = {}
        styles = set()
        for record in layered:
            counts[record["plies"]] = counts.get(record["plies"], 0) + 1
            styles.add(record["style"])
        self.assertEqual(counts, {plies: number for plies, number in openings.DEFAULT_LAYERS})
        self.assertEqual(styles, set(openings.STYLES))
        for record in layered:
            self.assertEqual(len(record["moves"]), record["plies"])
            self.assertIn(record["plies"], openings.OPENING_PLIES)
            self.assertEqual(record["side_to_move"], "attacker")

    def test_openings_are_d4_unique(self):
        hashes = {record["d4_canonical_hash"] for record in self.payload["openings"]}
        self.assertEqual(len(hashes), len(self.payload["openings"]))

    def test_every_opening_replays_through_the_referee(self):
        referee = openings.new_referee()
        for record in self.payload["openings"]:
            moves = [openings.flat_move(move) for move in record["moves"]]
            boards = openings.replay_opening(referee, moves)      # 非法/终局会抛错
            self.assertEqual(boards[-1], record["final_board"])
            self.assertEqual(len(boards) - 1, record["plies"])
            self.assertEqual(openings.rejection_reasons(
                referee, boards[-1], record["plies"] % 2 == 0), [])


# ---------------------------------------------------------------
# 裁判重放：历史、回合数与前缀
# ---------------------------------------------------------------

class RefereeReplayTests(unittest.TestCase):
    def _openings(self):
        if OPENINGS_FILE.is_file():
            return openings.load_openings(OPENINGS_FILE)["openings"][:6]
        return [generated_opening()]

    def test_apply_opening_keeps_the_full_referee_history(self):
        referee = openings.new_referee()
        for record in self._openings():
            moves = [openings.flat_move(move) for move in record["moves"]]
            expected_boards = openings.replay_opening(referee, moves)

            # 独立重算裁判哈希：每个前缀局面 + 其行动方，全部用裁判自己的算法。
            scratch = openings.new_referee()
            expected_hashes = []
            for index, rows in enumerate(expected_boards):
                scratch.board = [list(line) for line in rows]
                expected_hashes.append(scratch.compute_zobrist_hash(index % 2 == 0))

            game = matches.RecordedTablut()
            applied = game.apply_opening({"moves": record["moves"]})
            self.assertEqual(applied, len(moves))
            self.assertEqual(game.boards, expected_boards)
            self.assertEqual(game.past_positions, expected_hashes)
            self.assertEqual(game.rounds_played, len(moves))
            self.assertIsNone(game.winner)

    def test_recorded_loop_matches_the_referee(self):
        reference = matches.RecordedTablut()
        reference_output = io.StringIO()
        with contextlib.redirect_stdout(reference_output):
            reference.play(ScriptedPlayer(), ScriptedPlayer())

        recorded = matches.RecordedTablut()
        recorded_output = io.StringIO()
        with contextlib.redirect_stdout(recorded_output):
            matches.play_recorded(recorded, ScriptedPlayer(), ScriptedPlayer())

        self.assertEqual(recorded.boards, reference.boards)
        self.assertEqual(recorded.past_positions, reference.past_positions)
        self.assertEqual(recorded.winner, reference.winner)
        self.assertEqual(recorded.rounds_played, reference.rounds_played)
        self.assertEqual(recorded_output.getvalue(), reference_output.getvalue(),
                         "记录版循环的输出（含终局与超时提示）必须与裁判一致")

    def test_opening_is_never_charged_to_the_bots(self):
        opening = generated_opening()
        source = openings.replay_opening(openings.new_referee(), opening_flat(opening))[-1]
        # 开局重放本身要花时间，但机器人时钟只从它们的第一次调用开始。
        game = matches.RecordedTablut()
        game.apply_opening({"moves": opening["moves"]})
        self.assertEqual(game.boards[-1], source)
        self.assertEqual(len(game.boards) - 1, opening["plies"])


# ---------------------------------------------------------------
# 对局记录：开局前缀、种子、兼容性
# ---------------------------------------------------------------

class PlayGameTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        self.runs = base / "runs"
        self.batches = base / "batches"
        self.runs.mkdir()
        self.batches.mkdir()
        self.modern = base / "modern_bot.py"
        self.modern.write_text(MODERN_BOT, encoding="utf-8")
        self.legacy = base / "legacy_bot.py"
        self.legacy.write_text(LEGACY_BOT, encoding="utf-8")
        for patcher in (
            mock.patch.object(matches, "RUNS_DIR", self.runs),
            mock.patch.object(matches, "BATCHES_DIR", self.batches),
            mock.patch.object(records, "RUNS_DIR", self.runs),
            mock.patch.object(records, "HUMAN_GAMES_DIR", self.batches),
            mock.patch.object(matches, "resolve_version", self.resolve_version),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def resolve_version(self, version_id):
        path = self.modern if version_id == "bot-a" else self.modern
        return {"id": version_id, "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    def play(self, **kwargs):
        return matches.play_game("bot-a", "bot-b", 500, "batch-open",
                                 "batch-open-00001", **kwargs)

    def test_opening_runs_record_prefix_hashes_and_bot_seeds(self):
        opening = generated_opening()
        payload = self.play(opening=opening, attacker_seed=11, defender_seed=12)

        self.assertEqual(payload["opening_id"], opening["opening_id"])
        self.assertEqual(payload["opening_plies"], opening["plies"])
        self.assertEqual(payload["plies"], len(payload["moves"]))
        self.assertEqual(len(payload["boards"]), payload["plies"] + 1)
        self.assertEqual([step["kind"] for step in payload["moves"][:opening["plies"]]],
                         ["opening"] * opening["plies"])
        self.assertTrue(all(step["elapsed_seconds"] is None
                            for step in payload["moves"][:opening["plies"]]))
        self.assertTrue(all(step["kind"] == "bot"
                            for step in payload["moves"][opening["plies"]:]))
        self.assertEqual(payload["bot_seeds"], {"attacker": 11, "defender": 12})
        self.assertEqual(payload["fault_category"], "clean")
        self.assertLess(payload["attacker_elapsed_seconds"], 1.0)
        self.assertLess(payload["defender_elapsed_seconds"], 1.0)

        prefixed = openings.replay_opening(openings.new_referee(), opening_flat(opening))
        self.assertEqual(payload["boards"][:len(prefixed)], prefixed)

        self.assertEqual(payload["rounds_played"], payload["plies"])

        loaded = records.load_run("batch-open-00001")
        self.assertEqual(loaded["opening_id"], opening["opening_id"])
        self.assertEqual(loaded["opening_plies"], opening["plies"])
        self.assertEqual(loaded["boards"], payload["boards"])

    def test_standard_game_keeps_the_old_record_shape(self):
        payload = self.play()
        self.assertEqual(payload["opening_id"], "standard")
        self.assertEqual(payload["opening_plies"], 0)
        self.assertEqual(payload["plies"], len(payload["moves"]))
        self.assertTrue(all(step["kind"] == "bot" for step in payload["moves"]))
        self.assertEqual(len(payload["boards"]), payload["plies"] + 1)
        self.assertEqual(payload["rounds_played"], payload["plies"])


class RecordsCompatTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        self.runs = base / "runs"
        self.runs.mkdir()
        for patcher in (mock.patch.object(records, "RUNS_DIR", self.runs),
                        mock.patch.object(records, "HUMAN_GAMES_DIR", self.runs)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def write(self, run_id, payload):
        path = self.runs / f"{run_id}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def test_legacy_record_without_opening_fields_reads_as_standard(self):
        self.write("legacy-run", {
            "experiment_id": "legacy-run", "source": "observer",
            "result": "attacker_win", "end_reason": "king_captured", "plies": 1,
            "moves": [{"side": "attacker", "kind": "bot",
                       "move": [[0, 3], [1, 3]], "elapsed_seconds": 1.0}],
        })
        run = records.load_run("legacy-run")
        self.assertEqual(run["opening_id"], "standard")
        self.assertEqual(run["opening_plies"], 0)
        self.assertEqual(len(run["boards"]), 2)

    def test_opening_ply_count_is_derived_from_the_prefix(self):
        self.write("prefix-run", {
            "experiment_id": "prefix-run", "source": "arbitrary",
            "result": "draw", "end_reason": "repeated_position", "plies": 2,
            "moves": [{"side": "attacker", "kind": "opening", "move": [[0, 3], [1, 3]],
                       "elapsed_seconds": None},
                      {"side": "defender", "kind": "opening", "move": [[8, 4], [8, 5]],
                       "elapsed_seconds": None}],
            "boards": ["x", "y", "z"],
        })
        run = records.load_run("prefix-run")
        self.assertEqual(run["opening_plies"], 2)
        self.assertEqual(run["opening_id"], "standard")

    def test_summary_exposes_opening_fields(self):
        path = self.write("summary-run", {
            "experiment_id": "summary-run", "source": "observer", "opening_id": "op_02_press_01",
            "opening_plies": 2, "result": "draw", "players": {"attacker": "a", "defender": "b"},
            "plies": 4, "moves": [],
        })
        info = path.stat()
        summary = records.read_summary(path, info.st_mtime_ns, info.st_size)
        self.assertEqual(summary["opening_id"], "op_02_press_01")
        self.assertEqual(summary["opening_plies"], 2)


# ---------------------------------------------------------------
# 种子注入
# ---------------------------------------------------------------

class LoadBotTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        self.modern = base / "modern_bot.py"
        self.modern.write_text(MODERN_BOT, encoding="utf-8")
        self.legacy = base / "legacy_bot.py"
        self.legacy.write_text(LEGACY_BOT, encoding="utf-8")

    def version(self, path):
        return {"id": "fake", "path": str(path)}

    def test_set_seed_wins_and_module_random_is_left_alone(self):
        player = matches.load_bot(self.version(self.modern), 11)
        self.assertEqual(player.set_seed_calls, [11])
        self.assertEqual(player.seed, 11)
        self.assertTrue(player.module_untouched,
                        "有 set_seed 的机器人不能再被替换模块级 random")

    def test_legacy_bot_still_gets_its_seeded_module_random_first(self):
        first = matches.load_bot(self.version(self.legacy), 11)
        second = matches.load_bot(self.version(self.legacy), 11)
        other = matches.load_bot(self.version(self.legacy), 12)
        self.assertEqual(first.sample, second.sample)
        self.assertNotEqual(first.sample, other.sample)
        self.assertAlmostEqual(first.sample, random.Random(11).random())

    def test_opening_history_hook_receives_the_move_list(self):
        player = matches.load_bot(self.version(self.modern), 7)
        opening = generated_opening()
        self.assertTrue(matches.attach_opening_history(player, opening))
        self.assertEqual(len(player.opening_calls), 1)
        self.assertEqual(player.opening_calls[0]["moves"], opening["moves"])
        self.assertEqual(player.opening_calls[0]["opening_id"], opening["opening_id"])

    def test_bot_without_the_hook_is_skipped_silently(self):
        player = matches.load_bot(self.version(self.legacy), 7)
        self.assertFalse(matches.attach_opening_history(player, generated_opening()))


# ---------------------------------------------------------------
# 赛程与汇总
# ---------------------------------------------------------------

class ArenaScheduleTests(unittest.TestCase):
    def test_standard_schedule_shape_is_unchanged(self):
        args = argparse.Namespace(single=None, versions=["a", "b"], seed=42000, pairs=2)
        self.assertEqual(arena.make_schedule(args), [
            {"attacker": "a", "defender": "b", "seed": 42000},
            {"attacker": "b", "defender": "a", "seed": 42000},
            {"attacker": "a", "defender": "b", "seed": 42001},
            {"attacker": "b", "defender": "a", "seed": 42001},
        ])

    def test_opening_pairs_roles_on_the_same_opening_and_seeds(self):
        opening_set = {"payload": {"openings": [
            {"opening_id": "opA", "opening_seed": 1},
            {"opening_id": "opB", "opening_seed": 2},
        ]}}
        args = argparse.Namespace(single=None, versions=["v1", "v2"], seed=900, pairs=2)
        schedule = arena.make_schedule(args, opening_set)
        self.assertEqual(len(schedule), 4)
        first, swapped = schedule[0], schedule[1]
        self.assertEqual(first["opening_id"], "opA")
        self.assertEqual(swapped["opening_id"], "opA")
        self.assertEqual(first["seed"], swapped["seed"])
        self.assertEqual((first["attacker"], first["defender"]), ("v1", "v2"))
        self.assertEqual((swapped["attacker"], swapped["defender"]), ("v2", "v1"))
        self.assertEqual(first["defender_bot_seed"], swapped["attacker_bot_seed"])
        self.assertEqual(first["attacker_bot_seed"], swapped["defender_bot_seed"])
        self.assertEqual(first["attacker_bot_seed"], arena.bot_seed("v1", "opA", 900))
        self.assertEqual(schedule[2]["opening_id"], "opB")


class ArenaSummaryTests(unittest.TestCase):
    """用合成 run 文件验证汇总口径（不跑真实对局）。"""

    SHA = "a" * 64
    # 两条棋谱互为 90° 旋转：完整棋谱唯一数应为 2，D4 唯一数应为 1。
    SEQUENCE_A = [[0, 3, 1, 3], [8, 4, 8, 5]]
    SEQUENCE_B = [[3, 8, 3, 7], [4, 0, 5, 0]]

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.runs = Path(self._tmp.name) / "runs"
        self.runs.mkdir()
        for patcher in (mock.patch.object(arena, "RUNS_DIR", self.runs),
                        mock.patch.object(records, "RUNS_DIR", self.runs)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_run(self, run_id, attacker, defender, seed, opening_id, sequence,
                  result="attacker_win", **overrides):
        # 种子按机器人身份固定：换边后同一个机器人仍拿到同一个种子。
        seeds = {"bot-a": 11, "bot-b": 12}
        payload = {
            "schema_version": 1, "experiment_id": run_id, "batch_id": "batch-sum",
            "source": "arena", "date": "2026-12-03T12:00:00+08:00", "seed": seed,
            "bot_seeds": {"attacker": seeds[attacker], "defender": seeds[defender]},
            "players": {"attacker": attacker, "defender": defender},
            "version_hashes": {"attacker": self.SHA, "defender": self.SHA},
            "result": result, "end_reason": "king_captured",
            "opening_id": opening_id, "opening_plies": 0,
            "attacker_elapsed_seconds": 5.0, "defender_elapsed_seconds": 6.0,
            "plies": len(sequence),
            "timeout": False, "illegal_move": False, "exception": "",
            "boards": ["x"] * (len(sequence) + 1),
            "moves": [{"side": "attacker" if index % 2 == 0 else "defender",
                       "kind": "bot", "move": move, "elapsed_seconds": 1.0}
                      for index, move in enumerate(sequence)],
        }
        payload.update(overrides)
        (self.runs / f"{run_id}.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return payload

    def task(self):
        schedule = [
            {"attacker": "bot-a", "defender": "bot-b", "seed": 700, "opening_id": "standard"},
            {"attacker": "bot-b", "defender": "bot-a", "seed": 700, "opening_id": "standard"},
            {"attacker": "bot-a", "defender": "bot-b", "seed": 701, "opening_id": "op_02_press_01"},
            {"attacker": "bot-b", "defender": "bot-a", "seed": 701, "opening_id": "op_02_press_01"},
        ]
        return {"id": "batch-sum", "schedule": schedule,
                "opening_set": {"path": "openings.json", "sha256": "b" * 64,
                                "count": 2, "frozen": True,
                                "openings": [{"opening_id": "standard", "moves": []},
                                             {"opening_id": "op_02_press_01", "moves": []}]}}

    def build_runs(self):
        self.write_run("batch-sum-00001", "bot-a", "bot-b", 700, "standard", self.SEQUENCE_A)
        self.write_run("batch-sum-00002", "bot-b", "bot-a", 700, "standard", self.SEQUENCE_A,
                       result="defender_win")
        self.write_run("batch-sum-00003", "bot-a", "bot-b", 701, "op_02_press_01",
                       self.SEQUENCE_B, result="defender_win", end_reason="timeout",
                       timeout=True, defender_elapsed_seconds=6.0)
        self.write_run("batch-sum-00004", "bot-b", "bot-a", 701, "op_02_press_01",
                       self.SEQUENCE_B, result="attacker_win")

    def test_report_has_roles_faults_seeds_hashes_and_dedup(self):
        self.build_runs()
        summary = arena.summarize(self.task())

        self.assertEqual(summary["planned_games"], 4)
        self.assertEqual(summary["recorded_games"], 4)
        self.assertEqual(summary["faults"]["games"], 4)
        self.assertEqual(summary["faults"]["timeout"], 1)
        self.assertEqual(summary["faults"]["clean"], 3)
        self.assertEqual(summary["end_reasons"]["timeout"], 1)

        dedup = summary["dedup"]
        self.assertEqual(dedup["unique_openings"], 2)
        self.assertEqual(dedup["unique_prefix_6ply"], 2)
        self.assertEqual(dedup["unique_full_games"], 2)
        self.assertEqual(dedup["d4_unique_full_games"], 1,
                         "旋转镜像后的完整棋谱必须被 D4 归一")

        self.assertEqual(len(summary["matchups"]), 1)
        matchup = summary["matchups"][0]
        self.assertEqual(matchup["version"], "bot-a")
        self.assertEqual(matchup["opponent"], "bot-b")
        self.assertAlmostEqual(matchup["score_rate"], 0.5)
        self.assertEqual(matchup["paired_groups"], 2)
        self.assertIsNotNone(matchup["paired_score_interval_95"])
        for side in ("attacker", "defender"):
            self.assertIn(side, matchup["roles"])
            self.assertEqual(matchup["roles"][side]["games"], 2)
            self.assertIsNotNone(matchup["roles"][side]["score_rate_interval_95"]["low"])
        self.assertEqual(matchup["identity"]["bot-a"]["bot_seeds"], [11])
        self.assertEqual(matchup["identity"]["bot-b"]["bot_seeds"], [12])
        self.assertEqual(matchup["identity"]["bot-a"]["sha256"], [self.SHA])
        self.assertEqual(matchup["faults"]["timeout"], 1)
        self.assertAlmostEqual(matchup["score_rate_clean"], 2 / 3)

    def test_same_sha_versions_are_flagged_not_double_counted(self):
        self.build_runs()
        summary = arena.summarize(self.task())
        aliases = summary["same_sha"]["aliases"]
        self.assertEqual(len(aliases), 1)
        self.assertEqual(aliases[0]["versions"], ["bot-a", "bot-b"])
        self.assertTrue(summary["same_sha"]["warnings"])


# ---------------------------------------------------------------
# V4 根节点评分口径
# ---------------------------------------------------------------

class RootBoundTests(unittest.TestCase):
    def test_bound_rule_is_a_window_property(self):
        INF = V4.INF
        self.assertEqual(V4._root_bound(10, -INF, INF), "EXACT")
        self.assertEqual(V4._root_bound(10, 5, INF), "EXACT")
        self.assertEqual(V4._root_bound(5, 5, INF), "UPPER")
        self.assertEqual(V4._root_bound(4, 5, INF), "UPPER")
        self.assertEqual(V4._root_bound(10, 5, 8), "LOWER")

    def decisions(self):
        player = V4.Player()
        move = player.play_attacker(list(V4.START_ROWS))
        self.assertEqual(len(player.decisions), 1)
        return move, player.decisions[-1]

    def test_candidates_are_window_labelled_at_one_depth(self):
        move, decision = self.decisions()
        candidates = decision["candidates"]
        self.assertGreater(len(candidates), 1)
        depth = decision["completed_depth"]
        self.assertGreaterEqual(depth, 2)
        for candidate in candidates:
            self.assertEqual(set(candidate), {"move", "score", "bound", "depth"})
            self.assertIn(candidate["bound"], {"EXACT", "UPPER", "LOWER"})
            self.assertIsInstance(candidate["score"], int)
            self.assertEqual(candidate["depth"], depth,
                             "候选与 completed_depth 必须来自同一次完整迭代")

        # 最优分必然在搜索中刷新过 alpha，因此在遥测里必须是 EXACT。
        best = max(candidate["score"] for candidate in candidates)
        self.assertEqual(candidates[0]["score"], best)
        self.assertEqual(candidates[0]["bound"], "EXACT")
        # 与最优同分的其他候选只可能因为剪枝拿到上界，绝不能标成 EXACT。
        for candidate in candidates[1:]:
            if candidate["score"] == best:
                self.assertEqual(candidate["bound"], "UPPER",
                                 "剪枝得到的同分不能标成 EXACT：%r" % (candidate,))

        legal = openings.legal_moves(list(V4.START_ROWS), True)
        self.assertIn((move[0][0], move[0][1], move[1][0], move[1][1]), legal)
        sampling = decision.get("root_sampling") or {}
        if sampling.get("applied"):
            pool = {tuple(item["move"]): item["score"] for item in sampling["sample_pool"]}
            self.assertIn(tuple(decision["chosen_move"]), pool)
            self.assertLessEqual(best - pool[tuple(decision["chosen_move"])], sampling["delta"])
        elif not decision["fallback_used"]:
            self.assertEqual(candidates[0]["move"], decision["chosen_move"],
                             "未触发抽样时取搜索的最优着")

    def test_root_loop_marks_a_failed_low_candidate_as_upper(self):
        """根节点窗口的直接回归：[10, 12, 10] 的第三个候选必须标 UPPER。"""
        engine = V4.Engine()
        root_moves = engine.gen_moves(True)
        self.assertGreaterEqual(len(root_moves), 3)
        script = [10, 12, 10] + [5] * (len(root_moves) - 3)
        calls = {"index": 0}

        def fake_negamax(self, depth, alpha, beta, side, ply):
            index = calls["index"]
            calls["index"] = index + 1
            return -script[index]

        with mock.patch.object(V4.AlphaBetaSearch, "_negamax", fake_negamax):
            search = V4.AlphaBetaSearch(engine, V4.perf_counter() + 5.0)
            best, score, depth_done, scored = search.run(
                True, {V4.START_KEY_ATTACKER}, 1)

        self.assertEqual(score, 12)
        self.assertEqual(calls["index"], len(root_moves))
        self.assertEqual(len(scored), len(root_moves))
        # 排序稳定：先是 12，然后是按搜索顺序出现的两个 10。
        self.assertEqual([item[0] for item in scored[:3]], [12, 10, 10])
        self.assertEqual(scored[0][2], "EXACT")
        self.assertEqual(scored[1][2], "EXACT", "第一个 10 刷新过 alpha，是真分数")
        self.assertEqual(scored[2][2], "UPPER", "剪枝后的同分只能给上界")
        self.assertTrue(all(item[3] == 1 for item in scored))
        self.assertTrue(all(item[2] == "UPPER" for item in scored[3:]))

    def test_v4_keeps_the_v3_move_choice(self):
        def play(module):
            player = module.Player(max_depth=2)
            move = player.play_attacker(list(module.START_ROWS))
            return move, player.decisions[-1]

        v4_move, v4_decision = play(load_module(STAGE1_PATH, "test_v4_stage1"))
        v3_move, v3_decision = play(V3)
        self.assertFalse(v4_decision["fallback_used"])
        self.assertEqual(v4_move, v3_move)
        self.assertEqual(v4_decision["completed_depth"], v3_decision["completed_depth"])
        self.assertEqual(
            [(c["move"], c["score"]) for c in v4_decision["candidates"]],
            [(c["move"], c["score"]) for c in v3_decision["candidates"]])


# ---------------------------------------------------------------
# V4 钩子与版本注册
# ---------------------------------------------------------------

class V4HookTests(unittest.TestCase):
    def test_no_argument_player_and_set_seed(self):
        first = V4.Player()
        second = V4.Player()
        self.assertEqual(first.seed, V4.Player.DEFAULT_SEED)
        first.set_seed(7)
        second.set_seed(7)
        self.assertEqual(first.seed, 7)
        self.assertEqual(first._rng.random(), second._rng.random())
        with self.assertRaises(TypeError):
            first.set_seed("7")

    def test_load_opening_history_uses_the_bot_own_hash(self):
        opening = generated_opening()
        boards = openings.replay_opening(openings.new_referee(), opening_flat(opening))
        expected = {V4.position_key(V4.decode_board(rows), index % 2 == 0)
                    for index, rows in enumerate(boards)}

        player = V4.Player(total_budget=20.0, safety_margin=5.0,
                           max_move_budget=0.05, max_depth=1)
        added = player.load_opening_history({"moves": opening["moves"]})
        self.assertEqual(added, len(boards))
        self.assertEqual(player._history[True], expected)
        self.assertEqual(player._history[False], expected)

        # 第一次真正落子时 _sync_game 不能把前缀历史当成"新对局"清掉。
        resets = player._resets
        move = player.play_attacker(boards[-1])
        self.assertEqual(player._resets, resets)
        self.assertIn((move[0][0], move[0][1], move[1][0], move[1][1]),
                      openings.legal_moves(boards[-1], True))

    def test_manifest_registers_the_candidate(self):
        self.assertEqual(V4.VERSION_ID, "zdh-v4-search")
        version = records.resolve_version("zdh-v4-search")
        self.assertEqual(version["path"], "zdh-v4-search/TeamXX.py")
        self.assertEqual(version["sha256"],
                         hashlib.sha256(V4_PATH.read_bytes()).hexdigest())
        # V5 发布后 v4 不再是 current：它仍是可复现的冻结基线，但不是提交件。
        self.assertFalse(version["current"])

    def test_manifest_marks_the_v5_release_as_current(self):
        """发布锁：manifest 的 current、发行目录与提交件必须是同一份字节。"""
        manifest = json.loads(
            (records.VERSIONS_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["current"], "zdh-v5-release")
        release = records.resolve_version("zdh-v5-release")
        self.assertTrue(release["current"])
        self.assertEqual(release["status"], "release")
        digest = hashlib.sha256(
            (records.VERSIONS_DIR / release["path"]).read_bytes()).hexdigest()
        self.assertEqual(release["sha256"], digest)
        submitted = records.PROJECT_ROOT / "submission" / "v5" / "TeamXX.py"
        self.assertEqual(hashlib.sha256(submitted.read_bytes()).hexdigest(), digest)


if __name__ == "__main__":
    unittest.main()
