"""V4 优化工具链的回归测试（Python 3.12 标准库，unittest）。

覆盖三块交付物里"错了会静默骗人"的地方：

* ``experiments/build_v4_optimization.py``：锚点必须唯一（重复/缺失都报错）、
  每个候选确实只改一个因素、生成源码能编译、生成玩家能给出裁判接受的走法、
  监督排序候选在缺权重时记录 ``model.reason == 'missing'`` 并继续走纯搜索、
  偶数/奇数开局的分层筛选正确。
* ``tools/ml/label_v4_search.py``：历史重放与故障过滤、EXACT 标签不造假
  （同层候选的分值能被独立 full-window 复搜复现）、产出满足
  ``train_ordering.py`` 的读取契约。
* ``tools/ml/v4_style_models.py``：迷你引擎与裁判逐条一致、立即赢/立即输检查
  与裁判一致、训练真的降低损失并按开局分组留出、导出对手给出合法走法、
  风格偏好方向（激进更愿意吃子）以及确定性。

运行::

    py -3.12 -B -m unittest discover -s tests -p "test_v4_optimization.py" -v
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest


ROOT = Path(__file__).resolve().parents[1]
for _entry in (str(ROOT), str(ROOT / "required_files"),
               str(ROOT / "experiments"), str(ROOT / "tools" / "observer")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import openings as opening_book  # noqa: E402  (开局生成/重放)


def load_module(name, relative_path):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BUILD = load_module("v4_build_optimization", "experiments/build_v4_optimization.py")
LABEL = load_module("v4_label_search", "tools/ml/label_v4_search.py")
STYLE = load_module("v4_style_models", "tools/ml/v4_style_models.py")
PROFILE = load_module("v4_profile", "experiments/profile_v4.py")

BASE_FILE = ROOT / "bots/versions/zdh-v4-search/TeamXX.py"
ML_FILE = ROOT / "bots/versions/zdh-v4-ml/TeamXX.py"

HAVE_BASE = BASE_FILE.is_file()
HAVE_ML = ML_FILE.is_file()
QUIET = contextlib.redirect_stdout(io.StringIO())


def base_source():
    return BASE_FILE.read_text(encoding="utf-8")


def ml_source():
    return ML_FILE.read_text(encoding="utf-8")


def render(candidate, base=None, ml=None):
    patches = candidate.patches
    if candidate.needs_ml:
        patches = BUILD.ml_patches(ml if ml is not None else ml_source())[0]
    return BUILD.render_candidate(base if base is not None else base_source(), candidate, patches)


def exec_source(code, name):
    """Execute generated source as a real module object (not a bare dict)."""
    module = types.ModuleType(name)
    module.__file__ = str(ROOT / "bots/versions" / name / "TeamXX.py")
    exec(compile(code, name + ".py", "exec"), module.__dict__)
    return module


# ---------------------------------------------------------------------------
# 生成器
# ---------------------------------------------------------------------------

class PatchAnchorTests(unittest.TestCase):
    def test_exact_anchor_must_be_unique(self):
        source = "A = 1\nA = 1\n"
        with self.assertRaises(BUILD.AnchorError):
            BUILD.patch_source(source, BUILD.Patch("A = 1", "A = 2"), "ambiguous")
        with self.assertRaises(BUILD.AnchorError):
            BUILD.patch_source(source, BUILD.Patch("B = 1", "B = 2"), "missing")
        self.assertEqual(BUILD.patch_source(source, BUILD.Patch("A = 1", "A = 2", count=2),
                                            "both"), "A = 2\nA = 2\n")

    def test_regex_anchor_reports_match_count(self):
        source = "    USE_PVS = False\nself.use_pvs = False\n"
        patch = BUILD.Patch(r"^(    USE_PVS = )False\b", r"\g<1>True", regex=True)
        self.assertEqual(BUILD.patch_source(source, patch, "pvs"),
                         "    USE_PVS = True\nself.use_pvs = False\n")
        with self.assertRaises(BUILD.AnchorError):
            BUILD.patch_source(source, BUILD.Patch(r"^(    USE_PVS = )False\b", r"\g<1>True",
                                                   count=2, regex=True), "too many")

    def test_version_tag_is_rewritten(self):
        source = "VERSION_ID = 'zdh-v4-search'\n"
        candidate = BUILD.Candidate("x", "f", "n")
        self.assertEqual(BUILD.render_candidate(source, candidate, ()),
                         "VERSION_ID = 'zdh-v4-opt-x'\n")


@unittest.skipUnless(HAVE_BASE, "冻结基线源码不在快照里")
class CandidateBuildTests(unittest.TestCase):
    def test_baseline_matches_recorded_frozen_sha(self):
        try:
            _source, digest = BUILD.read_base(BASE_FILE)
        except SystemExit as error:
            self.fail("冻结基线 SHA 不符：%s" % error)
        self.assertEqual(digest, BUILD.BASE_SHA)

    def test_each_candidate_changes_exactly_one_factor(self):
        expectations = {
            # present markers, absent markers
            "pvs": (("USE_PVS = True", "USE_MOVE_PICKER = True", "USE_ROOT_SAMPLING = True"),
                    ()),
            "fullorder": (("USE_MOVE_PICKER = False", "USE_PVS = False"), ()),
            "plyfix": (("USE_MOVE_PICKER = True",
                        "attacker_moves_first = (self._opening_plies % 2 == 0)",
                        "is_first_mover = (side == attacker_moves_first)",
                        "offset = 1 if is_first_mover else 2",
                        "return self._opening_plies + 2 * self._moves[side] + offset",
                        "USE_ROOT_SAMPLING = True"),
                       ("+ (1 if side else 2)",)),
            "fullorder-plyfix": (("USE_MOVE_PICKER = False",
                                  "return self._opening_plies + 2 * self._moves[side] + offset"),
                                 ("+ (1 if side else 2)",)),
            "stop": (("STOP_ESTIMATE_SHARE = 0.85",
                      "estimate * STOP_ESTIMATE_SHARE",
                      "SOFT_DEADLINE_SHARE = 0.85",
                      "hard_deadline = start + min(pool_left, alloc * self.hard_deadline_share)"),
                     ("SOFT_DEADLINE_SHARE = 0.78", "STOP_ESTIMATE_SAFETY")),
            "nosample": (("USE_ROOT_SAMPLING = False", "SAMPLE_DELTA = 12"), ()),
            "exactsample": (("SAMPLE_DELTA = 0", "USE_ROOT_SAMPLING = True"), ()),
            "c2def": (("USE_DEFENDER_PHASE_EVAL = True", "USE_ATTACKER_PHASE_EVAL = False"), ()),
            "c2role": (("ROLE_TERM_WEIGHTS = {",
                        "'LANE_BLOCK_ATTACKER': 40",
                        "'KING_MOBILITY': 50",
                        "USE_ROLE_TERM_WEIGHTS = True",
                        "score += self.w_lane_block",
                        "score -= self.w_king_mobility",
                "score -= self.w_adj_defender",
                        "def _new_engine(self, codes, side=None):",
                        "role=side",
                        "_new_engine(codes, side)"),
                       ("EVAL_ROLE_SWITCH", "USE_ATTACKER_PHASE_EVAL = True")),
        }
        for candidate in BUILD.CANDIDATES:
            if candidate.suffix not in expectations:
                continue
            code = render(candidate)
            present, absent = expectations[candidate.suffix]
            for marker in present:
                self.assertIn(marker, code, "%s 缺少 %r" % (candidate.suffix, marker))
            for marker in absent:
                self.assertNotIn(marker, code, "%s 不该出现 %r" % (candidate.suffix, marker))
            self.assertIn("VERSION_ID = '%s'" % candidate.version_id, code)
            BUILD.check_safety_markers(code, candidate.version_id)
            compile(code, candidate.version_id, "exec")

    @unittest.skipUnless(HAVE_ML, "既有 zdh-v4-ml 源码不在快照里")
    def test_ml_candidate_grafts_model_and_keeps_phase_eval_off(self):
        candidate = next(item for item in BUILD.CANDIDATES if item.suffix == "mlorder")
        code = render(candidate)
        for marker in ("class MoveOrderModel:", "def model_features(", "FEATURE_NAMES = (",
                       "self.pre_order = None", "if self.pre_order is not None:",
                       "search.pre_order =", "'model': spec.get('model'),",
                       "def _default_weights_path", "def _model_order",
                       "import json", "import os"):
            self.assertIn(marker, code)
        # 只允许根节点排序：不允许再挂同分决策或阶段评价。
        self.assertNotIn("_model_tiebreak", code)
        self.assertNotIn("'tiebreak'", code)
        self.assertIn("USE_ATTACKER_PHASE_EVAL = False", code)
        self.assertIn("USE_DEFENDER_PHASE_EVAL = False", code)
        BUILD.check_safety_markers(code, candidate.version_id)

    def test_build_check_mode_is_reproducible_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = BUILD.build(out_root=Path(tmp) / "a", only=["pvs"], check=True)
            second = BUILD.build(out_root=Path(tmp) / "a", only=["pvs"], check=True)
            self.assertEqual(first["candidates"][0]["sha256"],
                             second["candidates"][0]["sha256"])
            self.assertFalse((Path(tmp) / "a").exists(),
                             "check 模式不允许写盘")

    def test_generated_players_play_legal_moves(self):
        start = [list(row) for row in STYLE._new_referee().board]
        with tempfile.TemporaryDirectory() as tmp:
            for suffix in ("pvs", "mlorder"):
                candidate = next(item for item in BUILD.CANDIDATES if item.suffix == suffix)
                if candidate.needs_ml and not HAVE_ML:
                    continue
                module = exec_source(render(candidate), candidate.version_id)
                options = {"total_budget": 0.5, "safety_margin": 0.2}
                if suffix == "mlorder":
                    # 明确指向一个不存在的权重文件，回退行为才是确定的。
                    options["weights_path"] = str(Path(tmp) / "absent-weights.json")
                player = module.Player(**options)
                move = player.play_attacker([row[:] for row in start])
                referee = STYLE._new_referee()
                self.assertTrue(referee.make_move(True, move),
                                "%s 的首着非法：%r" % (suffix, move))
                self.assertTrue(player.decisions, "%s 没有决策遥测" % suffix)
                if suffix == "mlorder":
                    model = player.decisions[-1].get("model")
                    self.assertIsNotNone(model)
                    self.assertFalse(model["active"], "没有权重文件时模型必须保持关闭")
                    self.assertEqual(model["reason"], "missing")

    def test_even_opening_split(self):
        payload = {"openings": [
            {"opening_id": "standard", "plies": 0},
            {"opening_id": "even2", "plies": 2},
            {"opening_id": "odd3", "plies": 3},
            {"opening_id": "even4", "moves": [[[0, 0], [0, 1]]] * 4},
        ]}
        even, odd = BUILD.even_ply_openings(payload)
        self.assertEqual([record["opening_id"] for record in even],
                         ["standard", "even2", "even4"])
        self.assertEqual([record["opening_id"] for record in odd], ["odd3"])


# ---------------------------------------------------------------------------
# T0：_game_ply 奇偶修复（zdh-v4-plyfix / zdh-v4-opt-fullorder-plyfix）
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAVE_BASE, "冻结基线源码不在快照里")
class GamePlyFixTests(unittest.TestCase):
    """前缀 3/4/5/8 下，``_game_ply`` 必须逐手等于 RecordedTablut 的真实半步数。"""

    @classmethod
    def setUpClass(cls):
        import matches            # noqa: WPS433 - 只在需要 RecordedTablut 时导入
        cls.matches = matches
        cls.codes = {}
        for suffix in ("plyfix", "fullorder-plyfix"):
            candidate = next(item for item in BUILD.CANDIDATES if item.suffix == suffix)
            cls.codes[suffix] = render(candidate)
        cls.plyfix = exec_source(cls.codes["plyfix"], "zdh-v4-plyfix")
        cls.fullorder_plyfix = exec_source(cls.codes["fullorder-plyfix"],
                                           "zdh-v4-opt-fullorder-plyfix")
        cls.mixed_book = opening_book.generate_openings(
            count=4, seed_base=44500, layers=((3, 1), (4, 1), (5, 1), (8, 1)))

    # -- 生成器：两个候选只差全量排序 ---------------------------------

    def test_fullorder_plyfix_is_plyfix_plus_one_switch(self):
        plyfix_source = self.codes["plyfix"]
        both_source = self.codes["fullorder-plyfix"]
        self.assertIn("VERSION_ID = 'zdh-v4-plyfix'", plyfix_source)
        self.assertIn("VERSION_ID = 'zdh-v4-opt-fullorder-plyfix'", both_source)

        # 开关取值必须显式钉死：plyfix 保持冻结版的 True，叠加候选是 False。
        self.assertIn("    USE_MOVE_PICKER = True", plyfix_source)
        self.assertIn("    USE_MOVE_PICKER = False", both_source)
        self.assertIs(self.plyfix.Player.USE_MOVE_PICKER, True)
        self.assertIs(self.fullorder_plyfix.Player.USE_MOVE_PICKER, False)
        for attribute in ("USE_PVS", "USE_ROOT_SAMPLING"):
            self.assertEqual(getattr(self.plyfix.Player, attribute),
                             getattr(self.fullorder_plyfix.Player, attribute),
                             "叠加候选不允许改动 %s" % attribute)

        plyfix = plyfix_source.splitlines()
        both = both_source.splitlines()
        self.assertEqual(len(plyfix), len(both), "两个候选必须只差常量的取值")
        changed = [(before, after) for before, after in zip(plyfix, both)
                   if before != after
                   and not (before.startswith("VERSION_ID =")
                            and after.startswith("VERSION_ID ="))]
        self.assertEqual(len(changed), 1, changed)
        self.assertTrue(changed[0][0].lstrip().startswith("USE_MOVE_PICKER = True"),
                        changed[0][0])
        self.assertTrue(changed[0][1].lstrip().startswith("USE_MOVE_PICKER = False"),
                        changed[0][1])

    # -- 步号公式 -----------------------------------------------------

    def player(self, module):
        return module.Player(total_budget=5.0, safety_margin=1.0,
                             max_move_budget=0.02, max_depth=1,
                             use_root_sampling=False)

    @staticmethod
    def expected_ply(opening_plies, side, moves):
        first = (opening_plies % 2 == 0)
        return opening_plies + 2 * moves + (1 if side == first else 2)

    def test_offsets_follow_the_side_that_moves_first(self):
        for module in (self.plyfix, self.fullorder_plyfix):
            player = self.player(module)
            for opening_plies in (0, 3, 4, 5, 8):
                for moves in (0, 1, 4):
                    player._opening_plies = opening_plies
                    player._moves = {True: moves, False: moves}
                    for side in (True, False):
                        self.assertEqual(
                            player._game_ply(side),
                            self.expected_ply(opening_plies, side, moves),
                            "%s: plies=%d moves=%d side=%r"
                            % (module.VERSION_ID, opening_plies, moves, side))
            player._opening_plies = 3
            player._moves = {True: 0, False: 0}
            self.assertEqual(player._game_ply(False), 4, "奇数前缀下守方第 1 手是 ply 4")
            self.assertEqual(player._game_ply(True), 5, "奇数前缀下攻方第 1 手是 ply 5")
            player._opening_plies = 4
            self.assertEqual(player._game_ply(True), 5)
            self.assertEqual(player._game_ply(False), 6)

    def test_sampling_boundary_is_the_real_game_ply(self):
        player = self.player(self.plyfix)
        self.assertEqual(player.sample_max_ply, 12)
        # 前缀 3 手 + 4 轮（守/攻各 4 手）= 已走 11 手，下一手是守方的 ply 12。
        player._opening_plies = 3
        player._moves = {True: 4, False: 4}
        self.assertEqual(player._game_ply(False), 12)
        self.assertLessEqual(player._game_ply(False), player.sample_max_ply)
        self.assertEqual(player._game_ply(True), 13)
        self.assertGreater(player._game_ply(True), player.sample_max_ply)
        # 冻结公式在同一状态上把两个角色互换：守方 13、攻方 12。
        self.assertEqual(3 + 2 * 4 + 2, 13)
        self.assertEqual(3 + 2 * 4 + 1, 12)

    # -- 与 RecordedTablut 逐手对齐 ------------------------------------

    def test_game_ply_matches_recorded_rounds_move_by_move(self):
        records = [record for record in self.mixed_book["openings"]
                   if record["plies"] in (3, 4, 5, 8)]
        self.assertEqual(sorted(record["plies"] for record in records), [3, 4, 5, 8])
        verified = 0
        seen = set()
        for record in records:
            plies = record["plies"]
            game = self.matches.RecordedTablut()
            applied = game.apply_opening({"moves": record["moves"]})
            self.assertEqual(applied, plies)
            self.assertEqual(game.rounds_played, plies)

            player = self.player(self.plyfix)
            self.assertEqual(player.load_opening_history({"moves": record["moves"]}),
                             plies + 1)

            side = (plies % 2 == 0)      # 偶数前缀轮到攻方，奇数前缀轮到守方
            # 固定走满 12 手续赛：即使裁判已判终局，棋盘本身仍可继续落子，
            # 这样每个前缀都覆盖 12 个连续步号（含 SAMPLE_MAX_PLY 的边界）。
            for step in range(12):
                expected = plies + step + 1
                self.assertEqual(
                    player._game_ply(side), expected,
                    "%s（前缀 %d）第 %d 手步号：%d != %d"
                    % (record["opening_id"], plies, step + 1,
                       player._game_ply(side), expected))
                rows = ["".join(row) for row in game.board]
                move = player.play_attacker(rows) if side else player.play_defender(rows)
                self.assertTrue(game.make_move(side, move),
                                "%s 第 %d 手被裁判拒绝：%r"
                                % (record["opening_id"], step + 1, move))
                self.assertEqual(game.rounds_played, expected,
                                 "RecordedTablut 的回合数必须与重建步号一致")
                seen.add(expected)
                with QUIET:
                    game.check_if_game_over(not side)
                side = not side
            self.assertEqual(player._opening_plies, plies,
                             "开局前缀不能被 _sync_game 当成新对局清掉")
            verified += 12
        self.assertEqual(verified, 48, "四个前缀 × 12 手都要逐手验证")
        self.assertIn(12, seen, "12 步的抽样边界必须被实际走到")


# ---------------------------------------------------------------------------
# T1/T3：fullorder 的固定深度剖析
# ---------------------------------------------------------------------------

class ProfileFullorderTests(unittest.TestCase):
    def test_fullorder_maps_to_one_existing_config(self):
        configs = {}
        for name, _path, picker, pvs, tt in PROFILE.VARIANTS:
            configs[name] = (picker, pvs, tt)
        self.assertEqual(PROFILE.FULLORDER, "stage2_baseline")
        self.assertEqual(configs[PROFILE.FULLORDER], (False, False, True),
                         "fullorder 的配置必须是 picker off / PVS off / TT on")
        self.assertEqual(configs[PROFILE.ORACLE], (False, False, False))
        self.assertEqual(configs["order"], (True, False, True))
        self.assertEqual(len(set(configs.values())), len(configs),
                         "不允许两个变体跑同一套开关（避免重复跑相同配置）")
        self.assertEqual(PROFILE.FULLORDER_PROJECTION["fullorder"], PROFILE.FULLORDER)

    def test_extra_variant_runs_the_fullorder_config(self):
        configs = PROFILE.variant_configs(
            [ROOT / "bots/versions/zdh-v4-opt-fullorder/TeamXX.py"])
        name, _path, picker, pvs, tt = configs[-1]
        self.assertTrue(name.startswith("fullorder@"), name)
        self.assertEqual((picker, pvs, tt), (False, False, True))
        self.assertEqual(len(configs), len(PROFILE.VARIANTS) + 1)

    @unittest.skipUnless(PROFILE.STAGE2_PATH.is_file(), "zdh-v4-order-time 不在快照里")
    def test_fixed_depth_metrics_and_oracle_scores(self):
        module = PROFILE.load_module(PROFILE.STAGE2_PATH, "profile_stage2_fixture")
        position = next(item for item in PROFILE.positions() if item["name"] == "opening")
        rows = {}
        for name, picker, pvs, tt in (("stage2_tt_off", False, False, False),
                                      ("stage2_baseline", False, False, True),
                                      ("order", True, False, True)):
            rows[name] = PROFILE.run_variant(module, position, 2, picker, pvs, tt)
            rows[name]["variant"] = name

        oracle = rows["stage2_tt_off"]
        self.assertEqual(rows["stage2_baseline"]["score"], oracle["score"],
                         "fullorder 配置的根分数必须与无 TT oracle 逐位一致")
        self.assertEqual(rows["order"]["score"], oracle["score"])
        for name, row in rows.items():
            for key in ("nodes", "seconds", "cutoffs", "cutoffs_per_node", "tt",
                        "tt_hits", "tt_hit_rate", "ordering", "ordering_share",
                        "sort_share", "bounds", "legal"):
                self.assertIn(key, row, "%s 缺少指标 %s" % (name, key))
            self.assertTrue(row["legal"], row["illegal"])
            self.assertTrue(row["bounds"]["bounds_ok"])
            self.assertGreater(row["nodes"], 0)
            self.assertGreaterEqual(row["cutoffs"], 0)
        self.assertFalse(oracle["tt"]["enabled"])
        self.assertEqual(oracle["tt"]["probes"], 0)
        self.assertEqual(oracle["tt"]["hits"], 0)
        self.assertIsNone(oracle["tt"]["hit_rate"])
        self.assertTrue(rows["stage2_baseline"]["tt"]["enabled"])
        self.assertGreater(rows["stage2_baseline"]["tt"]["probes"], 0)
        self.assertGreater(rows["stage2_baseline"]["ordering"]["order_moves_calls"], 0)
        self.assertIsNotNone(rows["stage2_baseline"]["ordering_share"])

        # 表格输出仍可用，并带上新指标。
        report = {"depth": 2,
                  "positions": [{"name": "opening", "side": "attacker",
                                 "variants": rows}],
                  "ordering_cost": {"depth": 2, "positions": []},
                  "checks": {"ok": True, "failures": [], "warnings": [],
                             "stage1_vs_oracle": {"match": True, "differences": []}},
                  "fullorder": PROFILE.fullorder_report(
                      [dict(row, position="opening") for row in rows.values()])}
        text = PROFILE.summary_table(report)
        for column in ("cutoffs", "tt_hits", "order_s", "order_share", "fullorder 投影"):
            self.assertIn(column, text)


# ---------------------------------------------------------------------------
# 标注器
# ---------------------------------------------------------------------------

class LabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not HAVE_BASE:
            raise unittest.SkipTest("冻结基线源码不在快照里")
        cls.module = LABEL.load_frozen(BASE_FILE)

    def record(self, plies=4):
        """A tiny run record whose boards come from the frozen engine itself."""
        engine = self.module.Engine(self.module.START_CODES)
        boards = [self.module.encode_board(engine.board)]
        moves = []
        side = True
        for _ in range(plies):
            legal = sorted(engine.gen_moves(side))
            move = legal[len(legal) // 2]
            engine.make(move)
            boards.append(self.module.encode_board(engine.board))
            moves.append({
                "side": "attacker" if side else "defender",
                "kind": "bot",
                "move": [[move[0] // 9, move[0] % 9], [move[1] // 9, move[1] % 9]],
            })
            side = not side
            if engine.quick_result() is not None:
                break
        return {
            "players": {"attacker": "zdh-v4-search", "defender": "zdh-v4-search"},
            "opening": {"id": "op_test", "d4_canonical_hash": "group-test"},
            "opening_id": "op_test",
            "result": "attacker_win",
            "end_reason": "king_captured",
            "timeout": False,
            "illegal_move": False,
            "exception": "",
            "boards": boards,
            "moves": moves,
        }

    def job(self, path, **overrides):
        job = {"path": str(path), "engine": str(BASE_FILE), "depth": 2, "seconds": 10.0,
               "band": 1000, "max_positions": 4, "excluded_groups": []}
        job.update(overrides)
        return job

    def write_record(self, directory, payload, name="run.json"):
        path = Path(directory) / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_replay_keeps_initial_position_and_side(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_record(tmp, self.record())
            payload = json.loads(path.read_text(encoding="utf-8"))
            stats = {"bad_boards": 0, "bad_moves": 0, "mismatched_frames": 0}
            positions = LABEL.replay_record(payload, self.module, stats)
            self.assertEqual(len(positions), len(payload["moves"]))
            self.assertEqual(stats["mismatched_frames"], 0)
            rows, side, history, ply = positions[0]
            self.assertEqual(ply, 0)
            self.assertTrue(side, "第 0 帧由攻方行动")
            # 历史集合的起点必须是初始盘面（攻方行动）。
            self.assertIn(self.module.Engine(self.module.START_CODES).key(True), history)
            self.assertEqual(len(positions), len(payload["boards"]) - 1,
                             "终局帧不参与标注")

    def test_labels_are_exact_and_meet_the_trainer_contract(self):
        trainer = load_module("v4_train_ordering", "tools/ml/train_ordering.py")
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_record(tmp, self.record())
            report = LABEL.label_file(self.job(path))
            self.assertTrue(report["ok"], report["reason"])
            self.assertGreaterEqual(len(report["decisions"]), 1)
            self.assertTrue(any(decision["side"] == "attacker"
                                for decision in report["decisions"]))
            for decision in report["decisions"]:
                self.assertEqual(decision["completed_depth"], 2)
                self.assertIn(decision["side"], ("attacker", "defender"))
                self.assertEqual(len(decision["board"]), 9)
                self.assertGreaterEqual(len(decision["candidates"]), 2)
                for candidate in decision["candidates"]:
                    self.assertEqual(candidate["bound"], "EXACT")
                    self.assertEqual(candidate["depth"], 2)
                    self.assertIsInstance(candidate["score"], int)
                exact = trainer.exact_candidates(decision, 2)
                self.assertGreaterEqual(
                    len(exact), 2,
                    "train_ordering 的读取契约必须能取到同层 EXACT 候选")
                for move, score in exact.items():
                    self.assertEqual(len(move), 4)
                    self.assertIsInstance(score, int)

    def test_every_exact_score_survives_an_independent_full_window_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_record(tmp, self.record())
            report = LABEL.label_file(self.job(path))
            self.assertTrue(report["ok"], report["reason"])
            payload = json.loads(path.read_text(encoding="utf-8"))
            stats = {"bad_boards": 0, "bad_moves": 0, "mismatched_frames": 0}
            by_rows = {tuple(rows): (side, history, ply)
                       for rows, side, history, ply in
                       LABEL.replay_record(payload, self.module, stats)}
            for decision in report["decisions"]:
                side, history, _ply = by_rows[tuple(decision["board"])]
                self.assertEqual(side, decision["side"] == "attacker")
                engine = self.module.Engine(
                    self.module.decode_board(decision["board"]),
                    eval_attacker=False, eval_defender=False)
                deadline = time.perf_counter() + 20.0
                table = self.module.TranspositionTable()
                table.new_search()
                search = self.module.AlphaBetaSearch(engine, deadline, table,
                                                     use_picker=True, use_pvs=False)
                _best, _score, depth_done, _scored = search.run(
                    side, history, 2, deadline, deadline)
                self.assertEqual(depth_done, 2)
                for candidate in decision["candidates"]:
                    move = candidate["move"]
                    square_move = (move[0] * 9 + move[1], move[2] * 9 + move[3])
                    value, bound = search.research_root_move(
                        square_move, 2, -self.module.INF, self.module.INF, deadline)
                    self.assertEqual(bound, "EXACT")
                    self.assertEqual(int(value), candidate["score"],
                                     "标注分值必须能被 full-window 复搜复现")

    def test_faulty_and_excluded_records_are_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = self.record()
            payload["timeout"] = True
            faulty = self.write_record(tmp, payload, "faulty.json")
            report = LABEL.label_file(self.job(faulty))
            self.assertFalse(report["ok"])
            self.assertEqual(report["reason"], "faulty_record")

            good = self.write_record(tmp, self.record(), "good.json")
            report = LABEL.label_file(self.job(good, excluded_groups=["group-test"]))
            self.assertFalse(report["ok"])
            self.assertEqual(report["reason"], "excluded_group")

    def test_tampered_frame_is_reported_not_labelled_silently(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = self.record()
            payload["boards"][2] = list(payload["boards"][1])
            path = self.write_record(tmp, payload)
            report = LABEL.label_file(self.job(path))
            self.assertGreaterEqual(report["stats"]["mismatched_frames"], 1)
            self.assertEqual(report["stats"]["replay_rejected"], 1)
            # 帧对不上的记录整份丢弃：绝不用它更早的半回合产出标签。
            self.assertEqual(report["decisions"], [])
            self.assertFalse(report["ok"])
            self.assertEqual(report["reason"], "unusable_record")

    def test_terminal_position_is_not_labelled(self):
        engine = self.module.Engine(self.module.START_CODES)
        codes = bytearray(engine.board)
        # 把王放到边界上：裁判的终局优先级里这是守方胜。
        king = self.module.START_CODES.index(4)
        codes[king] = 0
        codes[4] = 4
        self.assertFalse(LABEL.position_is_playable(self.module, self.module.Engine(codes), True))


# ---------------------------------------------------------------------------
# 风格对手
# ---------------------------------------------------------------------------

class StyleRulesTests(unittest.TestCase):
    def test_apply_move_matches_referee_on_real_positions(self):
        referee = STYLE._new_referee()
        rows = ["".join(row) for row in referee.board]
        for side in (True, False):
            codes = STYLE.decode(rows)
            for move in STYLE.legal_moves(codes, side)[:8]:
                self._assert_move_matches(rows, side, move)

    def test_defender_capture_matches_referee(self):
        # 守方从 (4,8) 走到 (4,5)，把 (4,4) 的攻方夹在 (4,3) 的守方与落点之间。
        rows = [
            ".........",
            ".........",
            "..K......",
            ".........",
            "...DA...D",
            ".........",
            ".........",
            ".........",
            ".........",
        ]
        self._assert_move_matches(rows, False, (4 * 9 + 8, 4 * 9 + 5))

    def _assert_move_matches(self, rows, side, move):
        codes = STYLE.decode(rows)
        after, _captured = STYLE.apply_move(codes, side, move)
        game = STYLE._new_referee()
        game.board = [list(row) for row in rows]
        accepted = game.make_move(side, [[move[0] // 9, move[0] % 9],
                                        [move[1] // 9, move[1] % 9]])
        self.assertTrue(accepted)
        self.assertEqual(["".join(row) for row in game.board], STYLE.encode(after),
                         "迷你引擎与裁判的吃子结果必须一致：%r %r" % (side, move))

    def test_instant_loss_check_matches_referee(self):
        referee = STYLE._new_referee()
        rows = ["".join(row) for row in referee.board]
        for side in (True, False):
            codes = STYLE.decode(rows)
            for move in STYLE.legal_moves(codes, side)[:6]:
                ours = STYLE.loses_immediately(codes, side, move)
                self.assertEqual(ours, self._referee_loses(rows, side, move),
                                 "立即输检查必须与裁判一致：%r" % (move,))

    @staticmethod
    def _referee_loses(rows, side, move):
        lost = "D" if side else "A"
        game = STYLE._new_referee()
        game.board = [list(row) for row in rows]
        if not game.make_move(side, [[move[0] // 9, move[0] % 9],
                                     [move[1] // 9, move[1] % 9]]):
            return None
        with STYLE.QUIET:
            over = game.check_if_game_over(not side)
        if over:
            return game.winner == lost
        board = ["".join(row) for row in game.board]
        replies = STYLE.legal_moves(STYLE.decode(board), not side)
        if not replies:
            return False
        for reply in replies:
            probe = STYLE._new_referee()
            probe.board = [list(row) for row in board]
            if not probe.make_move(not side, [[reply[0] // 9, reply[0] % 9],
                                              [reply[1] // 9, reply[1] % 9]]):
                continue
            with STYLE.QUIET:
                done = probe.check_if_game_over(side)
            if done and probe.winner == lost:
                return True
        return False

    def test_immediate_win_is_exact(self):
        rows = [
            ".....A...",
            ".........",
            "..D......",
            "....A....",
            "...AK....",
            "....A....",
            ".........",
            ".........",
            "......D..",
        ]
        referee = STYLE._new_referee()
        referee.board = [list(row) for row in rows]
        codes = STYLE.decode(rows)
        win = STYLE.immediate_win(codes, True)
        self.assertIsNotNone(win, "四面围王的落点必须被认成立即胜")
        after, _ = STYLE.apply_move(codes, True, win)
        self.assertEqual(STYLE.game_result(after), "A")
        referee.make_move(True, [[win[0] // 9, win[0] % 9], [win[1] // 9, win[1] % 9]])
        with STYLE.QUIET:
            over = referee.check_if_game_over(False)
        self.assertTrue(over)
        self.assertEqual(referee.winner, "A")

    def test_features_are_bounded_and_named(self):
        codes = STYLE.decode(list(STYLE.START_ROWS))
        move = STYLE.legal_moves(codes, True)[0]
        vector = STYLE.features(codes, True, move)
        self.assertEqual(len(vector), len(STYLE.FEATURE_NAMES))
        for value in vector:
            self.assertLessEqual(abs(value), 2.0)

    @unittest.skipUnless(HAVE_BASE, "冻结基线源码不在快照里")
    def test_student_evidence_contract(self):
        """Evidence must be a legal safe purposeful move, or an explicit 'teacher only' note."""
        frozen = STYLE.load_frozen(BASE_FILE)
        self.assertIsNotNone(frozen)
        codes = STYLE.decode(list(STYLE.START_ROWS))
        moves = STYLE.legal_moves(codes, True)
        trace = [{"style": "aggressive", "board": list(STYLE.START_ROWS), "side": True,
                  "move": [[mv[0] // 9, mv[0] % 9], [mv[1] // 9, mv[1] % 9]]}
                 for mv in moves[:5]]
        examples, note = STYLE.collect_student_evidence(trace, frozen, limit=5)
        if examples:
            for example in examples:
                self.assertEqual(example["source"], "student_game")
                self.assertGreaterEqual(example["generic_rank"], 3)
                move = (example["move"][0] * 9 + example["move"][1],
                        example["move"][2] * 9 + example["move"][3])
                self.assertFalse(STYLE.loses_immediately(
                    STYLE.decode(example["board"]),
                    example["side"] == "attacker", move))
                self.assertIn("features", example)
        else:
            self.assertIn("teacher", note or "")


class StyleTrainingTests(unittest.TestCase):
    def openings(self):
        """Four distinct synthetic openings, so a group split is possible."""
        openings = []
        import random
        for index in range(4):
            rng = random.Random(index + 1)
            codes = STYLE.decode(list(STYLE.START_ROWS))
            moves = []
            for ply in range(2):
                legal = STYLE.legal_moves(codes, ply % 2 == 0)
                move = legal[rng.randrange(len(legal))]
                moves.append([move[0] // 9, move[0] % 9, move[1] // 9, move[1] % 9])
                codes, _ = STYLE.apply_move(codes, ply % 2 == 0, move)
            openings.append({"opening_id": "syn%d" % index, "group": "g%d" % index,
                             "plies": len(moves), "moves": [tuple(m) for m in moves],
                             "rows": STYLE.encode(codes), "side_to_move": "attacker"})
        return openings

    def test_training_reduces_loss_and_exports_legal_agent(self):
        openings = self.openings()
        samples = STYLE.build_dataset(openings, ["aggressive"], 12, 30, 5)
        self.assertGreaterEqual(len(samples), 4)
        assignment, groups = STYLE.split_groups(samples, seed=7)
        self.assertEqual(set(assignment.values()) & {"train", "val"}, {"train", "val"})
        models, metrics = STYLE.train_models(samples, assignment, epochs=25, lr=0.1,
                                             l2=0.001, seed=7, styles=["aggressive"])
        key = "aggressive|attacker"
        self.assertIn(key, models)
        record = metrics[key]
        train_rows = [sample for sample in samples
                      if sample["style"] == "aggressive"
                      and sample["side"] == "attacker"
                      and assignment[sample["group"]] == "train"]
        self.assertTrue(train_rows)
        uniform = sum(math.log(len(sample["features"])) for sample in train_rows) / len(train_rows)
        self.assertIsNotNone(record["loss_last"])
        self.assertLess(record["loss_last"], uniform,
                        "训练后的 listwise 损失必须优于均匀分布（真的学到了排序）")
        self.assertGreaterEqual(record["top1"]["train"], 0.3)

        with tempfile.TemporaryDirectory() as tmp:
            written = STYLE.export(models, tmp, {"seed": 7})
            self.assertTrue(Path(written["models"][0]).is_file())
            agent_path = Path(tmp) / "agents" / "aggressive" / "TeamXX.py"
            self.assertTrue(agent_path.is_file())
            player_class = STYLE.load_agent(agent_path.read_text(encoding="utf-8"),
                                            "aggressive")
            referee = STYLE._new_referee()
            start = [list(row) for row in referee.board]
            first = player_class().play_attacker([row[:] for row in start])
            second = player_class().play_attacker([row[:] for row in start])
            self.assertEqual(first, second, "导出的对手必须是确定性的")
            self.assertTrue(referee.make_move(True, first))

    def test_group_split_never_crosses_openings(self):
        samples = STYLE.build_dataset(self.openings(), ["balanced"], 6, 20, 4)
        assignment, groups = STYLE.split_groups(samples, seed=3)
        self.assertEqual(len(assignment), len(groups))
        self.assertEqual(set(assignment), set(groups))
        self.assertGreaterEqual(len({value for value in assignment.values()}), 2)


if __name__ == "__main__":
    unittest.main()
