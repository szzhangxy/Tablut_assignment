"""T2.1 / T2.2 评测工具的针对性测试（Python 3.12 标准库，unittest）。

只测"错了会静默骗人"的地方，**不跑 108 局重放**（那是 Codex 的验收命令）：

* 侧名映射：权重键是 ``style|attacker`` / ``style|defender``，布尔 ``side`` 必须经
  ``side_name`` 转换（否则会拼出 ``aggressive|True``）；
* D4 去重：``(棋盘, 实际着)`` 联合最小元；**稳定子群**（标准起始局面）下也必须归一；
* 主表去重与逐手附表：同一键只取首条观测，附表保留逐手次数；
* 在线预测的时序与回退：预测只读该方历史、冷启动/低置信完全回退 generic、
  实际着只在预测之后更新后验、每方独立、窄局面不更新；
* 偏锋着判定：名次、战术特征为正、精确安全检查三条同时成立；
* 案例复盘：``prefix_moves`` / ``board`` / ``move`` 同一套原始坐标，真的一步步重放；
* 突变：真实导出 Player + 课程裁判，攻守轮换与 ply 20 切换、分母只数有突变后走法的局；
* 输入契约与抽样记账。

运行::

    py -3.12 -B -m unittest discover -s tests -p "test_v4_style_prediction.py" -v
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
for _entry in (str(ROOT), str(ROOT / "required_files"), str(ROOT / "experiments"),
               str(ROOT / "tools" / "ml")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)


def load_module(name, relative_path):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TOOL = load_module("v4_eval_style_prediction", "tools/ml/eval_style_prediction.py")
MODELS_DIR = ROOT / "data" / "v4-optimization" / "style" / "models"
HELD_OUT = ROOT / "data" / "v4-optimization" / "style-held-out.json"

# 一个真实对局里出现过的中盘局面（只用于几何/去重测试，不依赖裁判）。
BOARD = [
    "....A....",
    ".D..A....",
    ".........",
    "A..A.A..A",
    "AAD.KDDAA",
    "A..AD...A",
    "....D....",
    "....A....",
    "....AA...",
]

MOVE = (4, 2, 4, 3)          # 公开的 4 元组形式
MOVE_SQUARES = TOOL.squares_of(MOVE)   # 内部方块对形式


def fake_models():
    """三分量玩具模型：aggressive 偏爱 cap，conservative 偏爱 blocks_lane。"""
    models = {}
    width = len(TOOL.STYLE.FEATURE_NAMES)
    for style in TOOL.STYLE.STYLES:
        for side in TOOL.STYLE.SIDES:
            weights = [0.0] * width
            if style == "aggressive":
                weights[1] = 1.0     # cap
            elif style == "conservative":
                weights[9] = 1.0     # blocks_lane
            models["%s|%s" % (style, side)] = {
                "style": style, "side": side, "weights": weights, "bias": 0.0}
    return models


def scenario():
    """三个候选：cap 着、blocks_lane 着、以及一个全零的普通着。"""
    cap = [0.0] * len(TOOL.STYLE.FEATURE_NAMES)
    cap[1] = 1.0
    lane = [0.0] * len(TOOL.STYLE.FEATURE_NAMES)
    lane[9] = 1.0
    plain = [0.0] * len(TOOL.STYLE.FEATURE_NAMES)
    moves = [(0, 3, 1, 3), (0, 5, 1, 5), (2, 2, 2, 3)]
    vectors = {moves[0]: cap, moves[1]: lane, moves[2]: plain}
    ranks = {moves[0]: 0, moves[1]: 1, moves[2]: 2}
    return moves, vectors, ranks


def flat(move):
    """``(from_sq, to_sq)`` -> ``[sr, sc, tr, tc]``。"""
    return [move[0] // 9, move[0] % 9, move[1] // 9, move[1] % 9]


# ---------------------------------------------------------------
# 侧名映射（回归：aggressive|True 的 KeyError）
# ---------------------------------------------------------------

class SideKeyTests(unittest.TestCase):
    def test_side_name_maps_booleans_to_weight_keys(self):
        self.assertEqual(TOOL.side_name(True), "attacker")
        self.assertEqual(TOOL.side_name(False), "defender")

    def test_model_score_accepts_boolean_side(self):
        models = fake_models()
        vector = [0.0] * len(TOOL.STYLE.FEATURE_NAMES)
        vector[1] = 1.0
        for side in (True, False):
            self.assertAlmostEqual(TOOL.model_score(models, "aggressive", side, vector), 1.0)
            self.assertAlmostEqual(TOOL.model_score(models, "conservative", side, vector), 0.0)


# ---------------------------------------------------------------
# D4 去重口径
# ---------------------------------------------------------------

class D4DedupTests(unittest.TestCase):
    def test_joint_canonical_is_stable_under_every_transform(self):
        base = TOOL.d4_canonical_case(BOARD, MOVE_SQUARES)
        for index in range(len(TOOL.D4_TRANSFORMS)):
            rotated = TOOL.transform_rows(BOARD, index)
            rotated_move = TOOL.transform_square_pair(MOVE_SQUARES, index)
            self.assertEqual(TOOL.d4_canonical_case(rotated, rotated_move), base,
                             "同一 (棋盘, 实际着) 对必须归一到同一个代表元")

    def test_stable_subgroup_board_still_dedups_the_move(self):
        """标准起始局面在 8 个变换下相同：只按棋盘取最小会让去重失效。"""
        board = list(TOOL.STYLE.START_ROWS)
        move = TOOL.squares_of((0, 3, 1, 3))
        keys = set()
        for index in range(len(TOOL.D4_TRANSFORMS)):
            rotated = TOOL.transform_rows(board, index)
            rotated_move = TOOL.transform_square_pair(move, index)
            keys.add(TOOL.case_key(rotated, True, rotated_move))
        self.assertEqual(len(keys), 1,
                         "稳定子群下必须靠 (board, move) 联合最小元去重")

    def test_case_key_separates_side_and_actual_move(self):
        base = TOOL.case_key(BOARD, True, MOVE_SQUARES)
        self.assertNotEqual(TOOL.case_key(BOARD, False, MOVE_SQUARES), base,
                            "行动方必须进键")
        self.assertNotEqual(TOOL.case_key(BOARD, True, TOOL.squares_of((4, 2, 4, 5))),
                            base, "实际着必须进键")

    def test_move_transform_stays_on_the_same_piece(self):
        for index in range(len(TOOL.D4_TRANSFORMS)):
            rotated = TOOL.transform_rows(BOARD, index)
            sr, sc, tr, tc = TOOL.transform_move(MOVE, index)
            self.assertEqual(rotated[sr][sc], BOARD[4][2],
                             "同一变换必须把起点映到同一枚棋子")
            self.assertEqual(rotated[tr][tc], BOARD[4][3])


# ---------------------------------------------------------------
# 主表去重 + 逐手附表
# ---------------------------------------------------------------

class DedupeTests(unittest.TestCase):
    def test_primary_table_keeps_the_first_occurrence_only(self):
        collectors = TOOL.new_collectors()
        ranks = {"generic": 2, "inferred_style": 1, "oracle_style": 1}
        key = ("board", True, (0, 1, 0, 2))
        self.assertTrue(TOOL.register_decision(
            collectors, ranks, key, "aggressive", "attacker", False))
        self.assertFalse(TOOL.register_decision(
            collectors, ranks, key, "aggressive", "attacker", False))
        self.assertEqual(collectors["stats"]["generic"]["decisions"], 1)
        self.assertEqual(collectors["raw_stats"]["generic"]["decisions"], 2,
                         "逐手附表必须保留两次")
        self.assertEqual(collectors["duplicate_decisions"], 1)
        self.assertEqual(collectors["by_style"]["aggressive"]["generic"]["decisions"], 1)
        self.assertEqual(collectors["raw_by_style"]["aggressive"]["generic"]["decisions"], 2)

        # 同一键但另一条在线历史（名次不同）也不会覆盖主表。
        other = {"generic": 5, "inferred_style": 5, "oracle_style": 5}
        TOOL.register_decision(collectors, other, key, "aggressive", "attacker", False)
        self.assertEqual(collectors["stats"]["generic"]["rank_sum"], 2)
        self.assertEqual(collectors["raw_stats"]["generic"]["rank_sum"], 9)

    def test_offside_counts_follow_the_same_key(self):
        collectors = TOOL.new_collectors()
        ranks = {"generic": 6, "inferred_style": 2, "oracle_style": 1}
        key = ("board", True, (0, 1, 0, 2))
        case = {"opening_id": "x"}
        self.assertTrue(TOOL.register_decision(
            collectors, ranks, key, "balanced", "attacker", True, case))
        self.assertFalse(TOOL.register_decision(
            collectors, ranks, key, "balanced", "attacker", True, case))
        self.assertEqual(collectors["offside_occurrences"], 2)
        self.assertEqual(collectors["offside_duplicates"], 1)
        self.assertEqual(len(collectors["offside"]), 1)


# ---------------------------------------------------------------
# 在线预测：时序、回退、隔离
# ---------------------------------------------------------------

class PredictorTests(unittest.TestCase):
    def setUp(self):
        self.models = fake_models()
        self.moves, self.vectors, self.ranks = scenario()

    def test_cold_start_falls_back_to_generic_completely(self):
        predictor = TOOL.Predictor(self.models, min_legal=2)
        result = predictor.predict(True, self.moves, self.ranks, self.vectors,
                                   "aggressive")
        self.assertIsNone(result["active_style"])
        self.assertEqual(result["fallback_reason"], "cold_start")
        self.assertEqual(result["inferred_source"], "generic_fallback")
        self.assertEqual(result["orders"]["inferred_style"],
                         result["orders"]["generic"],
                         "回退时必须与 generic 完全一致，而不是近似")
        self.assertEqual(result["orders"]["generic"], self.moves)

    def test_predict_does_not_mutate_the_posterior(self):
        predictor = TOOL.Predictor(self.models, min_legal=2)
        before = predictor.snapshot(True)
        predictor.predict(True, self.moves, self.ranks, self.vectors, "aggressive")
        self.assertEqual(predictor.snapshot(True), before, "预测不得更新后验")
        self.assertTrue(predictor.observe(self.moves, self.vectors, self.moves[0], True))
        self.assertEqual(predictor.state[True]["observations"], 1)
        self.assertNotEqual(predictor.snapshot(True)["posterior"], before["posterior"],
                            "实际着被看到之后才允许更新后验")

    def test_predictions_are_isolated_per_side(self):
        predictor = TOOL.Predictor(self.models, min_legal=2)
        for _ in range(4):
            predictor.observe(self.moves, self.vectors, self.moves[0], True)
        other = predictor.predict(False, self.moves, self.ranks, self.vectors, "balanced")
        self.assertEqual(other["fallback_reason"], "cold_start",
                         "另一方的后验必须仍然是冷的")
        self.assertEqual(predictor.state[False]["observations"], 0)
        mine = predictor.predict(True, self.moves, self.ranks, self.vectors, "aggressive")
        self.assertEqual(mine["active_style"], "aggressive")
        self.assertIsNone(mine["fallback_reason"])
        self.assertEqual(mine["orders"]["inferred_style"][0], self.moves[0],
                         "置信后必须用推断风格的排序")

    def test_low_confidence_and_min_obs_thresholds(self):
        low = {"balanced": 0.40, "aggressive": 0.35, "conservative": 0.25}
        self.assertEqual(TOOL.active_style(low, 10), (None, "low_confidence"))
        high = {"balanced": 0.70, "aggressive": 0.20, "conservative": 0.10}
        self.assertEqual(TOOL.active_style(high, 4), ("balanced", None))
        self.assertEqual(TOOL.active_style(high, 3), (None, "cold_start"),
                         "观测数不足时即使置信度很高也要算冷启动")

    def test_narrow_positions_do_not_update_the_posterior(self):
        predictor = TOOL.Predictor(self.models)          # min_legal = 8
        before = predictor.snapshot(True)
        self.assertFalse(predictor.observe(self.moves, self.vectors, self.moves[0], True))
        self.assertEqual(predictor.state[True]["observations"], 1)
        self.assertEqual(predictor.state[True]["updates"], 0)
        self.assertEqual(predictor.snapshot(True)["posterior"], before["posterior"])

    def test_posterior_stays_normalised(self):
        predictor = TOOL.Predictor(self.models, min_legal=2)
        for _ in range(6):
            predictor.observe(self.moves, self.vectors, self.moves[0], True)
        posterior = predictor.state[True]["posterior"]
        self.assertAlmostEqual(sum(posterior.values()), 1.0, places=9)
        self.assertGreater(posterior["aggressive"], posterior["conservative"])


# ---------------------------------------------------------------
# 偏锋着口径
# ---------------------------------------------------------------

class OffsideTests(unittest.TestCase):
    def test_tactical_purpose_requires_strictly_positive_features(self):
        vector = [0.0] * len(TOOL.STYLE.FEATURE_NAMES)
        self.assertEqual(TOOL.tactical_purpose(vector), [])
        vector[1] = 0.5
        self.assertEqual(TOOL.tactical_purpose(vector), ["cap"])
        vector[3] = -0.5
        self.assertEqual(TOOL.tactical_purpose(vector), ["cap"],
                         "负的 escape_gain 不算战术目的")
        vector[0] = 1.0
        vector[9] = 0.25
        self.assertEqual(TOOL.tactical_purpose(vector),
                         ["win_now", "cap", "blocks_lane"])

    def test_offside_label_matches_the_plan_rule(self):
        self.assertTrue(TOOL.offside_label(4, ["cap"], True))
        self.assertFalse(TOOL.offside_label(3, ["cap"], True), "通用名次 3 不算偏锋")
        self.assertFalse(TOOL.offside_label(4, [], True), "没有战术目的不算")
        self.assertFalse(TOOL.offside_label(4, ["cap"], False), "会立即输的不算")

    def test_rank_of_is_one_based(self):
        self.assertEqual(TOOL.rank_of("b", ["a", "b", "c"]), 2)
        self.assertEqual(TOOL.rank_of("z", ["a", "b"]), 3)


# ---------------------------------------------------------------
# 案例复盘：board / move / prefix 必须同一套坐标
# ---------------------------------------------------------------

class ReplayCaseTests(unittest.TestCase):
    def build_case(self, plies=2):
        codes = TOOL.STYLE.decode(TOOL.STYLE.START_ROWS)
        prefix = []
        for _ in range(plies):
            side = len(prefix) % 2 == 0
            move = TOOL.STYLE.legal_moves(codes, side)[0]
            prefix.append(flat(move))
            codes, _captured = TOOL.STYLE.apply_move(codes, side, move)
        side = len(prefix) % 2 == 0
        actual = flat(TOOL.STYLE.legal_moves(codes, side)[0])
        return {"prefix_moves": prefix, "board": TOOL.STYLE.encode(codes),
                "move": actual, "side": "attacker" if side else "defender"}

    def test_consistent_case_replays(self):
        case = self.build_case()
        ok, problem = TOOL.replay_case(case)
        self.assertTrue(ok, problem)

    def test_transformed_board_without_prefix_is_rejected(self):
        """旧实现把 board 变换了却保留原 prefix——这种案例必须复盘失败。"""
        case = self.build_case()
        broken = dict(case, board=TOOL.transform_rows(case["board"], 1))
        ok, problem = TOOL.replay_case(broken)
        self.assertFalse(ok)
        self.assertIn("棋盘", problem or "")

    def test_wrong_side_or_move_is_rejected(self):
        case = self.build_case()
        wrong_side = dict(case, side="defender" if case["side"] == "attacker"
                          else "attacker")
        self.assertFalse(TOOL.replay_case(wrong_side)[0])
        wrong_move = dict(case, move=[0, 0, 0, 1])
        self.assertFalse(TOOL.replay_case(wrong_move)[0])


# ---------------------------------------------------------------
# 突变恢复：分母与 6 步率
# ---------------------------------------------------------------

class MutationDenominatorTests(unittest.TestCase):
    def records(self):
        return [
            {"opening_id": "a", "role": "attacker",
             "post_switch_moves": 5, "first_recovery_step": 2},
            {"opening_id": "b", "role": "attacker",
             "post_switch_moves": 5, "first_recovery_step": 7},
            {"opening_id": "c", "role": "defender",
             "post_switch_moves": 3, "first_recovery_step": None},
            {"opening_id": "d", "role": "defender",
             "post_switch_moves": 0, "first_recovery_step": None},
        ]

    def test_denominator_excludes_games_without_post_switch_moves(self):
        summary = TOOL.mutation_summary(self.records(), threshold=6)
        self.assertEqual(summary["games"], 4)
        self.assertEqual(summary["denominator"]["games_with_post_switch_moves"], 3)
        self.assertEqual(summary["denominator"]["no_post_switch_moves"], 1)
        self.assertEqual(summary["recovered"], 2)
        self.assertEqual(summary["unrecovered"], 1)
        self.assertEqual(summary["recovered_within_threshold"], 1)
        self.assertAlmostEqual(summary["six_step_rate"], round(1 / 3, 4))
        self.assertEqual(summary["first_recovery_steps"]["values"], [2, 7])
        self.assertAlmostEqual(summary["first_recovery_steps"]["mean"], 4.5)
        self.assertEqual(summary["by_role"]["attacker"]["denominator"], 2)
        self.assertEqual(summary["by_role"]["defender"]["denominator"], 1)

    def test_unrecovered_is_a_failure_for_the_six_step_rate(self):
        records = [dict(record) for record in self.records()
                   if record["post_switch_moves"] > 0]
        for record, step in zip(records, (5, 6, None)):
            record["first_recovery_step"] = step
        summary = TOOL.mutation_summary(records, threshold=6)
        self.assertAlmostEqual(summary["six_step_rate"], round(2 / 3, 4))
        self.assertEqual(summary["unrecovered"], 1)
        self.assertEqual(summary["first_recovery_steps"]["values"], [5, 6])

    def test_empty_input_is_safe(self):
        summary = TOOL.mutation_summary([])
        self.assertEqual(summary["games"], 0)
        self.assertIsNone(summary["six_step_rate"])
        self.assertEqual(summary["by_role"]["attacker"]["games"], 0)


# ---------------------------------------------------------------
# 突变对局：真实导出 Player + 课程裁判
# ---------------------------------------------------------------

@unittest.skipUnless(MODELS_DIR.is_dir(), "权重目录不在快照里")
class MutationRefereeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models, _meta = TOOL.load_models(MODELS_DIR)
        cls.classes = {style: TOOL.STYLE.load_agent(
            TOOL.STYLE.render_agent(style, cls.models), style)
            for style in TOOL.STYLE.STYLES}
        cls.opening = {"opening_id": "synthetic", "plies": 0, "moves": [],
                       "rows": list(TOOL.STYLE.START_ROWS), "side_to_move": "attacker"}

    def test_game_alternates_sides_and_switches_at_the_switch_ply(self):
        record = TOOL.simulate_mutation_game(self.models, self.classes,
                                             self.opening, True, 8, 4)
        self.assertNotIn("error", record, record.get("error"))
        self.assertEqual(record["role"], "attacker")
        self.assertIn(record["end"], {"referee", "max_plies", "draw_no_move"})
        events = record["events"]
        self.assertTrue(events, "合成方至少要走一手")
        self.assertTrue(all(event["move_number"] % 2 == 1 for event in events),
                        "攻方事件必须是奇数手：轮换没写对会在这里暴露")
        self.assertEqual(events[0]["style"], "conservative")
        after = [event for event in events if event["move_number"] >= 4]
        self.assertTrue(after, "第 4 手起必须有合成方事件")
        self.assertTrue(all(event["style"] == "aggressive" for event in after))
        self.assertGreaterEqual(record["plies"], events[-1]["move_number"])
        self.assertEqual(record["post_switch_moves"], len(after))


# ---------------------------------------------------------------
# 输入契约与抽样记账
# ---------------------------------------------------------------

class InputContractTests(unittest.TestCase):
    def test_real_models_satisfy_the_feature_contract(self):
        if not MODELS_DIR.is_dir():
            self.skipTest("权重目录不在快照里")
        models, meta = TOOL.load_models(MODELS_DIR)
        self.assertEqual(len(models), len(TOOL.STYLE.STYLES) * len(TOOL.STYLE.SIDES))
        for key, model in models.items():
            self.assertEqual(len(model["weights"]), len(TOOL.STYLE.FEATURE_NAMES))
            self.assertTrue(meta[key]["sha256"])

    def test_models_with_wrong_feature_names_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = {}
            for style in TOOL.STYLE.STYLES:
                for side in TOOL.STYLE.SIDES:
                    payload = {"schema": 1,
                               "feature_names": list(TOOL.STYLE.FEATURE_NAMES),
                               "style": style, "side": side,
                               "weights": [0.0] * len(TOOL.STYLE.FEATURE_NAMES),
                               "bias": 0.0}
                    (Path(tmp) / ("%s-%s.json" % (style, side))).write_text(
                        json.dumps(payload), encoding="utf-8")
            TOOL.load_models(tmp)                    # 契约正确时通过
            payload["feature_names"] = ["not", "the", "same"]
            (Path(tmp) / "balanced-attacker.json").write_text(
                json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                TOOL.load_models(tmp)

    @unittest.skipUnless(HELD_OUT.is_file(), "留出摘要不在快照里")
    def test_cli_reports_bad_models_with_exit_code_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["--models", str(Path(tmp) / "missing"),
                    "--out", str(Path(tmp) / "out.json")]
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    TOOL.main(argv)
            self.assertEqual(caught.exception.code, 2)


class BookkeepingTests(unittest.TestCase):
    def test_select_indices_stride_and_full(self):
        indices, stride = TOOL.select_indices(108, 24)
        self.assertEqual(len(indices), 24)
        self.assertEqual(stride, 4)
        self.assertEqual(indices[0], 0)
        full, stride_full = TOOL.select_indices(108, 0)
        self.assertEqual(len(full), 108)
        self.assertEqual(stride_full, 1)
        capped, _stride = TOOL.select_indices(10, 99)
        self.assertEqual(len(capped), 10, "抽样数超过总数时按全量处理")

    def test_outcome_comparison_is_strict(self):
        expected = {"result": "draw", "end_reason": "draw", "plies": 37}
        self.assertEqual(TOOL.check_outcome(expected, dict(expected)), [])
        wrong = dict(expected, plies=36)
        self.assertTrue(any("plies" in problem
                            for problem in TOOL.check_outcome(expected, wrong)))
        faulty = {"result": "defender_win", "end_reason": "illegal_move", "plies": 1}
        problems = TOOL.check_outcome(expected, faulty)
        self.assertTrue(any("异常" in problem or "非法" in problem for problem in problems))


if __name__ == "__main__":
    unittest.main()
