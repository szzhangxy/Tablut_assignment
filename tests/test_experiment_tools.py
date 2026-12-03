"""experiments/timer.py 与 experiments/analyze.py 的单元测试。

运行：

    py -3.12 -B -m unittest discover -s tests -p "test_experiment_tools.py" -v
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import analyze  # noqa: E402
import timer  # noqa: E402

HASH_A = "a" * 64
HASH_B = "b" * 64
HASHES = {"bot-a": HASH_A, "bot-b": HASH_B}

DEFAULT_MOVES = [
    {"side": "attacker", "kind": "bot", "move": [[0, 0], [0, 1]], "elapsed_seconds": 1.0}
]


def slot(attacker: str, defender: str, seed: int, opening_id: str | None = None) -> dict:
    item = {"attacker": attacker, "defender": defender, "seed": seed}
    if opening_id is not None:
        item["opening_id"] = opening_id
    return item


class FixtureCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "data"
        (self.root / "runs").mkdir(parents=True)
        (self.root / "batches").mkdir()

    def write_json(self, path: Path, payload) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def write_batch(self, batch_id: str, schedule: list[dict], **overrides) -> dict:
        payload = {
            "id": batch_id,
            "status": "completed",
            "completed_games": len(schedule),
            "total_games": len(schedule),
            "schedule": schedule,
            "version_hashes": dict(HASHES),
            "opening_id": "standard",
            "results": [],
        }
        payload.update(overrides)
        self.write_json(self.root / "batches" / f"{batch_id}.json", payload)
        return payload

    def write_run(
        self,
        run_id: str,
        batch_id: str | None,
        seed: int,
        attacker: str = "bot-a",
        defender: str = "bot-b",
        result: str = "attacker_win",
        **overrides,
    ) -> dict:
        moves = overrides.pop("moves", DEFAULT_MOVES)
        decisions = overrides.pop("decisions", [])
        if "end_reason" in overrides:
            end_reason = overrides.pop("end_reason")
        elif result == "draw":
            end_reason = "repeated_position"
        elif result == "error":
            end_reason = "exception"
        else:
            end_reason = "king_captured"
        payload = {
            "schema_version": 1,
            "experiment_id": run_id,
            "batch_id": batch_id,
            "date": "2026-12-03T12:00:00+08:00",
            "source": "observer",
            "seed": seed,
            "opening_id": "standard",
            "players": {"attacker": attacker, "defender": defender},
            "version_hashes": {
                "attacker": HASHES.get(attacker, HASH_A),
                "defender": HASHES.get(defender, HASH_B),
            },
            "result": result,
            "end_reason": end_reason,
            "attacker_elapsed_seconds": 10.0,
            "defender_elapsed_seconds": 20.0,
            "elapsed_wall_seconds": 31.0,
            "budget_seconds": 60.0,
            "plies": len(moves) if isinstance(moves, list) else 0,
            "timeout": False,
            "illegal_move": False,
            "exception": "",
            "moves": moves,
            "decisions": decisions,
        }
        payload.update(overrides)
        path = self.root / "runs" / f"{run_id}.json"
        self.write_json(path, payload)
        return payload

    def run_cli(self, module, args: list[str]) -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = module.main([*args, "--data-dir", str(self.root)])
        return code, out.getvalue(), err.getvalue()

    def analyze(self, *args: str) -> tuple[int, dict, str]:
        code, out, err = self.run_cli(analyze, [*args, "--format", "json"])
        return code, json.loads(out), err

    def timer(self, *args: str) -> tuple[int, dict, str]:
        code, out, err = self.run_cli(timer, [*args, "--format", "json"])
        return code, json.loads(out), err

    def group(self, report: dict, subset: str, side: str, version: str) -> dict | None:
        for item in report[subset]["groups"]:
            if item["side"] == side and item["version"] == version:
                return item
        return None


class TimerTests(FixtureCase):
    def test_moves_are_preferred_and_decisions_do_not_double_count(self) -> None:
        self.write_batch("batch-t1", [slot("bot-a", "bot-b", 42000)])
        moves = [
            {"side": "attacker", "kind": "bot", "move": [[0, 0], [0, 1]], "elapsed_seconds": 1.0},
            {"side": "defender", "kind": "bot", "move": [[8, 8], [8, 7]], "elapsed_seconds": 2.0},
            {"side": "attacker", "kind": "bot", "move": [[0, 1], [0, 2]], "elapsed_seconds": 3.0},
            {"side": "defender", "kind": "bot", "move": [[8, 7], [8, 6]], "elapsed_seconds": 4.0},
        ]
        decisions = [
            {"ply": 1, "side": "attacker", "elapsed_seconds": 1.0, "completed_depth": 3, "nodes": 100},
            {"ply": 2, "side": "defender", "elapsed_seconds": 2.0, "completed_depth": 4, "nodes": 200},
            {"ply": 3, "side": "attacker", "elapsed_seconds": 3.0, "completed_depth": 5, "nodes": 300},
            {"ply": 4, "side": "defender", "elapsed_seconds": 4.0, "completed_depth": 6, "nodes": 400},
        ]
        self.write_run(
            "batch-t1-00001",
            "batch-t1",
            42000,
            attacker_elapsed_seconds=4.0,
            defender_elapsed_seconds=6.0,
            moves=moves,
            decisions=decisions,
            plies=4,
        )

        code, report, _err = self.timer("batch-t1")
        self.assertEqual(code, 0)
        groups = {(item["side"], item["version"]): item for item in report["groups"]}
        attacker = groups[("attacker", "bot-a")]
        defender = groups[("defender", "bot-b")]
        self.assertEqual(attacker["step"]["n"], 2)
        self.assertAlmostEqual(attacker["step"]["mean"], 2.0)
        self.assertAlmostEqual(attacker["step"]["p50"], 2.0)
        self.assertAlmostEqual(attacker["step"]["p95"], 2.9)
        self.assertAlmostEqual(attacker["step"]["p99"], 2.98)
        self.assertAlmostEqual(attacker["step"]["max"], 3.0)
        self.assertEqual(attacker["game"]["n"], 1)
        self.assertAlmostEqual(attacker["game"]["mean"], 4.0)
        self.assertAlmostEqual(attacker["budget"]["remaining"]["mean"], 56.0)
        self.assertAlmostEqual(defender["budget"]["remaining"]["mean"], 54.0)
        self.assertEqual(attacker["telemetry"]["depth"]["n"], 2)
        self.assertAlmostEqual(attacker["telemetry"]["depth"]["mean"], 4.0)
        self.assertAlmostEqual(attacker["telemetry"]["nodes_per_second"], 100.0)
        self.assertEqual(report["slowest_steps"][0]["run_id"], "batch-t1-00001")
        self.assertEqual(report["slowest_steps"][0]["ply"], 4)
        self.assertEqual(report["slowest_steps"][0]["side"], "defender")
        self.assertAlmostEqual(report["slowest_steps"][0]["elapsed_seconds"], 4.0)

    def test_version_role_filters_and_input_level_reliability(self) -> None:
        self.write_run(
            "filter-a",
            None,
            700,
            "bot-a",
            "bot-b",
            "defender_win",
            end_reason="timeout",
            timeout=True,
            attacker_elapsed_seconds=3.0,
            defender_elapsed_seconds=4.0,
        )
        self.write_run(
            "filter-c",
            None,
            701,
            "bot-c",
            "bot-d",
            "defender_win",
            end_reason="illegal_move",
            illegal_move=True,
            attacker_elapsed_seconds=5.0,
            defender_elapsed_seconds=6.0,
        )

        code, report, _err = self.timer(
            str(self.root / "runs" / "filter-a.json"),
            str(self.root / "runs" / "filter-c.json"),
            "--version",
            "bot-a",
            "--role",
            "attacker",
        )
        self.assertEqual(code, 0)
        self.assertEqual(report["summary"]["runs_analyzed"], 2)
        self.assertEqual(report["summary"]["runs_selected"], 1)
        self.assertEqual(len(report["groups"]), 1)
        self.assertEqual(report["groups"][0]["side"], "attacker")
        self.assertEqual(report["groups"][0]["version"], "bot-a")
        self.assertTrue(all(step["version"] == "bot-a" for step in report["slowest_steps"]))
        reliability = report["reliability"]
        self.assertEqual(reliability["denominator"], 2)
        self.assertEqual(reliability["counts"]["timeout"], 1)
        self.assertEqual(reliability["counts"]["illegal_move"], 1)
        self.assertEqual(reliability["counts"]["exception"], 0)

        code, report, _err = self.timer(
            str(self.root / "runs" / "filter-a.json"),
            str(self.root / "runs" / "filter-c.json"),
            "--version",
            "no-such-version",
        )
        self.assertEqual(code, 1)
        self.assertEqual(report["filter"]["matched_runs"], 0)
        self.assertIn("filter_no_match", {item["code"] for item in report["warnings"]})

    def test_no_argument_discovers_batches(self) -> None:
        self.write_batch("batch-default", [slot("bot-a", "bot-b", 710)])
        self.write_run("batch-default-00001", "batch-default", 710)

        code, out, _err = self.run_cli(timer, ["--format", "json"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report["summary"]["runs_selected"], 1)
        self.assertEqual(len(report["groups"]), 2)

    def test_move_alignment_mismatch_is_reported(self) -> None:
        self.write_run(
            "mismatch",
            None,
            720,
            moves=[
                {"side": "attacker", "kind": "bot", "move": [[0, 0], [0, 1]], "elapsed_seconds": 1.0}
            ],
            decisions=[
                {
                    "ply": 1,
                    "side": "attacker",
                    "chosen_move": [0, 0, 0, 2],
                    "elapsed_seconds": 1.0,
                    "completed_depth": 1,
                    "nodes": 10,
                }
            ],
            plies=1,
        )
        code, report, _err = self.timer(str(self.root / "runs" / "mismatch.json"))
        self.assertEqual(code, 0)
        self.assertIn("move_alignment", {item["code"] for item in report["warnings"]})

    def test_output_refuses_to_overwrite_input_and_exports_csv(self) -> None:
        self.write_run("timer-export", None, 730)
        run_path = self.root / "runs" / "timer-export.json"
        before = run_path.read_text(encoding="utf-8")

        code, _out, err = self.run_cli(
            timer,
            [str(run_path), "--format", "json", "--output", str(run_path)],
        )
        self.assertEqual(code, 1)
        self.assertIn("拒绝覆盖", err)
        self.assertEqual(run_path.read_text(encoding="utf-8"), before)

        code, _out, err = self.run_cli(
            timer,
            [str(run_path), "--format", "json", "--export-csv", str(run_path)],
        )
        self.assertEqual(code, 1)
        self.assertIn("拒绝覆盖", err)
        self.assertEqual(run_path.read_text(encoding="utf-8"), before)

        csv_path = Path(self._tmp.name) / "timer.csv"
        code, _out, _err = self.run_cli(
            timer,
            [str(run_path), "--format", "json", "--export-csv", str(csv_path)],
        )
        self.assertEqual(code, 0)
        self.assertTrue(csv_path.is_file())
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]["run_id"], "timer-export")

    def test_markdown_has_human_readable_sections(self) -> None:
        self.write_batch("batch-md", [slot("bot-a", "bot-b", 42000)])
        self.write_run("batch-md-00001", "batch-md", 42000)
        code, out, _err = self.run_cli(timer, ["batch-md", "--format", "markdown"])
        self.assertEqual(code, 0)
        self.assertIn("分组计时", out)
        self.assertIn("最慢步", out)
        self.assertIn("计时假设", out)
        self.assertIn("数据质量", out)

    def test_legacy_decisions_and_missing_elapsed_are_reported(self) -> None:
        self.write_run(
            "legacy",
            None,
            42137,
            attacker_elapsed_seconds=1.2,
            defender_elapsed_seconds=2.0,
            moves=None,
            decisions=[
                {"ply": 1, "side": "attacker", "elapsed_seconds": 0.5, "completed_depth": 2, "nodes": 10},
                {"ply": 2, "side": "attacker", "elapsed_seconds": 0.7, "completed_depth": 3, "nodes": 20},
                {"ply": 1, "side": "defender", "elapsed_seconds": 2.0, "completed_depth": 1, "nodes": 5},
            ],
            plies=2,
        )
        self.write_run(
            "missing-time",
            None,
            42138,
            attacker_elapsed_seconds=None,
            defender_elapsed_seconds=None,
            moves=[
                {"side": "attacker", "kind": "bot", "move": [[0, 0], [0, 1]]},
                {"side": "defender", "kind": "bot", "move": [[8, 8], [8, 7]]},
            ],
            plies=2,
        )

        code, legacy_report, _err = self.timer(str(self.root / "runs" / "legacy.json"))
        self.assertEqual(code, 0)
        groups = {(item["side"], item["version"]): item for item in legacy_report["groups"]}
        legacy_attacker = groups[("attacker", "bot-a")]
        self.assertEqual(legacy_attacker["step"]["n"], 2)
        self.assertAlmostEqual(legacy_attacker["step"]["mean"], 0.6)
        self.assertAlmostEqual(legacy_attacker["game"]["mean"], 1.2)
        codes = {item["code"] for item in legacy_report["warnings"]}
        self.assertIn("legacy_decisions_only", codes)

        code, missing_report, _err = self.timer(str(self.root / "runs" / "missing-time.json"))
        self.assertEqual(code, 0)
        missing_groups = {(item["side"], item["version"]): item for item in missing_report["groups"]}
        missing_attacker = missing_groups[("attacker", "bot-a")]
        # 缺少耗时不能补成 0：逐步和整局样本都保持为 0 个，并单独记录缺失。
        self.assertEqual(missing_attacker["step"]["n"], 0)
        self.assertEqual(missing_attacker["game"]["n"], 0)
        self.assertEqual(missing_attacker["game"]["missing"], 1)
        self.assertNotIn("mean", missing_attacker["game"])
        missing_run = next(run for run in missing_report["runs"] if run["run_id"] == "missing-time")
        self.assertIsNone(missing_run["elapsed"]["attacker"])
        missing_codes = {item["code"] for item in missing_report["warnings"]}
        self.assertIn("missing_step_elapsed", missing_codes)
        self.assertIn("missing_game_elapsed", missing_codes)


class AnalyzeStatsTests(FixtureCase):
    def _four_game_batch(self) -> None:
        self.write_batch(
            "batch-stats",
            [
                slot("bot-a", "bot-b", 42000),
                slot("bot-b", "bot-a", 42000),
                slot("bot-a", "bot-b", 42001),
                slot("bot-b", "bot-a", 42001),
            ],
        )
        self.write_run(
            "batch-stats-00001",
            "batch-stats",
            42000,
            "bot-a",
            "bot-b",
            "attacker_win",
            attacker_elapsed_seconds=10.0,
            defender_elapsed_seconds=20.0,
        )
        self.write_run(
            "batch-stats-00002",
            "batch-stats",
            42000,
            "bot-b",
            "bot-a",
            "attacker_win",
            attacker_elapsed_seconds=8.0,
            defender_elapsed_seconds=12.0,
        )
        self.write_run(
            "batch-stats-00003",
            "batch-stats",
            42001,
            "bot-a",
            "bot-b",
            "draw",
            attacker_elapsed_seconds=14.0,
            defender_elapsed_seconds=16.0,
        )
        self.write_run(
            "batch-stats-00004",
            "batch-stats",
            42001,
            "bot-b",
            "bot-a",
            "defender_win",
            attacker_elapsed_seconds=18.0,
            defender_elapsed_seconds=10.0,
        )

    def test_official_groups_points_and_elapsed_stats(self) -> None:
        self._four_game_batch()
        code, report, _err = self.analyze("batch-stats")
        self.assertEqual(code, 0)
        self.assertFalse(report["strict_failed"])
        self.assertEqual(report["quality"]["official_games"], 4)
        self.assertEqual(report["quality"]["strength_games"], 4)

        a_attacker = self.group(report, "official", "attacker", "bot-a")
        a_defender = self.group(report, "official", "defender", "bot-a")
        b_attacker = self.group(report, "official", "attacker", "bot-b")
        self.assertEqual(a_attacker["games"], 2)
        self.assertEqual(a_attacker["wins"], 1)
        self.assertEqual(a_attacker["draws"], 1)
        self.assertEqual(a_attacker["losses"], 0)
        self.assertEqual(a_attacker["points"], 3)
        self.assertAlmostEqual(a_attacker["score_rate"], 0.75)
        self.assertAlmostEqual(a_attacker["elapsed"]["mean"], 12.0)
        self.assertAlmostEqual(a_attacker["elapsed"]["median"], 12.0)
        self.assertAlmostEqual(a_attacker["elapsed"]["p95"], 13.8)
        self.assertAlmostEqual(a_attacker["elapsed"]["max"], 14.0)
        self.assertEqual(a_defender["wins"], 1)
        self.assertEqual(a_defender["losses"], 1)
        self.assertAlmostEqual(a_defender["score_rate"], 0.5)
        self.assertAlmostEqual(a_defender["elapsed"]["mean"], 11.0)
        self.assertAlmostEqual(b_attacker["score_rate"], 0.5)

        side_attacker = next(item for item in report["official"]["by_side"] if item["side"] == "attacker")
        self.assertEqual(side_attacker["wins"], 2)
        self.assertEqual(side_attacker["draws"], 1)
        self.assertEqual(side_attacker["losses"], 1)

        pairing = report["pairing"]
        self.assertEqual(pairing["complete_pairs"], 2)
        self.assertEqual(pairing["matchups"][0]["official"]["pairs"], 2)
        self.assertAlmostEqual(pairing["matchups"][0]["official"]["a"]["score_rate"], 0.625)
        self.assertIsNotNone(pairing["matchups"][0]["official"]["difference_95"]["low"])

    def test_repeated_position_rate_is_formal_not_input_duplicate(self) -> None:
        self.write_batch(
            "batch-repeated",
            [
                slot("bot-a", "bot-b", 500),
                slot("bot-b", "bot-a", 500),
                slot("bot-a", "bot-b", 501),
                slot("bot-b", "bot-a", 501),
            ],
        )
        self.write_run("batch-repeated-00001", "batch-repeated", 500)
        self.write_run("batch-repeated-00002", "batch-repeated", 500, "bot-b", "bot-a", "draw")
        self.write_run("batch-repeated-00003", "batch-repeated", 501, "bot-a", "bot-b", "draw")
        self.write_run("batch-repeated-00004", "batch-repeated", 501, "bot-b", "bot-a")

        code, report, _err = self.analyze("batch-repeated")
        self.assertEqual(code, 0)
        rate = report["quality"]["rates"]["repeated_position"]
        self.assertEqual(rate["numerator"], 2)
        self.assertEqual(rate["denominator"], 4)
        self.assertAlmostEqual(rate["rate"], 0.5)
        self.assertEqual(report["quality"]["rates"]["duplicate"]["numerator"], 0)
        self.assertIsNotNone(report["quality"]["wilson_95"]["repeated_position_rate"])

        code, out, _err = self.run_cli(analyze, ["batch-repeated", "--format", "markdown"])
        self.assertEqual(code, 0)
        self.assertIn("重复局面率（正式对局）", out)

    def test_fault_loss_counts_officially_but_not_strength(self) -> None:
        self.write_batch(
            "batch-fault",
            [slot("bot-a", "bot-b", 42000), slot("bot-b", "bot-a", 42000)],
        )
        self.write_run(
            "batch-fault-00001",
            "batch-fault",
            42000,
            "bot-a",
            "bot-b",
            "defender_win",
            end_reason="timeout",
            timeout=True,
            attacker_elapsed_seconds=61.0,
            defender_elapsed_seconds=20.0,
        )
        self.write_run(
            "batch-fault-00002",
            "batch-fault",
            42000,
            "bot-b",
            "bot-a",
            "defender_win",
            attacker_elapsed_seconds=10.0,
            defender_elapsed_seconds=12.0,
        )

        code, report, _err = self.analyze("batch-fault")
        self.assertEqual(code, 0)
        self.assertEqual(report["quality"]["fault_games"], 1)
        self.assertEqual(report["quality"]["official_games"], 2)
        self.assertEqual(report["quality"]["strength_games"], 1)
        self.assertAlmostEqual(report["quality"]["rates"]["timeout"]["rate"], 0.5)
        self.assertIsNotNone(report["quality"]["wilson_95"]["fault_rate"])

        official_a_attack = self.group(report, "official", "attacker", "bot-a")
        self.assertEqual(official_a_attack["losses"], 1)
        self.assertAlmostEqual(official_a_attack["score_rate"], 0.0)
        official_a_defend = self.group(report, "official", "defender", "bot-a")
        self.assertEqual(official_a_defend["wins"], 1)
        self.assertIsNone(self.group(report, "strength", "attacker", "bot-a"))
        strength_a_defend = self.group(report, "strength", "defender", "bot-a")
        self.assertEqual(strength_a_defend["wins"], 1)
        self.assertIsNone(self.group(report, "strength", "defender", "bot-b"))

        fault_run = next(run for run in report["runs"] if run["run_id"] == "batch-fault-00001")
        self.assertTrue(fault_run["official"])
        self.assertFalse(fault_run["strength"])
        self.assertEqual(report["pairing"]["complete_pairs"], 1)
        self.assertEqual(report["pairing"]["strength_complete_pairs"], 0)
        self.assertEqual(report["pairing"]["matchups"][0]["strength"]["pairs"], 0)


class AnalyzeIntegrityTests(FixtureCase):
    def test_missing_and_bad_json_are_excluded_and_strict_fails(self) -> None:
        self.write_batch(
            "batch-broken",
            [
                slot("bot-a", "bot-b", 42000),
                slot("bot-b", "bot-a", 42000),
                slot("bot-a", "bot-b", 42001),
            ],
        )
        self.write_run("batch-broken-00001", "batch-broken", 42000, "bot-a", "bot-b")
        (self.root / "runs" / "batch-broken-00003.json").write_text("{bad json", encoding="utf-8")
        # 00002 故意缺失

        code, report, _err = self.analyze("batch-broken", "--check-only")
        self.assertEqual(code, 1)
        self.assertEqual(report["mode"], "check")
        self.assertEqual(report["quality"]["missing"], 1)
        self.assertEqual(report["quality"]["bad_json"], 1)
        codes = {item["code"] for item in report["issues"]}
        self.assertIn("missing_file", codes)
        self.assertIn("bad_json", codes)
        self.assertTrue(report["strict_failed"])

        code, report, _err = self.analyze("batch-broken")
        self.assertEqual(code, 0)
        self.assertTrue(report["strict_failed"])
        self.assertEqual(report["quality"]["official_games"], 1)

        code, _report, _err = self.analyze("batch-broken", "--strict")
        self.assertEqual(code, 1)

    def test_shared_prefix_batches_and_true_extra_run(self) -> None:
        self.write_batch("batch-zdh-v3-v1", [slot("bot-a", "bot-b", 600)])
        self.write_run("batch-zdh-v3-v1-00001", "batch-zdh-v3-v1", 600)
        self.write_batch("batch-zdh-v3-v1-rep", [slot("bot-a", "bot-b", 601)])
        self.write_run("batch-zdh-v3-v1-rep-00001", "batch-zdh-v3-v1-rep", 601)

        code, report, _err = self.analyze("batch-zdh-v3-v1")
        self.assertEqual(code, 0)
        self.assertFalse(report["strict_failed"])
        self.assertEqual(len(report["runs"]), 1)
        self.assertNotIn("unexpected_run", {item["code"] for item in report["issues"]})

        code, report, _err = self.analyze("batch-zdh-v3-v1-rep")
        self.assertEqual(code, 0)
        self.assertFalse(report["strict_failed"])

        self.write_run("batch-zdh-v3-v1-00002", "batch-zdh-v3-v1", 602)
        code, report, _err = self.analyze("batch-zdh-v3-v1", "--check-only")
        self.assertEqual(code, 1)
        self.assertTrue(report["strict_failed"])
        self.assertIn("unexpected_run", {item["code"] for item in report["issues"]})

    def test_external_batch_json_uses_data_dir_for_runs(self) -> None:
        payload = {
            "id": "external-batch",
            "status": "completed",
            "completed_games": 1,
            "total_games": 1,
            "schedule": [slot("bot-a", "bot-b", 610)],
            "version_hashes": dict(HASHES),
            "opening_id": "standard",
            "results": [],
        }
        batch_path = Path(self._tmp.name) / "external-batch.json"
        self.write_json(batch_path, payload)
        self.write_run("external-batch-00001", "external-batch", 610)

        code, report, _err = self.analyze(str(batch_path))
        self.assertEqual(code, 0)
        self.assertEqual(report["quality"]["official_games"], 1)
        self.assertEqual(len(report["runs"]), 1)

    def test_scheduled_missing_declared_hash_excluded_but_direct_is_descriptive(self) -> None:
        self.write_batch("batch-nohash", [slot("bot-a", "bot-b", 620)])
        self.write_run("batch-nohash-00001", "batch-nohash", 620, version_hashes={})
        code, report, _err = self.analyze("batch-nohash", "--check-only")
        self.assertEqual(code, 1)
        self.assertEqual(report["quality"]["official_games"], 0)
        self.assertEqual(report["quality"]["strength_games"], 0)
        self.assertIn("missing_hash", {item["code"] for item in report["issues"]})

        self.write_run("direct-nohash", None, 621, version_hashes={})
        code, report, _err = self.analyze(str(self.root / "runs" / "direct-nohash.json"))
        self.assertEqual(code, 0)
        self.assertEqual(report["quality"]["official_games"], 1)
        self.assertFalse(report["strict_failed"])
        self.assertTrue(report["runs"][0]["official"])

    def test_scheduled_summary_only_excluded_but_direct_is_descriptive(self) -> None:
        self.write_batch("batch-summary", [slot("bot-a", "bot-b", 630)])
        self.write_run(
            "batch-summary-00001",
            "batch-summary",
            630,
            moves=None,
            decisions=[],
            plies=None,
        )
        code, report, _err = self.analyze("batch-summary", "--check-only")
        self.assertEqual(code, 1)
        self.assertEqual(report["quality"]["official_games"], 0)
        self.assertIn("summary_only", {item["code"] for item in report["issues"]})

        self.write_run(
            "direct-summary",
            None,
            631,
            moves=None,
            decisions=[],
            plies=None,
        )
        code, report, _err = self.analyze(str(self.root / "runs" / "direct-summary.json"))
        self.assertEqual(code, 0)
        self.assertEqual(report["quality"]["official_games"], 1)
        self.assertFalse(report["strict_failed"])
        self.assertIn("summary_only_run", {item["code"] for item in report["runs"][0]["issues"]})

    def test_nonstandard_opening_requires_schedule_match_but_direct_is_allowed(self) -> None:
        self.write_batch("batch-opening", [slot("bot-a", "bot-b", 640)], opening_id=None)
        self.write_run(
            "batch-opening-00001",
            "batch-opening",
            640,
            opening_id="alt-opening",
        )
        code, report, _err = self.analyze("batch-opening", "--check-only")
        self.assertEqual(code, 1)
        self.assertEqual(report["quality"]["official_games"], 0)
        self.assertIn(
            "schedule_opening_mismatch",
            report["runs"][0]["exclusion_reasons"],
        )

        self.write_run(
            "direct-opening",
            None,
            641,
            opening_id="alt-opening",
        )
        code, report, _err = self.analyze(str(self.root / "runs" / "direct-opening.json"))
        self.assertEqual(code, 0)
        self.assertEqual(report["quality"]["official_games"], 1)
        self.assertFalse(report["strict_failed"])

    def test_output_refuses_to_overwrite_input_batch_or_run(self) -> None:
        self.write_batch("batch-overwrite", [slot("bot-a", "bot-b", 650)])
        self.write_run("batch-overwrite-00001", "batch-overwrite", 650)
        run_path = self.root / "runs" / "batch-overwrite-00001.json"
        batch_path = self.root / "batches" / "batch-overwrite.json"
        run_before = run_path.read_text(encoding="utf-8")
        batch_before = batch_path.read_text(encoding="utf-8")

        code, _out, err = self.run_cli(
            analyze,
            ["batch-overwrite", "--format", "json", "--output", str(run_path)],
        )
        self.assertEqual(code, 1)
        self.assertIn("拒绝覆盖", err)
        self.assertEqual(run_path.read_text(encoding="utf-8"), run_before)

        code, _out, err = self.run_cli(
            analyze,
            ["batch-overwrite", "--format", "json", "--export-csv", str(batch_path)],
        )
        self.assertEqual(code, 1)
        self.assertIn("拒绝覆盖", err)
        self.assertEqual(batch_path.read_text(encoding="utf-8"), batch_before)

    def test_truncated_run_is_excluded_from_both_scores(self) -> None:
        self.write_batch("batch-truncated", [slot("bot-a", "bot-b", 42000)])
        self.write_run("batch-truncated-00001", "batch-truncated", 42000, moves=[], plies=3)

        code, report, _err = self.analyze("batch-truncated", "--check-only")
        self.assertEqual(code, 1)
        self.assertEqual(report["quality"]["official_games"], 0)
        self.assertEqual(report["quality"]["truncated"], 1)
        self.assertIn("truncated", report["runs"][0]["exclusion_reasons"])

    def test_worker_timeout_is_not_counted_as_bot_timeout(self) -> None:
        self.write_batch(
            "batch-worker",
            [slot("bot-a", "bot-b", 42000), slot("bot-b", "bot-a", 42000)],
        )
        self.write_run(
            "batch-worker-00001",
            "batch-worker",
            42000,
            "bot-a",
            "bot-b",
            "error",
            end_reason="worker_timeout",
            timeout=True,
        )
        self.write_run(
            "batch-worker-00002",
            "batch-worker",
            42000,
            "bot-b",
            "bot-a",
            "defender_win",
        )

        code, report, _err = self.analyze("batch-worker", "--check-only")
        self.assertEqual(code, 1)
        self.assertEqual(report["quality"]["official_games"], 1)
        self.assertEqual(report["quality"]["worker_failures"], 1)
        self.assertEqual(report["quality"]["rates"]["timeout"]["numerator"], 0)
        self.assertEqual(report["quality"]["rates"]["timeout"]["denominator"], 1)

        code, timer_report, _err = self.timer("batch-worker")
        self.assertEqual(code, 0)
        self.assertEqual(timer_report["summary"]["timeouts"], 0)
        self.assertEqual(timer_report["reliability"]["denominator"], 1)
        self.assertEqual(timer_report["reliability"]["counts"]["timeout"], 0)
        self.assertEqual(len(timer_report["runs"]), 1)
        codes = {item["code"] for item in timer_report["warnings"]}
        self.assertIn("worker_run_skipped", codes)

    def test_hash_mismatch_excludes_from_both_scores(self) -> None:
        self.write_batch("batch-hash", [slot("bot-a", "bot-b", 42000)])
        self.write_run(
            "batch-hash-00001",
            "batch-hash",
            42000,
            "bot-a",
            "bot-b",
            version_hashes={"attacker": HASH_B, "defender": HASH_B},
        )

        code, report, _err = self.analyze("batch-hash", "--check-only")
        self.assertEqual(code, 1)
        self.assertEqual(report["quality"]["official_games"], 0)
        self.assertEqual(report["quality"]["hash_mismatches"], 1)
        run = report["runs"][0]
        self.assertFalse(run["official"])
        self.assertIn("hash_mismatch", run["exclusion_reasons"])

    def test_duplicate_seed_across_batches_is_not_independent(self) -> None:
        for batch_id, result_a, result_b in (
            ("batch-pair-1", "attacker_win", "defender_win"),
            ("batch-pair-2", "defender_win", "attacker_win"),
        ):
            self.write_batch(
                batch_id,
                [slot("bot-a", "bot-b", 100), slot("bot-b", "bot-a", 100)],
            )
            self.write_run(
                f"{batch_id}-00001",
                batch_id,
                100,
                "bot-a",
                "bot-b",
                result_a,
            )
            self.write_run(
                f"{batch_id}-00002",
                batch_id,
                100,
                "bot-b",
                "bot-a",
                result_b,
            )
        self.write_batch(
            "batch-pair-3",
            [slot("bot-a", "bot-b", 101), slot("bot-b", "bot-a", 101)],
        )
        self.write_run("batch-pair-3-00001", "batch-pair-3", 101, "bot-a", "bot-b", "draw")
        self.write_run("batch-pair-3-00002", "batch-pair-3", 101, "bot-b", "bot-a", "draw")

        code, report, _err = self.analyze("batch-pair-1", "batch-pair-2", "batch-pair-3")
        self.assertEqual(code, 0)
        self.assertTrue(report["strict_failed"])
        self.assertEqual(report["quality"]["duplicates"], 2)
        self.assertEqual(report["quality"]["official_games"], 4)
        self.assertAlmostEqual(report["quality"]["rates"]["duplicate"]["rate"], 2 / 6)
        self.assertEqual(report["pairing"]["complete_pairs"], 2)
        matchup = report["pairing"]["matchups"][0]["official"]
        self.assertEqual(matchup["pairs"], 2)
        self.assertEqual(matchup["seeds"], [100, 101])
        self.assertAlmostEqual(matchup["a"]["score_rate"], 0.75)
        self.assertIsNotNone(matchup["difference_95"]["low"])
        self.assertEqual(matchup["difference_95"]["seed"], 0)

    def test_incomplete_pair_returns_readable_analysis(self) -> None:
        self.write_batch("batch-unpaired", [slot("bot-a", "bot-b", 200)])
        self.write_run("batch-unpaired-00001", "batch-unpaired", 200, "bot-a", "bot-b")

        code, report, _err = self.analyze("batch-unpaired")
        self.assertEqual(code, 0)
        self.assertEqual(report["pairing"]["complete_pairs"], 0)
        self.assertEqual(report["pairing"]["unpaired_games"], 1)
        self.assertEqual(report["pairing"]["matchups"], [])
        self.assertTrue(any("没有完整换边配对" in item for item in report["pairing"]["warnings"]))
        self.assertTrue(any("没有完整换边配对" in item for item in report["caveats"]))

    def test_check_only_export_and_markdown(self) -> None:
        self.write_batch("batch-export", [slot("bot-a", "bot-b", 300)])
        self.write_run("batch-export-00001", "batch-export", 300, "bot-a", "bot-b")
        csv_path = Path(self._tmp.name) / "export.csv"

        code, out, _err = self.run_cli(
            analyze,
            ["batch-export", "--check-only", "--format", "json", "--export-csv", str(csv_path)],
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["mode"], "check")
        self.assertTrue(csv_path.is_file())
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]["run_id"], "batch-export-00001")
        self.assertEqual(rows[0]["official"], "True")

        code, out, _err = self.run_cli(analyze, ["batch-export", "--format", "markdown"])
        self.assertEqual(code, 0)
        self.assertIn("官方成绩", out)
        self.assertIn("棋力子集", out)
        self.assertIn("换边配对与 bootstrap", out)
        self.assertIn("数据质量与分母", out)

    def test_direct_run_without_batch_is_supported(self) -> None:
        self.write_run(
            "B-04",
            None,
            42137,
            opening_id=None,
        )
        path = self.root / "runs" / "B-04.json"

        code, report, _err = self.analyze(str(path))
        self.assertEqual(code, 0)
        self.assertEqual(report["quality"]["official_games"], 1)
        self.assertFalse(report["strict_failed"])
        self.assertEqual(report["batches"], [])
        self.assertEqual(report["runs"][0]["run_id"], "B-04")

        code, report, _err = self.timer(str(path))
        self.assertEqual(code, 0)
        self.assertEqual(len(report["groups"]), 2)

    def test_cli_rejects_bad_arguments(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as context:
                analyze.main([])
        self.assertEqual(context.exception.code, 2)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as context:
                timer.main(["--role", "invalid"])
        self.assertEqual(context.exception.code, 2)
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = timer.main(["--data-dir", str(self.root)])
        self.assertEqual(code, 1)
        self.assertIn("没有 JSON", err.getvalue())

    def test_nonexistent_target_reports_error_without_polluting_json(self) -> None:
        code, report, err = self.analyze("does-not-exist")
        self.assertEqual(code, 1)
        self.assertEqual(report["quality"]["runs_found"], 0)
        self.assertIn("input_not_found", {item["code"] for item in report["issues"]})
        self.assertIn("input_not_found", err)


class StatisticsTests(unittest.TestCase):
    def test_percentile_uses_linear_interpolation(self) -> None:
        self.assertAlmostEqual(analyze.percentile([1, 2, 3, 4], 95), 3.85)
        self.assertAlmostEqual(analyze.percentile([1, 2], 99), 1.99)
        self.assertEqual(analyze.percentile([], 95), None)
        self.assertEqual(analyze.percentile([7], 95), 7.0)

    def test_wilson_interval_is_a_binomial_interval(self) -> None:
        interval = analyze.wilson_interval(5, 10)
        self.assertAlmostEqual(interval["low"], 0.2366, places=3)
        self.assertAlmostEqual(interval["high"], 0.7634, places=3)
        self.assertIsNone(analyze.wilson_interval(0, 0))

    def test_bootstrap_is_reproducible_and_degenerate_safe(self) -> None:
        first = analyze.bootstrap_mean([1, 0, 1, 0], seed=7, resamples=500)
        second = analyze.bootstrap_mean([1, 0, 1, 0], seed=7, resamples=500)
        self.assertEqual(first, second)
        self.assertLessEqual(first["low"], first["mean"])
        self.assertGreaterEqual(first["high"], first["mean"])
        degenerate = analyze.bootstrap_mean([1, 1, 1], seed=7, resamples=100)
        self.assertAlmostEqual(degenerate["low"], 1.0)
        self.assertAlmostEqual(degenerate["high"], 1.0)


if __name__ == "__main__":
    unittest.main()
