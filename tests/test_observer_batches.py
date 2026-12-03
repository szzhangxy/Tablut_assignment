"""Concurrency, ordering and recovery tests for the observer batch scheduler.

Nothing here runs a real game: every worker is replaced by a stand-in for
``subprocess.run`` that records overlap and writes a minimal run record.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OBSERVER_DIR = PROJECT_ROOT / "tools" / "observer"
for _entry in (str(OBSERVER_DIR), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import server  # noqa: E402  (path set up above)


def run_payload(run_id: str, command) -> dict:
    """Minimal on-disk run record; mirrors the fields read_summary consumes."""
    return {
        "experiment_id": run_id,
        "date": "2026-01-01T00:00:00+08:00",
        "source": "observer",
        "batch_id": command[7],
        "seed": int(command[6]),
        "players": {"attacker": command[4], "defender": command[5]},
        "result": "draw",
        "end_reason": "no_legal_moves",
        "attacker_elapsed_seconds": 0.25,
        "defender_elapsed_seconds": 0.25,
        "plies": 4,
        "decisions": [],
    }


def summary_record(run_id: str, batch_id: str, seed: int) -> dict:
    """A persisted results entry, in the shape read_summary returns."""
    return {
        "id": run_id, "date": "2026-01-01T00:00:00+08:00", "source": "observer",
        "result": "draw", "end_reason": "no_legal_moves",
        "attacker": "bot-a", "defender": "bot-b",
        "attacker_elapsed_seconds": 0.2, "defender_elapsed_seconds": 0.2,
        "plies": 4, "timeout": False, "illegal_move": False,
        "batch_id": batch_id, "seed": seed, "exception": False, "decision_count": 0,
    }


class WorkerProbe:
    """Stand-in for ``subprocess.run`` that records overlap and writes run records."""

    def __init__(self, runs_dir, delay_by_index=None, fail_index=None, gate=None,
                 barrier=None, on_start=None):
        self.runs_dir = Path(runs_dir)
        self.delay_by_index = dict(delay_by_index or {})
        self.fail_index = dict(fail_index or {})
        self.gate = gate
        self.barrier = barrier
        self.on_start = on_start
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.started: list[str] = []
        self.finished: list[str] = []

    def __call__(self, command, **kwargs):
        run_id = command[8]
        index = int(run_id.rsplit("-", 1)[1])
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.started.append(run_id)
        if self.on_start:
            self.on_start(run_id)
        try:
            if self.barrier is not None:
                self.barrier.wait(timeout=5)
            if self.gate is not None:
                self.gate.wait(timeout=15)
            if index in self.fail_index:
                raise server.subprocess.CalledProcessError(1, command, stderr=self.fail_index[index])
            delay = self.delay_by_index.get(index, 0)
            if delay:
                time.sleep(delay)
            (self.runs_dir / f"{run_id}.json").write_text(
                json.dumps(run_payload(run_id, command)), encoding="utf-8")
            with self.lock:
                self.finished.append(run_id)
        finally:
            with self.lock:
                self.active -= 1


class WorkerCountTests(unittest.TestCase):
    def test_auto_count_reserves_a_core_and_stops_at_the_limit(self):
        expected = {1: 1, 2: 2, 3: 2, 4: 3, 8: 7, 12: 8, 64: 8}
        for cpus, count in expected.items():
            with mock.patch("os.cpu_count", return_value=cpus):
                self.assertEqual(server.auto_worker_count(), count, f"cpu_count={cpus}")

    def test_missing_or_auto_uses_the_automatic_count(self):
        with mock.patch("os.cpu_count", return_value=6):
            auto = server.auto_worker_count()
            self.assertEqual(auto, 5)
            for value in (None, "auto", "AUTO", " Auto "):
                plan = server.normalize_workers(value)
                self.assertEqual(plan["requested"], "auto")
                self.assertTrue(plan["auto"])
                self.assertEqual(plan["effective"], auto)

    def test_invalid_worker_values_are_rejected(self):
        for value in (0, -1, 9, 100, True, False, 2.5, "two", "", [], {}):
            with self.assertRaises(ValueError, msg=f"value={value!r}"):
                server.normalize_workers(value)

    def test_explicit_worker_values_are_kept(self):
        for value in (1, 2, 4, 8):
            plan = server.normalize_workers(value)
            self.assertEqual(plan["requested"], value)
            self.assertEqual(plan["effective"], value)
            self.assertFalse(plan["auto"])

    def test_stored_plan_never_exceeds_requested_or_the_limit(self):
        with mock.patch("os.cpu_count", return_value=4):
            plan = server.batch_workers({"workers": {"requested": 4, "effective": 6}})
            self.assertEqual(plan["effective"], 4)
            plan = server.batch_workers({"workers": {"requested": "auto", "effective": 99}})
            self.assertEqual(plan["requested"], "auto")
            self.assertEqual(plan["effective"], server.MAX_BATCH_WORKERS)
            plan = server.batch_workers({"workers": {"requested": 12, "effective": 12}})
            self.assertTrue(plan["auto"])
            self.assertEqual(plan["requested"], "auto")
            self.assertEqual(plan["effective"], server.MAX_BATCH_WORKERS)
            plan = server.batch_workers({})
            self.assertEqual(plan["requested"], "auto")
            self.assertEqual(plan["effective"], server.auto_worker_count())


class BatchRequestTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(
            server, "resolve_version",
            lambda version_id: {"id": version_id, "sha256": f"sha-{version_id}"})
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def payload(**overrides):
        data = {"attacker": "bot-a", "defender": "bot-b", "games_per_pair": 1, "seed": 11}
        data.update(overrides)
        return data

    def test_workers_are_persisted_as_requested_and_effective(self):
        with mock.patch("os.cpu_count", return_value=8):
            task = server.build_batch_task(self.payload(workers="auto"))
            self.assertEqual(task["total_games"], 2)
            self.assertEqual(task["workers"]["requested"], "auto")
            self.assertEqual(task["workers"]["effective"], 2)  # capped by the 2 scheduled games
            task = server.build_batch_task(self.payload(workers=4))
            self.assertEqual(task["workers"]["requested"], 4)
            self.assertEqual(task["workers"]["effective"], 2)
            task = server.build_batch_task(self.payload(workers=1))
            self.assertEqual(task["workers"]["requested"], 1)
            self.assertEqual(task["workers"]["effective"], 1)

    def test_invalid_workers_payload_is_rejected(self):
        for value in (0, 9, -1, "three", 1.5, True):
            with self.assertRaises(ValueError, msg=f"workers={value!r}"):
                server.build_batch_task(self.payload(workers=value))

    def test_single_live_game_stays_serial(self):
        task = server.build_batch_task(
            self.payload(games_per_pair=1, swap_roles=False, watch_live=True, workers=8))
        self.assertTrue(task["watch_live"])
        self.assertEqual(task["total_games"], 1)
        self.assertEqual(task["workers"]["requested"], 8)
        self.assertEqual(task["workers"]["effective"], 1)

    def test_created_task_keeps_the_existing_schema(self):
        task = server.build_batch_task(self.payload(workers=2))
        for key in ("id", "created_at", "schedule", "version_hashes", "completed_games",
                    "total_games", "results", "watch_live", "workers"):
            self.assertIn(key, task)
        self.assertTrue(task["id"].startswith("batch-"))
        self.assertEqual(task["completed_games"], 0)
        self.assertEqual(task["results"], [])
        self.assertEqual(len(task["schedule"]), 2)

    def test_pool_schedule_and_worker_plan(self):
        task = server.build_batch_task(
            self.payload(pool=["bot-a", "bot-b", "bot-c"], games_per_pair=2, workers="auto"))
        self.assertEqual(task["total_games"], 3 * 2 * 2)
        self.assertLessEqual(task["workers"]["effective"], server.MAX_BATCH_WORKERS)


class SchedulerTestCase(unittest.TestCase):
    batch_id = "batch-test0001"

    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        base = Path(self.tempdir.name)
        self.runs = base / "runs"
        self.batches = base / "batches"
        self.runs.mkdir()
        self.batches.mkdir()
        self.tasks: dict[str, dict] = {}
        self.index_exports: list = []
        for patcher in self.patchers(base):
            patcher.start()
        self.addCleanup(self.cleanup)

    def patchers(self, base):
        return [
            mock.patch.object(server, "RUNS_DIR", self.runs),
            mock.patch.object(server, "BATCHES_DIR", self.batches),
            mock.patch.object(server, "PROJECT_ROOT", base),
            mock.patch.object(server, "TASKS", self.tasks),
            mock.patch.object(server, "resolve_version", self.resolve_version),
            mock.patch.object(server, "export_observation_index",
                              lambda path: self.index_exports.append(path)),
        ]

    def cleanup(self):
        mock.patch.stopall()
        self.tempdir.cleanup()

    @staticmethod
    def resolve_version(version_id):
        return {"id": version_id, "sha256": f"sha-{version_id}", "path": f"{version_id}/TeamXX.py"}

    def make_task(self, games, workers="auto", watch_live=False):
        schedule = [{"attacker": "bot-a", "defender": "bot-b", "seed": 700 + offset}
                    for offset in range(games)]
        task = {
            "id": self.batch_id,
            "created_at": "2026-01-01T00:00:00+08:00",
            "schedule": schedule,
            "version_hashes": {"bot-a": "sha-bot-a", "bot-b": "sha-bot-b"},
            "completed_games": 0,
            "total_games": len(schedule),
            "results": [],
            "results_by_run": {},
            "watch_live": watch_live,
            "workers": server.normalize_workers(workers),
        }
        self.tasks[self.batch_id] = task
        return task

    def run_id(self, index: int) -> str:
        return f"{self.batch_id}-{index:05}"

    def saved(self) -> dict:
        path = self.batches / f"{self.batch_id}.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def execute(self, task, probe):
        with mock.patch.object(server.subprocess, "run", probe):
            server.execute_batch(task["id"])

    def test_two_workers_play_games_at_the_same_time(self):
        task = self.make_task(2, workers=2)
        probe = WorkerProbe(self.runs, barrier=threading.Barrier(2, timeout=5))
        self.execute(task, probe)
        self.assertEqual(probe.max_active, 2, "both games must be in flight together")
        self.assertEqual(sorted(probe.started), [self.run_id(1), self.run_id(2)])
        self.assertEqual(task["status"], "completed")
        self.assertEqual([item["id"] for item in task["results"]], [self.run_id(1), self.run_id(2)])

    def test_active_workers_never_exceed_the_effective_count(self):
        task = self.make_task(8, workers=2)
        probe = WorkerProbe(self.runs, delay_by_index={index: 0.03 for index in range(1, 9)})
        self.execute(task, probe)
        self.assertEqual(task["status"], "completed")
        self.assertEqual(len(task["results"]), 8)
        self.assertEqual(probe.max_active, 2)
        self.assertLessEqual(probe.max_active, task["workers"]["effective"])

    def test_effective_workers_are_capped_by_the_batch_size(self):
        task = self.make_task(3, workers=8)
        probe = WorkerProbe(self.runs, delay_by_index={index: 0.03 for index in range(1, 4)})
        self.execute(task, probe)
        self.assertLessEqual(probe.max_active, 3)
        self.assertLessEqual(probe.max_active, task["workers"]["effective"])

    def test_out_of_order_completion_keeps_schedule_order(self):
        task = self.make_task(2, workers=2)
        probe = WorkerProbe(self.runs, delay_by_index={1: 0.4, 2: 0.01})
        self.execute(task, probe)
        self.assertEqual(probe.finished, [self.run_id(2), self.run_id(1)],
                         "the second scheduled game must finish first for this test to mean anything")
        self.assertEqual([item["id"] for item in task["results"]], [self.run_id(1), self.run_id(2)])
        self.assertEqual(task["completed_games"], 2)
        saved = self.saved()
        self.assertEqual([item["id"] for item in saved["results"]], [self.run_id(1), self.run_id(2)])
        self.assertEqual(saved["completed_games"], 2)
        self.assertEqual(set(saved["results_by_run"]), {self.run_id(1), self.run_id(2)})

    def test_cancel_stops_new_workers_and_marks_the_batch_cancelled(self):
        task = self.make_task(5, workers=1)
        gate = threading.Event()
        started = threading.Event()
        probe = WorkerProbe(self.runs, gate=gate, on_start=lambda run_id: started.set())
        with mock.patch.object(server.subprocess, "run", probe):
            runner = threading.Thread(target=server.execute_batch, args=(task["id"],))
            runner.start()
            self.assertTrue(started.wait(5), "the first worker never started")
            with server.LOCK:
                task["cancel_requested"] = True
            gate.set()
            runner.join(timeout=30)
        self.assertFalse(runner.is_alive())
        self.assertEqual(len(probe.started), 1, "no worker may be created after the cancel")
        self.assertEqual(task["status"], "cancelled")
        self.assertEqual(task["completed_games"], 1)
        self.assertEqual([item["id"] for item in task["results"]], [self.run_id(1)])
        self.assertNotIn("cancel_requested", task)
        self.assertEqual(self.saved()["status"], "cancelled")
        for index in range(2, 6):
            self.assertFalse((self.runs / f"{self.run_id(index)}.json").exists())

    def test_a_failed_worker_records_its_own_error_and_the_batch_continues(self):
        task = self.make_task(3, workers=2)
        probe = WorkerProbe(self.runs, fail_index={2: "worker exploded"})
        self.execute(task, probe)
        self.assertEqual(task["status"], "completed")
        by_id = {item["id"]: item for item in task["results"]}
        self.assertEqual(len(by_id), 3)
        self.assertEqual(by_id[self.run_id(2)]["end_reason"], "worker_error")
        self.assertEqual(by_id[self.run_id(2)]["result"], "error")
        self.assertEqual(by_id[self.run_id(1)]["result"], "draw")
        self.assertEqual(by_id[self.run_id(3)]["result"], "draw")
        payload = json.loads((self.runs / f"{self.run_id(2)}.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["experiment_id"], self.run_id(2))
        self.assertEqual(payload["end_reason"], "worker_error")
        self.assertIn("worker exploded", payload["exception"])

    def test_resume_runs_only_slots_without_a_record(self):
        task = self.make_task(3, workers=2)
        for index in (1, 3):
            command = [sys.executable, "-B", "server.py", "--worker", "bot-a", "bot-b",
                       str(700 + index), task["id"], self.run_id(index)]
            (self.runs / f"{self.run_id(index)}.json").write_text(
                json.dumps(run_payload(self.run_id(index), command)), encoding="utf-8")
        task["status"] = "cancelled"
        probe = WorkerProbe(self.runs)
        self.execute(task, probe)
        self.assertEqual(probe.started, [self.run_id(2)])
        self.assertEqual([item["id"] for item in task["results"]],
                         [self.run_id(1), self.run_id(2), self.run_id(3)])
        self.assertEqual(task["status"], "completed")

    def test_legacy_results_are_migrated_by_run_id_not_by_count(self):
        task = self.make_task(3, workers=2)
        task.pop("results_by_run", None)
        task["results"] = [summary_record(self.run_id(3), task["id"], 702)]
        command = [sys.executable, "-B", "server.py", "--worker", "bot-a", "bot-b",
                   str(task["schedule"][2]["seed"]), task["id"], self.run_id(3)]
        (self.runs / f"{self.run_id(3)}.json").write_text(
            json.dumps(run_payload(self.run_id(3), command)), encoding="utf-8")
        probe = WorkerProbe(self.runs)
        self.execute(task, probe)
        self.assertEqual(sorted(probe.started), [self.run_id(1), self.run_id(2)],
                         "a legacy list holding slot 3 must not be read as 'slots 1..1 are done'")
        self.assertEqual([item["id"] for item in task["results"]],
                         [self.run_id(1), self.run_id(2), self.run_id(3)])
        self.assertEqual(task["completed_games"], 3)
        self.assertEqual(task["status"], "completed")

    def test_legacy_batch_without_a_worker_field_falls_back_to_auto(self):
        task = self.make_task(4)
        task.pop("workers")
        with mock.patch("os.cpu_count", return_value=4):
            self.assertEqual(server.batch_workers(task)["effective"], 3)
            self.execute(task, WorkerProbe(self.runs))
        saved = self.saved()
        self.assertEqual(saved["workers"]["requested"], "auto")
        self.assertTrue(saved["workers"]["auto"])
        self.assertEqual(saved["workers"]["effective"], 3)
        self.assertEqual(saved["workers"]["limit"], server.MAX_BATCH_WORKERS)
        self.assertEqual(task["status"], "completed")

    def test_changed_bot_hash_blocks_the_batch_before_any_worker_starts(self):
        task = self.make_task(3, workers=2)
        probe = WorkerProbe(self.runs)
        with mock.patch.object(server, "resolve_version",
                               lambda version_id: {"id": version_id, "sha256": "tampered"}):
            self.execute(task, probe)
        self.assertEqual(probe.started, [])
        self.assertEqual(task["status"], "failed")
        self.assertIn("changed on disk", task["error"])
        self.assertEqual(task["completed_games"], 0)
        self.assertEqual(self.saved()["status"], "failed")
        self.assertEqual(sorted(self.runs.glob("*.json")), [])

    def test_completed_batch_is_not_replayed(self):
        task = self.make_task(2, workers=2)
        self.execute(task, WorkerProbe(self.runs))
        again = WorkerProbe(self.runs)
        self.execute(task, again)
        self.assertEqual(again.started, [])
        self.assertEqual(len(task["results"]), 2)
        self.assertEqual(task["status"], "completed")

    def test_restart_rebuilds_results_in_schedule_order(self):
        task = self.make_task(2, workers=2)
        self.execute(task, WorkerProbe(self.runs))
        reloaded = json.loads((self.batches / f"{self.batch_id}.json").read_text(encoding="utf-8"))
        reloaded.pop("results_by_run", None)
        reloaded["results"] = list(reversed(reloaded["results"]))  # legacy completion order
        server.prepare_task(reloaded)
        self.assertEqual([item["id"] for item in reloaded["results"]],
                         [self.run_id(1), self.run_id(2)])
        self.assertEqual(reloaded["completed_games"], 2)

    def test_worker_command_keeps_seed_run_id_and_timeout(self):
        task = self.make_task(1, workers=1)
        captured = {}

        def probe(command, **kwargs):
            captured["command"] = list(command)
            captured["timeout"] = kwargs.get("timeout")
            (self.runs / f"{command[8]}.json").write_text(
                json.dumps(run_payload(command[8], command)), encoding="utf-8")

        self.execute(task, probe)
        command = captured["command"]
        self.assertEqual(command[3], "--worker")
        self.assertEqual(command[4], "bot-a")
        self.assertEqual(command[5], "bot-b")
        self.assertEqual(command[6], "700")
        self.assertEqual(command[7], self.batch_id)
        self.assertEqual(command[8], self.run_id(1))
        self.assertEqual(captured["timeout"], server.WORKER_TIMEOUT_SECONDS)
        self.assertNotIn("--live", command)


class GlobalWorkerLockTests(unittest.TestCase):
    def test_batches_still_run_one_at_a_time(self):
        active: list[str] = []
        overlap: list[int] = []

        def fake_execute(batch_id):
            with server.LOCK:
                active.append(batch_id)
                overlap.append(len(active))
            time.sleep(0.05)
            with server.LOCK:
                active.remove(batch_id)

        threads = []
        with mock.patch.object(server, "execute_batch", fake_execute):
            for index in range(3):
                thread = threading.Thread(target=server.run_batch, args=(f"batch-{index:04}",))
                threads.append(thread)
                thread.start()
            for thread in threads:
                thread.join(timeout=10)
        self.assertEqual(len(overlap), 3)
        self.assertEqual(max(overlap), 1)


class HealthPayloadTests(unittest.TestCase):
    def test_health_reports_cpu_multiprocess_and_keeps_cuda_open(self):
        with mock.patch.object(server, "package_available", return_value=False), \
                mock.patch("os.cpu_count", return_value=8):
            payload = server.health_payload()
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["cpu_count"], 8)
        self.assertEqual(payload["workers"]["auto"], 7)
        self.assertEqual(payload["workers"]["limit"], 8)
        self.assertEqual(payload["workers"]["options"], [1, 2, 4, 8])
        execution = payload["execution"]
        self.assertEqual(execution["device"], "cpu")
        self.assertEqual(execution["concurrency"], "multiprocess")
        self.assertTrue(execution["per_game_process"])
        self.assertFalse(execution["gpu_usable"], "this bot has no GPU code path")
        self.assertFalse(execution["torch_available"])
        self.assertIn("CPU", execution["note"])
        # The course evaluation Python supports CUDA; the panel must not deny it.
        self.assertTrue(execution["cuda"]["course_supported"])
        self.assertIsNone(execution["cuda"]["available"])
        self.assertFalse(execution["cuda"]["probed"])
        self.assertIn("CUDA", execution["note"] + execution["cuda"]["detail"])

    def test_installed_torch_still_reports_cpu_for_this_bot(self):
        with mock.patch.object(server, "package_available", return_value=True), \
                mock.patch("os.cpu_count", return_value=4):
            execution = server.health_payload()["execution"]
        self.assertTrue(execution["torch_available"])
        self.assertFalse(execution["gpu_usable"])
        self.assertIsNone(execution["cuda"]["available"])


class PanelCopyTests(unittest.TestCase):
    def test_panel_copy_does_not_deny_cuda_or_name_a_gpu_model(self):
        for name in ("index.html", "app.js", "server.py"):
            text = (OBSERVER_DIR / name).read_text(encoding="utf-8")
            for banned in ("4060", "RTX", "不支持 CUDA", "CUDA 不可用", "GPU 不可用"):
                self.assertNotIn(banned, text, f"{name} must not contain {banned}")

    def test_panel_assets_are_cache_busted_and_share_one_build_marker(self):
        html = (OBSERVER_DIR / "index.html").read_text(encoding="utf-8")
        script = (OBSERVER_DIR / "app.js").read_text(encoding="utf-8")
        self.assertIn("/app.js?v=", html)
        self.assertIn("/style.css?v=", html)
        build = re.search(r'name="observer-build" content="([^"]+)"', html)
        self.assertIsNotNone(build)
        self.assertIn("BUILD = '" + build.group(1) + "'", script)

    def test_batch_entry_is_reachable_from_the_top_of_the_page(self):
        html = (OBSERVER_DIR / "index.html").read_text(encoding="utf-8")
        script = (OBSERVER_DIR / "app.js").read_text(encoding="utf-8")
        header = html.split("</header>")[0]
        self.assertIn('id="goto-batch"', header)
        self.assertIn('id="goto-batch-inline"', html)
        self.assertIn('data-tab="batch"', html)
        self.assertIn("$('goto-batch').addEventListener('click', () => switchTab('batch'))", script)
        # Works even against a stale cached app.js.
        self.assertIn("getElementById('goto-batch')", html)
        self.assertIn("panel-batch", html)

    def test_version_refresh_errors_are_surfaced(self):
        html = (OBSERVER_DIR / "index.html").read_text(encoding="utf-8")
        script = (OBSERVER_DIR / "app.js").read_text(encoding="utf-8")
        self.assertIn('id="version-status"', html)
        self.assertIn('id="refresh-versions"', html)
        self.assertIn("版本列表刷新失败", script)
        self.assertIn("checkBuild", script)
        self.assertIn("observer-build", html)

    def test_health_without_capacity_says_restart_instead_of_spinning(self):
        html = (OBSERVER_DIR / "index.html").read_text(encoding="utf-8")
        script = (OBSERVER_DIR / "app.js").read_text(encoding="utf-8")
        self.assertIn("旧服务版本，请重启服务以启用并行调度", script)
        self.assertIn("deviceState === 'legacy'", script)
        self.assertIn("workers/execution", script)
        for element in ("device-model", "device-gpu", "device-note"):
            self.assertIn(f'id="{element}"', html)

    def test_same_version_pair_is_allowed(self):
        script = (OBSERVER_DIR / "app.js").read_text(encoding="utf-8")
        self.assertNotIn("attacker !== defender", script)
        self.assertNotIn("请选择两个不同版本", script)
        self.assertIn("swap_roles: !state.sameModel && state.swap", script)
        self.assertIn("$('batch-swap').disabled = state.sameModel", script)

    def test_total_games_preview_is_explicit(self):
        html = (OBSERVER_DIR / "index.html").read_text(encoding="utf-8")
        script = (OBSERVER_DIR / "app.js").read_text(encoding="utf-8")
        for element in ("estimate-seeds", "estimate-per-seed", "estimate-total"):
            self.assertIn(f'id="{element}"', html)
        self.assertIn("种子数量", html)
        self.assertIn("不是每个种子的局数", html)
        self.assertIn("每个种子局数", html)
        self.assertIn("$('estimate-total').textContent = total", script)
        self.assertIn("state.sameModel ? 1 : state.swap ? 2 : 1", script)


if __name__ == "__main__":
    unittest.main()
