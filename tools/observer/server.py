"""Loopback HTTP server and persisted batch scheduler for the Tablut observer."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import subprocess
import sys
import threading
import time
import traceback
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations
from pathlib import Path
from urllib.parse import unquote, urlparse

from records import (
    BATCHES_DIR, PROJECT_ROOT, RUNS_DIR, all_runs, current_time, export_observation_index,
    load_run, load_versions, read_summary, resolve_version, save_json,
)
from matches import (
    RecordedTablut, apply_interactive_move, current_side, game_snapshot, legal_moves, load_bot,
    make_bot_move, play_game, save_interactive_game, serve_human_turn, valid_move_shape,
)

INDEX_FILE = Path(__file__).with_name("index.html")
LOCK = threading.RLock()
BATCH_WORKER = threading.Lock()
TASKS: dict[str, dict] = {}
INTERACTIVE_GAMES: dict[str, dict] = {}

# Batching: every game is its own Python process, so the only thing the local
# threads do is wait on a child process. The cap keeps memory and the number of
# live interpreters bounded; "auto" leaves one CPU for the rest of the system.
MAX_BATCH_WORKERS = 8
WORKER_OPTIONS = (1, 2, 4, 8)
RESERVED_CPUS = 1
WORKER_TIMEOUT_SECONDS = 180
BATCH_INDEX_INTERVAL_SECONDS = 2.0
BATCH_SAVE_INTERVAL_SECONDS = 1.0
_LAST_INDEX_EXPORT = 0.0
_LAST_BATCH_SAVE = 0.0


def resolve_participant(participant) -> str:
    if isinstance(participant, dict):
        kind = participant.get("kind") or participant.get("type")
        if kind == "human":
            return "人类"
        if kind == "bot":
            version_id = participant.get("version_id") or participant.get("id")
            if not isinstance(version_id, str) or not version_id:
                raise ValueError("Bot participant requires a valid version_id")
            resolve_version(version_id)
            return version_id
        raise ValueError("Invalid participant type")
    if participant in ("human", "人类"):
        return "人类"
    if not isinstance(participant, str) or not participant:
        raise ValueError("Participant must be a bot version ID or human")
    resolve_version(participant)
    return participant


def new_interactive_game(attacker, defender, seed, human_side=None):
    game = RecordedTablut()
    game.past_positions = [game.compute_zobrist_hash(True)]
    players = {"attacker": attacker, "defender": defender}
    bots, hashes = {}, {}
    human_sides = []
    for index, (side, version_id) in enumerate(players.items()):
        if version_id == "人类":
            human_sides.append(side)
            continue
        version = resolve_version(version_id)
        bots[side] = load_bot(version, seed + index)
        hashes[side] = version["sha256"]
    if human_side is None and human_sides:
        human_side = human_sides[0] if len(human_sides) == 1 else "both"
    prefix = "human" if human_sides else "game"
    return {
        "id": f"{prefix}-{uuid.uuid4().hex[:12]}", "game": game, "bots": bots,
        "human_side": human_side, "attacker_turn": True, "finished": False,
        "moves": [], "decisions": [], "elapsed": {"attacker": 0.0, "defender": 0.0},
        "player_names": players, "seed": seed, "created_at": current_time(),
        "lock": threading.RLock(), "version_hashes": hashes,
    }


def write_observation_index() -> None:
    with LOCK:
        export_observation_index(PROJECT_ROOT / "data" / "observations.csv")


def maybe_write_observation_index(interval: float = BATCH_INDEX_INTERVAL_SECONDS) -> None:
    """Export the CSV index at most once per interval during a running batch."""
    global _LAST_INDEX_EXPORT
    now = time.monotonic()
    if now - _LAST_INDEX_EXPORT < interval:
        return
    _LAST_INDEX_EXPORT = now
    try:
        write_observation_index()
    except (OSError, ValueError):
        pass


def package_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def execution_capability() -> dict:
    """Describe how batch games run now, without denying CUDA or naming any GPU model."""
    torch_available = package_available("torch")
    return {
        "device": "cpu",
        "device_candidates": ["cpu"],
        "concurrency": "multiprocess",
        "per_game_process": True,
        "gpu_usable": False,
        "gpu_reason": "当前 bot 用纯 Python 在 CPU 上计算，没有 Tensor/CUDA 运算。",
        "torch_available": torch_available,
        "cuda": {
            "course_supported": True,
            "probed": False,
            "available": None,
            "detail": (
                "课程评测环境（Python 3.12）支持 CUDA，本地也可安装 torch 2.5.1+cu121；"
                "本面板不探测本地 CUDA，也不声称它不可用。"
            ),
        },
        "note": (
            "批次以 CPU 多进程执行：每局一个独立 Python 进程，本地线程只等待子进程。"
            "当前 Alpha-Beta bot 在 CPU 上运行；GPU 执行留作扩展，等某个 bot 声明并使用 GPU 时再启用。"
        ),
    }


def auto_worker_count() -> int:
    """Pick a default parallelism that reserves one CPU for the rest of the system."""
    cpus = os.cpu_count() or 1
    available = cpus - RESERVED_CPUS if cpus > 2 else cpus
    return max(1, min(MAX_BATCH_WORKERS, available))


def normalize_workers(value) -> dict:
    """Validate a requested worker count. Missing / 'auto' resolves from the CPU count."""
    cpus = os.cpu_count() or 1
    if value is None or (isinstance(value, str) and value.strip().lower() == "auto"):
        return {
            "requested": "auto", "effective": auto_worker_count(), "auto": True,
            "limit": MAX_BATCH_WORKERS, "cpu_count": cpus, "reserved_cpus": RESERVED_CPUS,
        }
    message = f"workers must be 'auto' or an integer between 1 and {MAX_BATCH_WORKERS}"
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(message)
    if not 1 <= value <= MAX_BATCH_WORKERS:
        raise ValueError(message)
    return {
        "requested": value, "effective": value, "auto": False,
        "limit": MAX_BATCH_WORKERS, "cpu_count": cpus, "reserved_cpus": RESERVED_CPUS,
    }


def batch_workers(task: dict) -> dict:
    """Persisted worker plan for a batch; batches without the field fall back to auto."""
    stored = task.get("workers")
    requested, auto, effective = "auto", True, None
    if isinstance(stored, dict):
        requested = stored.get("requested", "auto")
        auto = stored.get("auto")
        if auto is None:
            auto = type(requested) is not int
        auto = bool(auto)
        if not auto and (type(requested) is not int or not 1 <= requested <= MAX_BATCH_WORKERS):
            requested, auto = "auto", True
        effective = stored.get("effective")
    if auto:
        requested = "auto"
    if type(effective) is not int or effective < 1:
        effective = auto_worker_count() if auto else requested
    effective = max(1, min(MAX_BATCH_WORKERS, effective))
    if not auto:
        effective = min(effective, requested)
    cpus = stored.get("cpu_count") if isinstance(stored, dict) else None
    return {
        "requested": requested, "effective": effective, "auto": auto,
        "limit": MAX_BATCH_WORKERS,
        "cpu_count": cpus if type(cpus) is int and cpus > 0 else (os.cpu_count() or 1),
        "reserved_cpus": RESERVED_CPUS,
    }


def plan_batch_workers(workers: dict, total_games: int, watch_live: bool = False) -> dict:
    """Clamp the plan to the batch size; a live single game always stays serial."""
    planned = dict(workers)
    limit = max(1, min(planned["effective"], max(1, total_games)))
    if watch_live:
        limit = 1
    planned["effective"] = limit
    return planned


def batch_run_id(batch_id: str, index: int) -> str:
    return f"{batch_id}-{index:05}"


def batch_path(batch_id):
    if not isinstance(batch_id, str) or not batch_id.startswith("batch-") or not batch_id.replace("-", "").isalnum():
        raise ValueError("Invalid batch ID")
    return BATCHES_DIR / f"{batch_id}.json"


def refresh_results(task: dict) -> list[dict]:
    """Rebuild the displayed results list in schedule order from per-run summaries."""
    by_run = task.get("results_by_run")
    if not isinstance(by_run, dict):
        by_run = task["results_by_run"] = {}
    ordered, seen = [], set()
    for index, _game in enumerate(task.get("schedule") or [], 1):
        run_id = batch_run_id(task["id"], index)
        summary = by_run.get(run_id)
        if isinstance(summary, dict):
            ordered.append(summary)
            seen.add(run_id)
    for run_id, summary in by_run.items():
        if run_id not in seen and isinstance(summary, dict):
            ordered.append(summary)
    task["results"] = ordered
    task["completed_games"] = len(ordered)
    return ordered


def prepare_task(task: dict) -> dict:
    """Migrate a persisted batch: legacy result lists are keyed back by run ID."""
    by_run = task.get("results_by_run")
    if not isinstance(by_run, dict):
        by_run = task["results_by_run"] = {}
    legacy = task.get("results")
    if isinstance(legacy, list):
        for summary in legacy:
            if isinstance(summary, dict) and isinstance(summary.get("id"), str):
                by_run.setdefault(summary["id"], summary)
    refresh_results(task)
    return task


def read_slot_summary(run_path: Path) -> dict | None:
    try:
        info = run_path.stat()
        return read_summary(run_path, info.st_mtime_ns, info.st_size)
    except (OSError, ValueError, TypeError):
        return None


def prepare_batch_progress(task: dict) -> list[tuple]:
    """Repair results from disk and return the (run_id, path, game) slots still to play."""
    games = task.get("schedule") or []
    task["total_games"] = len(games)
    by_run = task["results_by_run"] = {}
    pending = []
    for index, game in enumerate(games, 1):
        run_id = batch_run_id(task["id"], index)
        run_path = RUNS_DIR / f"{run_id}.json"
        summary = read_slot_summary(run_path)
        if summary is None or summary.get("id") != run_id:
            pending.append((run_id, run_path, game))
        else:
            by_run[run_id] = summary
    refresh_results(task)
    return pending


def verify_pending_versions(task: dict, pending: list[tuple]) -> None:
    """Fail before spawning anything when a scheduled version no longer matches its snapshot."""
    hashes = task.get("version_hashes") or {}
    current: dict[str, str] = {}
    for _run_id, _run_path, game in pending:
        for side in ("attacker", "defender"):
            version_id = game[side]
            if version_id not in current:
                current[version_id] = resolve_version(version_id)["sha256"]
            expected = hashes.get(version_id)
            if expected and current[version_id] != expected:
                raise ValueError("A scheduled version changed on disk. Restore its snapshot to resume.")


def write_worker_error(task: dict, run_path: Path, run_id: str, game: dict, reason: str, detail: str) -> None:
    """Persist a per-game failure record so one broken worker cannot stall the batch."""
    hashes = task.get("version_hashes") or {}
    try:
        save_json(run_path, {
            "experiment_id": run_id, "date": current_time(), "source": "observer",
            "batch_id": task["id"], "seed": game["seed"], "result": "error",
            "end_reason": reason, "exception": detail or reason,
            "players": {side: game[side] for side in ("attacker", "defender")},
            "version_hashes": {side: hashes.get(game[side], "") for side in ("attacker", "defender")},
        })
    except OSError:
        pass


def run_slot(task: dict, run_id: str, run_path: Path, game: dict) -> dict | None:
    """Play exactly one scheduled game in a fresh interpreter. Never raises."""
    with LOCK:
        if task.get("cancel_requested"):
            return None
    existing = read_slot_summary(run_path)
    if existing is not None and existing.get("id") == run_id:
        return existing
    command = [
        sys.executable, "-B", str(Path(__file__).resolve()), "--worker",
        game["attacker"], game["defender"], str(game["seed"]), task["id"], run_id,
    ]
    if task.get("watch_live"):
        command.append("--live")
    try:
        subprocess.run(
            command, check=True, timeout=WORKER_TIMEOUT_SECONDS,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, OSError) as error:
        timed_out = isinstance(error, subprocess.TimeoutExpired)
        detail = str(error) if timed_out else (getattr(error, "stderr", "") or str(error))
        write_worker_error(task, run_path, run_id, game,
                           "worker_timeout" if timed_out else "worker_error", detail)
    summary = read_slot_summary(run_path)
    if summary is None:
        write_worker_error(task, run_path, run_id, game, "worker_error",
                           "The game process finished without writing a run record.")
        summary = read_slot_summary(run_path)
    if summary is None:
        summary = {
            "id": run_id, "date": current_time(), "source": "observer", "result": "error",
            "end_reason": "worker_error", "exception": True, "decision_count": 0,
            "attacker": game["attacker"], "defender": game["defender"], "plies": 0,
            "batch_id": task["id"], "seed": game["seed"],
        }
    return summary


def save_batch_snapshot(task: dict, path: Path, force: bool = False) -> None:
    """Persist the batch, throttled while running; run files keep results recoverable."""
    global _LAST_BATCH_SAVE
    if not force:
        now = time.monotonic()
        if now - _LAST_BATCH_SAVE < BATCH_SAVE_INTERVAL_SECONDS:
            return
        _LAST_BATCH_SAVE = now
    save_json(path, task)


def record_slot(task: dict, path: Path, run_id: str, summary: dict) -> None:
    with LOCK:
        task.setdefault("results_by_run", {})[run_id] = summary
        refresh_results(task)
        save_batch_snapshot(task, path)
    maybe_write_observation_index()


def dispatch_batch(task: dict, path: Path, pending: list[tuple], worker_count: int) -> None:
    """Play pending slots on worker_count threads; each thread only waits on one child.

    Threads are daemons so stopping the server never waits for a running game; the
    number of live interpreters is bounded by worker_count because a thread pulls the
    next slot only after its current child exits.
    """
    worker_count = max(1, min(MAX_BATCH_WORKERS, worker_count))
    if not pending:
        return
    cursor = [0]
    cursor_lock = threading.Lock()

    def take():
        with cursor_lock:
            if cursor[0] >= len(pending):
                return None
            cursor[0] += 1
            return pending[cursor[0] - 1]

    def worker():
        while True:
            with LOCK:
                if task.get("cancel_requested"):
                    return
            item = take()
            if item is None:
                return
            run_id = item[0]
            try:
                summary = run_slot(task, *item)
            except Exception:  # defensive; run_slot does not raise
                traceback.print_exc()
                summary = None
            if summary is None:
                continue
            try:
                record_slot(task, path, run_id, summary)
            except Exception:
                traceback.print_exc()

    threads = [
        threading.Thread(target=worker, name=f"tablut-{task['id']}-{index}", daemon=True)
        for index in range(min(worker_count, len(pending)))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def queue_batch(task):
    task.pop("cancel_requested", None)
    TASKS[task["id"]] = task
    task["status"] = "queued"
    save_json(batch_path(task["id"]), task)
    threading.Thread(target=run_batch, args=(task["id"],), daemon=True).start()


def run_batch(batch_id):
    with BATCH_WORKER:
        execute_batch(batch_id)


def execute_batch(batch_id):
    task = TASKS[batch_id]
    path = batch_path(batch_id)
    with LOCK:
        task["status"] = "running"
        workers = batch_workers(task)
        task["workers"] = plan_batch_workers(workers, len(task.get("schedule") or []), bool(task.get("watch_live")))
        save_json(path, task)
    try:
        with LOCK:
            pending = prepare_batch_progress(task)
        verify_pending_versions(task, pending)
        dispatch_batch(task, path, pending, task["workers"]["effective"])
        with LOCK:
            refresh_results(task)
            if task["completed_games"] >= task["total_games"]:
                task["status"] = "completed"
            else:
                # Old batches only ever ended as completed/cancelled; keep that contract
                # for existing records and tools, and expose the shortfall separately.
                task["status"] = "cancelled"
                if not task.get("cancel_requested"):
                    task["error"] = (
                        f"Only {task['completed_games']} of {task['total_games']} games were recorded."
                    )
    except Exception as error:
        with LOCK:
            task.update(status="failed", error=str(error))
    finally:
        with LOCK:
            task.pop("cancel_requested", None)
            task["finished_at"] = current_time()
            save_batch_snapshot(task, path, force=True)
        try:
            write_observation_index()
        except (OSError, ValueError):
            pass


def build_batch_task(data: dict) -> dict:
    """Validate a batch request and return the persisted task payload."""
    seed = data.get("seed", 42)
    games = data.get("games_per_pair", 1)
    if type(games) is not int or not 1 <= games <= 100:
        raise ValueError("Games per assignment must be between 1 and 100")
    if type(seed) is not int or not 0 <= seed <= 4294967195:
        raise ValueError("Seed must be an integer in the supported range")
    workers = normalize_workers(data.get("workers", data.get("worker_count")))
    pool = data.get("pool")
    if pool is not None:
        if (not isinstance(pool, list) or not 2 <= len(pool) <= 10
                or not all(isinstance(version, str) for version in pool) or len(set(pool)) != len(pool)):
            raise ValueError("Select 2 to 10 distinct bot versions")
        pairs = list(combinations(pool, 2))
    else:
        pairs = [(data["attacker"], data["defender"])]
    hashes = {version: resolve_version(version)["sha256"] for pair in pairs for version in pair}
    schedule = []
    for attacker, defender in pairs:
        for offset in range(games):
            schedule.append({"attacker": attacker, "defender": defender, "seed": seed + offset})
            if attacker != defender and data.get("swap_roles", True):
                schedule.append({"attacker": defender, "defender": attacker, "seed": seed + offset})
    watch_live = len(schedule) == 1 and data.get("watch_live") is True
    batch_id = f"batch-{uuid.uuid4().hex[:12]}"
    return {
        "id": batch_id, "created_at": current_time(), "schedule": schedule,
        "version_hashes": hashes, "completed_games": 0,
        "total_games": len(schedule), "results": [], "results_by_run": {},
        "workers": plan_batch_workers(workers, len(schedule), watch_live),
        "watch_live": watch_live,
    }


def batch_summaries():
    rows = []
    for path in BATCHES_DIR.glob("batch-*.json"):
        batch = json.loads(path.read_text(encoding="utf-8"))
        rows.append({key: batch.get(key) for key in ("id", "status", "created_at", "completed_games", "total_games")})
    return sorted(rows, key=lambda item: (item["created_at"], item["id"]), reverse=True)


def health_payload() -> dict:
    workers = normalize_workers("auto")
    return {
        "ok": True, "python": sys.version.split()[0], "root": str(PROJECT_ROOT),
        "cpu_count": workers["cpu_count"],
        "workers": {
            "auto": workers["effective"], "limit": MAX_BATCH_WORKERS,
            "options": list(WORKER_OPTIONS), "reserved_cpus": RESERVED_CPUS,
        },
        "execution": execution_capability(),
    }


class Handler(SimpleHTTPRequestHandler):
    server_version = "TablutObserver/1.0"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(INDEX_FILE.parent), **kwargs)

    def log_message(self, format, *args):
        print(f"[observer] {self.address_string()} {format % args}")

    def end_headers(self):
        # Panel assets must never be served from cache: a stale app.js next to a new
        # index.html is the classic "batch entry does nothing" report.
        if urlparse(self.path).path in ("/", "/index.html", "/app.js", "/style.css"):
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
        super().end_headers()

    def send_json(self, payload: dict | list, status: int = 200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 2_000_000:
            raise ValueError("Request body is too large")
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        parsed = urlparse(self.path)
        route = unquote(parsed.path)
        try:
            if route == "/api/health":
                return self.send_json(health_payload())
            if route == "/api/versions":
                return self.send_json(load_versions())
            if route == "/api/runs":
                return self.send_json(all_runs())
            if route.startswith("/api/runs/"):
                return self.send_json(load_run(route.rsplit("/", 1)[1]))
            if route == "/api/batches":
                return self.send_json(batch_summaries())
            if route.startswith("/api/batches/"):
                task_id = route.rsplit("/", 1)[1]
                path = batch_path(task_id)
                with LOCK:
                    task = prepare_task(TASKS.get(task_id) or json.loads(path.read_text(encoding="utf-8")))
                    summary = {key: task.get(key) for key in
                               ("id", "status", "total_games", "completed_games", "error",
                                "cancel_requested", "watch_live")}
                    summary["workers"] = batch_workers(task)
                    summary["results"] = task["results"][-50:]
                    if task.get("watch_live"):
                        live_path = path.with_suffix(".live")
                        summary["live"] = json.loads(live_path.read_text(encoding="utf-8")) if live_path.is_file() else None
                return self.send_json(summary)
            if route.startswith(("/api/human-games/", "/api/games/")):
                game_id = route.split("/")[3]
                session = INTERACTIVE_GAMES.get(game_id)
                if not session:
                    return self.send_json({"error": "未找到该对局会话"}, 404)
                with session["lock"]:
                    if route.endswith("/legal-moves"):
                        turn = "attacker" if session["attacker_turn"] else "defender"
                        candidates = [] if session["finished"] else legal_moves(session["game"].board, attacker=turn == "attacker")
                        return self.send_json({"side": turn, "moves": candidates, "ply": len(session["moves"])})
                    return self.send_json(game_snapshot(session))
            if route not in ("/", "/index.html", "/app.js", "/style.css"):
                return self.send_json({"error": "Not found"}, 404)
            self.path = "/index.html" if route == "/" else route
            return super().do_GET()
        except FileNotFoundError:
            return self.send_json({"error": "Not found"}, 404)
        except (ValueError, json.JSONDecodeError) as error:
            return self.send_json({"error": str(error)}, 400)

    def do_POST(self):
        route = urlparse(self.path).path
        origin = self.headers.get("Origin")
        if origin and origin != f"http://127.0.0.1:{self.server.server_port}":
            return self.send_json({"error": "Open the local observer URL"}, 403)
        if self.headers.get_content_type() != "application/json":
            return self.send_json({"error": "Expected JSON"}, 415)
        try:
            data = self.read_json()
            if route == "/api/games":
                first = resolve_participant(data["first"])
                second = resolve_participant(data["second"])
                assignment = data.get("first_side", "random")
                if assignment not in ("attacker", "defender", "random"):
                    raise ValueError("Invalid role assignment")
                # A draw assigns seats once per match. The selected players stay the same.
                seed = time.time_ns()
                if assignment == "random":
                    assignment = random.Random(seed).choice(("attacker", "defender"))
                attacker, defender = (first, second) if assignment == "attacker" else (second, first)
                session = new_interactive_game(attacker, defender, seed)
                save_interactive_game(session)
                write_observation_index()
                INTERACTIVE_GAMES[session["id"]] = session
                return self.send_json(game_snapshot(session), 201)
            if route == "/api/batches":
                task = build_batch_task(data)
                with LOCK:
                    queue_batch(task)
                return self.send_json(task, 202)
            if route.startswith("/api/batches/"):
                _, _, _, batch_id, action = route.split("/")
                path = batch_path(batch_id)
                with LOCK:
                    task = prepare_task(TASKS.get(batch_id) or json.loads(path.read_text(encoding="utf-8")))
                    if action == "cancel" and task["status"] in ("queued", "running"):
                        task["cancel_requested"] = True
                        return self.send_json({"ok": True})
                    if action == "resume" and task["status"] in ("interrupted", "cancelled", "failed"):
                        task.pop("error", None)
                        queue_batch(task)
                        return self.send_json(task, 202)
                return self.send_json({"error": "Batch action unavailable"}, 409)
            if route == "/api/human-games":
                version_id = data["bot_version"]
                human_side = data.get("human_side", "defender")
                if human_side not in ("attacker", "defender"):
                    raise ValueError("human_side must be attacker or defender")
                resolve_version(version_id)
                attacker, defender = ("人类", version_id) if human_side == "attacker" else (version_id, "人类")
                session = new_interactive_game(attacker, defender, time.time_ns(), human_side)
                serve_human_turn(session)
                save_interactive_game(session)
                write_observation_index()
                INTERACTIVE_GAMES[session["id"]] = session
                return self.send_json(game_snapshot(session), 201)
            legacy_move = route.startswith("/api/human-games/") and route.endswith("/move")
            if legacy_move or (route.startswith("/api/games/") and route.endswith("/step")):
                game_id = route.split("/")[3]
                session = INTERACTIVE_GAMES.get(game_id)
                if not session:
                    return self.send_json({"error": "未找到该对局会话"}, 404)
                with session["lock"]:
                    return self.handle_interactive_step(session, data, legacy_move)
            return self.send_json({"error": "Unknown route"}, 404)
        except FileNotFoundError:
            return self.send_json({"error": "Not found"}, 404)
        except (KeyError, TypeError, ValueError) as error:
            return self.send_json({"error": str(error)}, 400)
        except Exception as error:
            return self.send_json({"error": str(error), "trace": traceback.format_exc()}, 500)

    def handle_interactive_step(self, session, data, legacy_move):
        if session["finished"]:
            return self.send_json({"error": "对局已结束"}, 409)
        if data.get("ply") != len(session["moves"]):
            return self.send_json({"error": "棋盘已更新，请刷新对局状态。"}, 409)
        move = data.get("move")
        if current_side(session) in session["bots"]:
            if legacy_move or move is not None:
                return self.send_json({"error": "当前为机器人回合"}, 409)
            make_bot_move(session)
        else:
            if not valid_move_shape(move):
                raise ValueError("走法格式无效，必须包含起点和终点两个棋盘坐标")
            if not apply_interactive_move(session, move, "human"):
                return self.send_json({"error": "非法走法"}, 400)
            session.pop("message", None)
            if legacy_move:
                serve_human_turn(session)
        save_interactive_game(session)
        if session["finished"]:
            write_observation_index()
        return self.send_json(game_snapshot(session))


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        attacker, defender, seed, batch_id, run_id, *flags = sys.argv[2:]
        play_game(attacker, defender, int(seed), batch_id, run_id, "--live" in flags)
        return

    parser = argparse.ArgumentParser(description="Start the local Tablut observation and match app")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--export-csv", type=Path, metavar="FILE", help="Export the game index and exit")
    args = parser.parse_args()
    if args.export_csv:
        export_observation_index(args.export_csv)
        print(f"Exported {args.export_csv}")
        return
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    for summary in batch_summaries():
        if summary["status"] in ("queued", "running"):
            path = batch_path(summary["id"])
            interrupted = json.loads(path.read_text(encoding="utf-8"))
            interrupted["status"] = "interrupted"
            save_json(path, interrupted)
    write_observation_index()
    print(f"Tablut observer running at http://127.0.0.1:{args.port}/")
    print(f"Project data: {PROJECT_ROOT / 'data'}")
    print(f"Batch workers: auto={auto_worker_count()} limit={MAX_BATCH_WORKERS} (CPU multiprocess)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
