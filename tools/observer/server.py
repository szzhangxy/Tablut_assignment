"""Loopback HTTP server and persisted batch scheduler for the Tablut observer."""

from __future__ import annotations

import argparse
import json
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


def batch_path(batch_id):
    if not isinstance(batch_id, str) or not batch_id.startswith("batch-") or not batch_id.replace("-", "").isalnum():
        raise ValueError("Invalid batch ID")
    return BATCHES_DIR / f"{batch_id}.json"


def queue_batch(task):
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
        save_json(path, task)
    try:
        for index, game in enumerate(task["schedule"], 1):
            with LOCK:
                if task.get("cancel_requested"):
                    break
            run_id = f"{batch_id}-{index:05}"
            run_path = RUNS_DIR / f"{run_id}.json"
            if index <= len(task["results"]):
                continue
            if not run_path.is_file():
                versions = [resolve_version(game[side]) for side in ("attacker", "defender")]
                if any(item["sha256"] != task["version_hashes"][item["id"]] for item in versions):
                    raise ValueError("A scheduled version changed on disk. Restore its snapshot to resume.")
                try:
                    command = [
                        sys.executable, "-B", str(Path(__file__).resolve()), "--worker",
                        game["attacker"], game["defender"], str(game["seed"]), batch_id, run_id,
                    ]
                    if task.get("watch_live"):
                        command.append("--live")
                    subprocess.run(
                        command,
                        check=True, timeout=180, capture_output=True, text=True, encoding="utf-8", errors="replace",
                    )
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
                    reason = "worker_timeout" if isinstance(error, subprocess.TimeoutExpired) else "worker_error"
                    save_json(run_path, {
                        "experiment_id": run_id, "date": current_time(), "source": "observer",
                        "batch_id": batch_id, "seed": game["seed"], "result": "error",
                        "end_reason": reason, "exception": str(error) if reason == "worker_timeout" else error.stderr or str(error),
                        "players": {side: game[side] for side in ("attacker", "defender")},
                        "version_hashes": {side: task["version_hashes"][game[side]] for side in ("attacker", "defender")},
                    })
            info = run_path.stat()
            result = read_summary(run_path, info.st_mtime_ns, info.st_size)
            with LOCK:
                task["results"].append(result)
                task["completed_games"] = len(task["results"])
                save_json(path, task)
            write_observation_index()
        with LOCK:
            task["status"] = "completed" if task["completed_games"] == task["total_games"] else "cancelled"
    except Exception as error:
        with LOCK:
            task.update(status="failed", error=str(error))
    finally:
        with LOCK:
            task.pop("cancel_requested", None)
            task["finished_at"] = current_time()
            save_json(path, task)


def batch_summaries():
    rows = []
    for path in BATCHES_DIR.glob("batch-*.json"):
        batch = json.loads(path.read_text(encoding="utf-8"))
        rows.append({key: batch.get(key) for key in ("id", "status", "created_at", "completed_games", "total_games")})
    return sorted(rows, key=lambda item: (item["created_at"], item["id"]), reverse=True)


class Handler(SimpleHTTPRequestHandler):
    server_version = "TablutObserver/1.0"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(INDEX_FILE.parent), **kwargs)

    def log_message(self, format, *args):
        print(f"[observer] {self.address_string()} {format % args}")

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
                return self.send_json({"ok": True, "python": sys.version.split()[0], "root": str(PROJECT_ROOT)})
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
                    task = TASKS.get(task_id) or json.loads(path.read_text(encoding="utf-8"))
                    summary = {key: task.get(key) for key in ("id", "status", "total_games", "completed_games", "error", "cancel_requested")}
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
                seed = data.get("seed", 42)
                games = data.get("games_per_pair", 1)
                if type(games) is not int or not 1 <= games <= 100:
                    raise ValueError("Games per assignment must be between 1 and 100")
                if type(seed) is not int or not 0 <= seed <= 4294967195:
                    raise ValueError("Seed must be an integer in the supported range")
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
                batch_id = f"batch-{uuid.uuid4().hex[:12]}"
                task = {
                    "id": batch_id, "created_at": current_time(), "schedule": schedule,
                    "version_hashes": hashes, "completed_games": 0,
                    "total_games": len(schedule), "results": [],
                    "watch_live": len(schedule) == 1 and data.get("watch_live") is True,
                }
                with LOCK:
                    queue_batch(task)
                return self.send_json(task, 202)
            if route.startswith("/api/batches/"):
                _, _, _, batch_id, action = route.split("/")
                path = batch_path(batch_id)
                with LOCK:
                    task = TASKS.get(batch_id) or json.loads(path.read_text(encoding="utf-8"))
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
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
