"""Robot version registry and persistent experiment records."""

import csv
import hashlib
import json
import sys
import uuid
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "data" / "runs"
BATCHES_DIR = PROJECT_ROOT / "data" / "batches"
HUMAN_GAMES_DIR = PROJECT_ROOT / "data" / "human-games"
VERSIONS_DIR = PROJECT_ROOT / "bots" / "versions"

# 旧记录（没有 opening_id / opening_plies）一律按标准开局解释，见
# docs/zdh-v4-plan.md §3.1.4：这保证 verify_records.py 与 observations.csv
# 的重建逻辑不需要分支。
DEFAULT_OPENING_ID = "standard"

sys.path.insert(0, str(PROJECT_ROOT / "required_files"))
from Tablut import Tablut

for directory in (RUNS_DIR, BATCHES_DIR, HUMAN_GAMES_DIR):
    directory.mkdir(parents=True, exist_ok=True)


def load_versions() -> list[dict]:
    manifest_path = VERSIONS_DIR / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        manifest = {"versions": []}

    by_id = {item["id"]: item for item in manifest.get("versions", []) if "id" in item}
    for folder in sorted(VERSIONS_DIR.iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        if folder.name not in by_id:
            modules = sorted(folder.glob("*.py"))
            module_file = folder / "TeamXX.py"
            if not module_file.is_file() and len(modules) == 1:
                module_file = modules[0]
            if module_file.is_file():
                by_id[folder.name] = {
                    "id": folder.name,
                    "name": folder.name,
                    "module": module_file.name,
                    "path": str(module_file.relative_to(VERSIONS_DIR)),
                    "description": "自动发现的机器人版本",
                }

    versions = []
    for entry in by_id.values():
        path = (VERSIONS_DIR / entry["path"]).resolve()
        if path.is_relative_to(VERSIONS_DIR.resolve()) and path.is_file():
            item = {**entry, "current": entry["id"] == manifest.get("current"), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            versions.append(item)
    return sorted(versions, key=lambda item: item["id"])


def resolve_version(version_id: str) -> dict:
    for version in load_versions():
        if version["id"] == version_id:
            return version
    raise ValueError(f"Unknown bot version: {version_id}")


def current_time() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def opening_fields(data: dict) -> tuple[str, int]:
    """``(opening_id, opening_plies)`` with the legacy defaults applied.

    Records written before the multi-opening work have neither field; they were
    all played from the standard position, so they read back as
    ``("standard", 0)``.  For records that only carry the prefix in ``moves``
    (``kind == "opening"``) the ply count is derived from that prefix.
    """
    opening_id = data.get("opening_id")
    if not isinstance(opening_id, str) or not opening_id:
        opening_id = DEFAULT_OPENING_ID
    plies = data.get("opening_plies")
    if type(plies) is int and plies >= 0:
        return opening_id, plies
    moves = data.get("moves")
    if isinstance(moves, list):
        return opening_id, sum(
            1 for step in moves
            if isinstance(step, dict) and step.get("kind") == "opening"
        )
    return opening_id, 0


def load_run(run_id: str) -> dict:
    if not run_id.replace("-", "").isalnum():
        raise ValueError("Invalid run ID")
    path = next((directory / f"{run_id}.json" for directory in (RUNS_DIR, HUMAN_GAMES_DIR) if (directory / f"{run_id}.json").is_file()), None)
    if path is None:
        raise FileNotFoundError(run_id)
    run = json.loads(path.read_text(encoding="utf-8"))
    if "boards" not in run:
        if run.get("decisions") and not run.get("moves") and run.get("final_board"):
            run["boards"] = [*(step["board"] for step in run["decisions"]), run["final_board"]]
        elif run.get("moves"):
            game = Tablut()
            boards = [["".join(row) for row in game.board]]
            for step in run["moves"]:
                if not game.make_move(step["side"] == "attacker", step["move"]):
                    raise ValueError("Invalid historical move")
                boards.append(["".join(row) for row in game.board])
            run["boards"] = boards
    opening_id, opening_plies = opening_fields(run)
    run["opening_id"] = opening_id
    run["opening_plies"] = opening_plies
    return run


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@lru_cache(maxsize=8192)
def read_summary(path: Path, modified_ns: int, size: int) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    opening_id, opening_plies = opening_fields(data)
    return {
        "id": path.stem, "date": data.get("date", ""), "source": data.get("source", "historical"),
        "result": data.get("result", "unknown"), "end_reason": data.get("end_reason"),
        **{side: data.get("players", {}).get(side, "") for side in ("attacker", "defender")},
        **{key: data.get(key) for key in ("attacker_elapsed_seconds", "defender_elapsed_seconds", "plies", "timeout", "illegal_move", "batch_id", "seed")},
        "opening_id": opening_id, "opening_plies": opening_plies,
        "exception": bool(data.get("exception")), "decision_count": len(data.get("decisions", [])),
    }


def all_runs() -> list[dict]:
    records = []
    for path in [*RUNS_DIR.glob("*.json"), *HUMAN_GAMES_DIR.glob("*.json")]:
        try:
            info = path.stat()
            records.append(read_summary(path, info.st_mtime_ns, info.st_size))
        except (OSError, ValueError, TypeError):
            continue
    return sorted(records, key=lambda item: (item["date"], item["id"]), reverse=True)


def export_observation_index(path: Path) -> None:
    columns = (
        "experiment_id", "date", "source", "batch_id", "seed", "attacker_version",
        "defender_version", "result", "end_reason", "attacker_elapsed_seconds",
        "defender_elapsed_seconds", "plies", "timeout", "illegal_move", "exception", "run_file",
        "opening_id", "opening_plies",
    )
    temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for run in all_runs():
            writer.writerow({
                "experiment_id": run["id"], "date": run["date"], "source": run["source"],
                "batch_id": run.get("batch_id"), "seed": run.get("seed"),
                "attacker_version": run.get("attacker"), "defender_version": run.get("defender"),
                "result": run["result"], "end_reason": run["end_reason"],
                "attacker_elapsed_seconds": run.get("attacker_elapsed_seconds"),
                "defender_elapsed_seconds": run.get("defender_elapsed_seconds"),
                "plies": run["plies"], "timeout": run.get("timeout", False),
                "illegal_move": run.get("illegal_move", False), "exception": bool(run.get("exception")),
                "run_file": run["id"] + ".json",
                "opening_id": run.get("opening_id", DEFAULT_OPENING_ID),
                "opening_plies": run.get("opening_plies", 0),
            })
    temporary.replace(path)
