"""Screen one-factor V4 evaluation changes, then test one on held-out openings."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import arena
import openings


ROOT = Path(__file__).resolve().parents[1]
BASE = "zdh-v4-search"
BASE_SHA = "4a3c481bf423ae538c025ddaceb64cbde3cc2c3df1f229416c96d806985dd945"
VERSIONS = ROOT / "bots/versions"
OUT = ROOT / "data" / "v4-weight-tuning"
SCREEN = "batch-v4-weight-screen"
CONFIRM = "batch-v4-weight-confirm"
CHANGES = {
    "zdh-v4-tune-defender-58": ("PD_WEIGHT", 70, 58),
    "zdh-v4-tune-defender-82": ("PD_WEIGHT", 70, 82),
    "zdh-v4-tune-escort": ("ADJ_DEFENDER", 12, 24),
    "zdh-v4-tune-block": ("LANE_BLOCK_ATTACKER", 24, 40),
    "zdh-v4-tune-mobility": ("KING_MOBILITY", 34, 50),
}


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    base_file = VERSIONS / BASE / "TeamXX.py"
    if arena.file_sha256(base_file) != BASE_SHA:
        raise ValueError("The baseline must be the frozen V4 source")
    source = base_file.read_text(encoding="utf-8")
    for version, (name, old, new) in CHANGES.items():
        code, count = re.subn(rf"^({name} = ){old}\b", rf"\g<1>{new}", source, flags=re.M)
        if count != 1:
            raise ValueError(f"Expected one {name} assignment")
        code = code.replace(f"VERSION_ID = '{BASE}'", f"VERSION_ID = '{version}'", 1)
        target = VERSIONS / version / "TeamXX.py"
        target.parent.mkdir(exist_ok=True)
        content = code.encode("utf-8")
        if target.exists() and target.read_bytes() != content:
            raise ValueError(f"Candidate already exists with different source: {target}")
        if not target.exists():
            target.write_bytes(content)

    path = OUT / "opening-split.json"
    if path.exists():
        return path
    original = openings.load_openings()
    fresh = openings.generate_openings(seed_base=97500)
    for book in (original, fresh):
        problems = openings.verify_openings(book)
        if problems:
            raise ValueError(problems)
    screen = arena.select_openings(original, 16)
    screen_keys = {record["d4_canonical_hash"] for record in screen}
    old_keys = {record["d4_canonical_hash"] for record in original["openings"]}
    unseen = [record for record in fresh["openings"] if record["d4_canonical_hash"] not in old_keys]
    new_records = arena.select_openings({"openings": unseen}, 16)
    confirmation = [
        record for record in original["openings"] if record["d4_canonical_hash"] not in screen_keys
    ] + [{**record, "opening_id": "fresh_" + record["opening_id"]} for record in new_records]
    all_keys = {record["d4_canonical_hash"] for record in screen + confirmation}
    if len(confirmation) != 40 or len(all_keys) != 56:
        raise ValueError("Expected 16 screening and 40 separate confirmation openings")
    arena.save_json(path, {"frozen": True, "screen": screen, "confirm": confirmation})
    return path


def schedule(versions, book, seed):
    result = []
    for opening_index, record in enumerate(book["payload"]["openings"]):
        for version in versions:
            args = argparse.Namespace(versions=[BASE, version], single=None, pairs=1,
                                      seed=seed + opening_index)
            pair = arena.make_schedule(args, {"payload": {"openings": [record]}})
            # Use common random streams across variants, and preserve the two
            # streams when the bots exchange roles.
            for game in pair:
                for side in ("attacker", "defender"):
                    identity = BASE if game[side] == BASE else "weight-candidate"
                    game[f"{side}_bot_seed"] = arena.bot_seed(identity, game["opening_id"], game["seed"])
            result.extend(pair)
    return result


def run_batch(batch, versions, path, records, workers, seed):
    book = {"path": str(path), "sha256": arena.file_sha256(path),
            "payload": {"frozen": True, "openings": records}}
    slots = schedule(versions, book, seed)
    batch_path = arena.batch_path(batch)
    if batch_path.exists():
        task = json.loads(batch_path.read_text(encoding="utf-8"))
        if task["status"] == "running":
            raise SystemExit("This batch is already marked running")
        if slots != task["schedule"]:
            raise ValueError("Saved schedule differs from the requested schedule")
        arena.verify_opening_set(task, book)
    else:
        task = arena.build_task(argparse.Namespace(batch_id=batch, workers=workers), slots, book)
    arena.verify_versions(task)
    if task["status"] != "completed":
        task["status"] = "running"
        arena.save_json(batch_path, task)
        arena.execute_opening_batch(task, batch_path, book, workers)
        task["status"] = "completed" if task["completed_games"] == len(slots) else "cancelled"
        task["finished_at"] = arena.current_time()
        arena.save_json(batch_path, task)
    report = arena.summarize(task)
    arena.save_json(OUT / f"{batch}-summary.json", report)
    if report["recorded_games"] != len(slots):
        raise RuntimeError(f"{batch} has missing or unreadable game records")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "confirm"))
    args = parser.parse_args()
    path = prepare()
    split = json.loads(path.read_text(encoding="utf-8"))
    if args.stage == "screen":
        run_batch(SCREEN, CHANGES, path, split["screen"], workers=6, seed=118000)
        return

    report = json.loads((OUT / f"{SCREEN}-summary.json").read_text(encoding="utf-8"))
    eligible = [match for match in report["matchups"]
                if match["faults"]["fault_games"] == 0
                and match["paired_groups"] == len(split["screen"])]
    if not eligible:
        raise SystemExit("No clean candidate completed screening")
    winner = max(eligible, key=lambda match: (1 - match["score_rate"], match["opponent"]))
    variant = winner["opponent"]
    print(f"Confirming {variant} on {len(split['confirm'])} held-out openings.", flush=True)
    run_batch(CONFIRM, [variant], path, split["confirm"], workers=2, seed=128000)


if __name__ == "__main__":
    main()
