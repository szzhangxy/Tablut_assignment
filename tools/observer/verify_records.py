"""Replay saved games with the course framework and check decision alignment."""

import argparse

from records import Tablut, all_runs, load_run


def verify(run: dict) -> int | None:
    moves = run.get("moves")
    decisions = run.get("decisions", [])
    if moves is None:
        moves = [
            {"side": step["side"], "move": [step["chosen_move"][:2], step["chosen_move"][2:]]}
            for step in decisions
        ]
    snapshots = run.get("boards")
    if not moves and snapshots is None:
        return None
    if run.get("plies") not in (None, len(moves)):
        raise ValueError("棋步数与走法记录不符")
    game = Tablut()
    boards = [["".join(row) for row in game.board]]
    for index, step in enumerate(moves, 1):
        side = "attacker" if index % 2 == 1 else "defender"
        if step["side"] != side or not game.make_move(side == "attacker", step["move"]):
            raise ValueError(f"第 {index} 步为非法走法或执棋方错误")
        boards.append(["".join(row) for row in game.board])
    if snapshots is not None and snapshots != boards:
        raise ValueError("棋盘快照与逐步回放不符")
    if run.get("final_board", boards[-1]) != boards[-1]:
        raise ValueError("最终棋盘与逐步回放不符")
    for step in decisions:
        ply = step["ply"]
        if not 1 <= ply <= len(moves):
            raise ValueError(f"决策步号 {ply} 越界")
        move = moves[ply - 1]
        if (
            step["side"] != move["side"]
            or step["chosen_move"] != [*move["move"][0], *move["move"][1]]
            or step["board"] != boards[ply - 1]
        ):
            raise ValueError(f"第 {ply} 步决策与棋谱不符")
    return len(moves)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="*", help="Run IDs; omit to check every local record.")
    args = parser.parse_args()
    failures = 0
    for run_id in args.run_ids or [run["id"] for run in all_runs()]:
        try:
            count = verify(load_run(run_id))
            print(f"{run_id}  " + ("仅有摘要" if count is None else f"通过（{count} 步）"))
        except (OSError, ValueError, TypeError, KeyError) as error:
            print(f"{run_id}  失败（{error}）")
            failures += 1
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
