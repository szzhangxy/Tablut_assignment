"""Run matches with the course engine and capture accepted moves."""

import contextlib
import importlib.util
import io
import random
import sys
import time
import traceback
import uuid

from records import BATCHES_DIR, HUMAN_GAMES_DIR, RUNS_DIR, VERSIONS_DIR, Tablut, current_time, resolve_version, save_json
from Tablut import TIME_BUDGET


def legal_moves(board: list[list[str]], attacker: bool) -> list[list[int]]:
    pieces = {"A"} if attacker else {"D", "K"}
    moves = []
    for row in range(9):
        for column in range(9):
            if board[row][column] not in pieces:
                continue
            for dr, dc in ((-1, 0), (0, -1), (1, 0), (0, 1)):
                target_row, target_column = row + dr, column + dc
                while 0 <= target_row < 9 and 0 <= target_column < 9:
                    cell = board[target_row][target_column]
                    if cell == ".":
                        moves.append([row, column, target_row, target_column])
                    elif cell != "X":
                        break
                    target_row += dr
                    target_column += dc
    return moves


def load_bot(version: dict, seed: int | None = None):
    module_path = (VERSIONS_DIR / version["path"]).resolve()
    module_name = f"tablut_bot_{version['id'].replace('-', '_')}_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load bot module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hasattr(module, "random"):
        module.random = random.Random(seed)
    return module.Player()


def valid_move_shape(move):
    return isinstance(move, (list, tuple)) and len(move) == 2 and all(
        isinstance(point, (list, tuple)) and len(point) == 2
        and all(type(value) is int and 0 <= value < 9 for value in point)
        for point in move
    )


def build_proxy(version: dict, side: str, ordered_decisions: list[dict], seed: int):
    bot = load_bot(version, seed)

    class Proxy:
        def __init__(self):
            self.elapsed = 0.0
            self.exception = None

        def _move(self, board):
            start = time.perf_counter()
            callback = bot.play_attacker if side == "attacker" else bot.play_defender
            snapshot = ["".join(row) for row in board]
            records_before = len(getattr(bot, "decisions", []) or [])
            try:
                move = callback(board)
            except Exception:
                self.exception = traceback.format_exc()
                raise
            finally:
                elapsed = time.perf_counter() - start
                self.elapsed += elapsed
            if not valid_move_shape(move):
                return []
            records = getattr(bot, "decisions", []) or []
            decision = dict(records[-1]) if len(records) > records_before and isinstance(records[-1], dict) else {}
            decision.update({
                "ply": len(ordered_decisions) + 1,
                "side": side,
                "board": snapshot,
                "chosen_move": [move[0][0], move[0][1], move[1][0], move[1][1]],
                "elapsed_seconds": elapsed,
            })
            ordered_decisions.append(decision)
            return move

        play_attacker = _move
        play_defender = _move

    return Proxy()


class RecordedTablut(Tablut):
    def __init__(self, after_move=None):
        super().__init__()
        self.boards = [["".join(row) for row in self.board]]
        self.after_move = after_move

    def make_move(self, is_attacker, moves):
        accepted = super().make_move(is_attacker, moves)
        if accepted:
            self.boards.append(["".join(row) for row in self.board])
            if self.after_move:
                self.after_move(self.boards[-1])
        return accepted


def play_game(attacker_id: str, defender_id: str, seed: int, batch_id: str, run_id: str, watch_live=False) -> dict:
    attacker_version = resolve_version(attacker_id)
    defender_version = resolve_version(defender_id)
    decisions = []
    attacker = build_proxy(attacker_version, "attacker", decisions, seed ^ 0xA77AC)
    defender = build_proxy(defender_version, "defender", decisions, seed ^ 0xD3F3D)
    def publish(board):
        step = decisions[-1] if decisions else None
        save_json(BATCHES_DIR / f"{batch_id}.live", {"board": board, "step": step})

    game = RecordedTablut(publish if watch_live else None)
    if watch_live:
        publish(game.boards[0])
    captured = io.StringIO()
    started = time.perf_counter()
    exception = ""
    with contextlib.redirect_stdout(captured):
        try:
            game.play(attacker, defender)
        except Exception:
            exception = traceback.format_exc()
    wall_seconds = time.perf_counter() - started
    output = captured.getvalue()
    timed_out = "exceeded time limit" in output
    illegal = "Illegal move" in output
    result = "draw" if game.winner is None else ("attacker_win" if game.winner == "A" else "defender_win")
    exception = exception or attacker.exception or defender.exception
    if "Exception caught for" in output and not exception:
        exception = output
    decisions = decisions[:len(game.boards) - 1]
    moves = [
        {"side": step["side"], "kind": "bot",
         "move": [step["chosen_move"][:2], step["chosen_move"][2:]], "elapsed_seconds": step["elapsed_seconds"]}
        for step in decisions
    ]
    payload_reason = game_end_reason(game, output)
    if exception and game.winner is None:
        result = "error"
    payload = {
        "schema_version": 1,
        "experiment_id": run_id,
        "batch_id": batch_id,
        "date": current_time(),
        "source": "observer",
        "python_version": sys.version.split()[0],
        "seed": seed,
        "players": {"attacker": attacker_id, "defender": defender_id},
        "version_hashes": {"attacker": attacker_version["sha256"], "defender": defender_version["sha256"]},
        "result": result,
        "end_reason": "exception" if exception else "timeout" if timed_out else "illegal_move" if illegal else payload_reason,
        "attacker_elapsed_seconds": attacker.elapsed,
        "defender_elapsed_seconds": defender.elapsed,
        "elapsed_wall_seconds": wall_seconds,
        "opening_id": "standard", "budget_seconds": TIME_BUDGET,
        "plies": len(moves),
        "timeout": timed_out,
        "illegal_move": illegal,
        "exception": exception,
        "framework_output": output[-2000:],
        "final_board": ["".join(row) for row in game.board],
        "moves": moves, "boards": game.boards,
        "decisions": [step for step in decisions if step.get("algorithm")],
    }
    save_json(RUNS_DIR / f"{run_id}.json", payload)
    return payload


def game_end_reason(game, output):
    if game.winner == "A":
        return "king_captured"
    if game.winner == "D":
        return "king_escaped" if any(
            "K" in row if index in (0, 8) else row[0] == "K" or row[-1] == "K"
            for index, row in enumerate(game.board)
        ) else "fewer_than_two_attackers"
    return "repeated_position" if "Repeated position" in output else "no_legal_moves"


def terminal_result(game, is_attacker_turn: bool) -> str | None:
    repeated = game.compute_zobrist_hash(is_attacker_turn) in game.past_positions
    if not game.check_if_game_over(is_attacker_turn):
        return None
    if game.winner is not None:
        escaped = any(
            "K" in row if index in (0, 8) else row[0] == "K" or row[-1] == "K"
            for index, row in enumerate(game.board)
        )
        return "king_captured" if game.winner == "A" else "king_escaped" if escaped else "fewer_than_two_attackers"
    return "repeated_position" if repeated and legal_moves(game.board, is_attacker_turn) else "no_legal_moves"


def game_snapshot(session: dict) -> dict:
    turn = current_side(session)
    return {
        "id": session["id"],
        "ply": len(session["moves"]),
        "players": session["player_names"],
        "human_side": session.get("human_side"),
        "human_turn": not session["finished"] and turn not in session["bots"],
        "turn": turn,
        "finished": session["finished"],
        "result": session.get("result"),
        "end_reason": session.get("end_reason"),
        "board": ["".join(row) for row in session["game"].board],
        "moves": session["moves"],
        "decisions": session["decisions"],
        "elapsed": session["elapsed"],
        "message": session.get("message", ""),
    }


def current_side(session: dict) -> str:
    return "attacker" if session["attacker_turn"] else "defender"


def save_interactive_game(session: dict) -> None:
    game = session["game"]
    human_game = len(session["bots"]) < 2
    payload = {
        "schema_version": 1, "experiment_id": session["id"], "date": session["created_at"],
        "source": "human_game" if human_game else "interactive_match",
        "python_version": sys.version.split()[0],
        "opening_id": "standard",
        "budget_seconds": TIME_BUDGET,
        "seed": session["seed"], "version_hashes": session["version_hashes"],
        "timeout": session.get("end_reason") == "timeout",
        "illegal_move": session.get("end_reason") == "illegal_move",
        "exception": session.get("exception"),
        "players": {"attacker": session["player_names"]["attacker"], "defender": session["player_names"]["defender"]},
        "result": session.get("result", "in_progress"), "end_reason": session.get("end_reason", ""),
        "attacker_elapsed_seconds": session["elapsed"]["attacker"] if "attacker" in session["bots"] else None,
        "defender_elapsed_seconds": session["elapsed"]["defender"] if "defender" in session["bots"] else None,
        "plies": len(session["moves"]),
        "final_board": ["".join(row) for row in game.board], "decisions": session["decisions"],
        "moves": session["moves"], "human_side": session.get("human_side"), "boards": game.boards,
    }
    directory = HUMAN_GAMES_DIR if human_game else RUNS_DIR
    save_json(directory / f"{session['id']}.json", payload)


def apply_interactive_move(session: dict, move, kind: str, elapsed=None) -> bool:
    side = current_side(session)
    if not session["game"].make_move(session["attacker_turn"], move):
        return False
    step = {"side": side, "move": move, "kind": kind}
    if elapsed is not None:
        step["elapsed_seconds"] = elapsed
    session["moves"].append(step)
    session["attacker_turn"] = not session["attacker_turn"]
    if reason := terminal_result(session["game"], session["attacker_turn"]):
        winner = session["game"].winner
        session.update(finished=True, end_reason=reason,
                       result={None: "draw", "A": "attacker_win", "D": "defender_win"}[winner])
    return True


def make_bot_move(session: dict) -> None:
    side = current_side(session)
    bot = session["bots"][side]
    callback = bot.play_attacker if side == "attacker" else bot.play_defender
    board = [row[:] for row in session["game"].board]
    before_board = session["game"].boards[-1]
    before = len(getattr(bot, "decisions", []) or [])
    start = time.perf_counter()
    try:
        move = callback(board)
    except Exception:
        session["elapsed"][side] += time.perf_counter() - start
        session.update(finished=True, result="defender_win" if side == "attacker" else "attacker_win",
                       end_reason="exception", exception=traceback.format_exc(),
                       message="机器人运行时发生异常。")
        return
    elapsed = time.perf_counter() - start
    session["elapsed"][side] += elapsed
    if session["elapsed"][side] > TIME_BUDGET:
        session.update(finished=True, result="defender_win" if side == "attacker" else "attacker_win",
                       end_reason="timeout", message="机器人累计用时超过 60 秒。")
        return
    if not valid_move_shape(move) or not apply_interactive_move(session, move, "bot", elapsed):
        session["finished"] = True
        session["result"] = "defender_win" if side == "attacker" else "attacker_win"
        session["end_reason"] = "illegal_move"
        session["message"] = f"机器人返回非法走法：{move}"
        return
    bot_records = getattr(bot, "decisions", []) or []
    decision = dict(bot_records[-1]) if len(bot_records) > before and isinstance(bot_records[-1], dict) else {}
    decision.update({
        "ply": len(session["moves"]), "side": side,
        "board": before_board,
        "chosen_move": [move[0][0], move[0][1], move[1][0], move[1][1]],
        "elapsed_seconds": elapsed,
    })
    if decision.get("algorithm"):
        session["decisions"].append(decision)
    session["message"] = f"机器人走了 {move[0]} → {move[1]}，用时 {elapsed:.2f} 秒。"


def serve_human_turn(session: dict) -> None:
    if not session["finished"] and current_side(session) in session["bots"]:
        make_bot_move(session)
