"""Run matches with the course engine and capture accepted moves.

Multi-opening support (docs/zdh-v4-plan.md §3.1):

* ``RecordedTablut.apply_opening`` replays a stored opening through the
  *unmodified* referee, so ``past_positions``/``rounds_played`` carry the
  initial position and every intermediate repetition candidate;
* ``play_game(..., opening=...)`` keeps the opening out of both bots' clocks,
  records it as prefix moves with ``kind="opening"`` and still leaves
  ``plies == len(moves)`` true, which is what ``experiments/analyze.py`` needs;
* ``load_bot`` gives the bot its own seed (``set_seed`` first, then the legacy
  ``module.random`` injection) and hands an optional ``load_opening_history``
  hook the real prefix.
"""

import contextlib
import copy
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
    """Load a bot version and give it its own seed stream.

    Seed priority (plan §3.1.3): ``player.set_seed(seed)`` wins.  Only bots
    without that method keep the historical behaviour of replacing a module
    level ``random`` *before* the player is built.  The global ``random`` and
    the Zobrist generator are never touched.
    """
    module_path = (VERSIONS_DIR / version["path"]).resolve()
    module_name = f"tablut_bot_{version['id'].replace('-', '_')}_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load bot module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    modern = seed is not None and hasattr(getattr(module, "Player", None), "set_seed")
    if not modern and hasattr(module, "random"):
        module.random = random.Random(seed)
    player = module.Player()
    if modern:
        player.set_seed(seed)
    return player


def opening_moves(opening) -> list:
    """Opening moves in the referee's ``[[sr, sc], [er, ec]]`` form."""
    if not opening:
        return []
    moves = []
    for move in opening.get("moves") or []:
        if len(move) == 4 and all(type(value) is int for value in move):
            moves.append([[move[0], move[1]], [move[2], move[3]]])
        elif len(move) == 2 and all(len(point) == 2 for point in move):
            moves.append([[move[0][0], move[0][1]], [move[1][0], move[1][1]]])
        else:
            raise ValueError(f"Invalid opening move: {move!r}")
    return moves


def opening_payload(opening) -> dict:
    """Normalised opening metadata: id, plies, moves, side to move, hash, seed."""
    moves = opening_moves(opening)
    opening = opening or {}
    return {
        "opening_id": str(opening.get("opening_id") or "standard"),
        "plies": len(moves),
        "moves": moves,
        "side_to_move": "attacker" if len(moves) % 2 == 0 else "defender",
        "d4_canonical_hash": opening.get("d4_canonical_hash"),
        "opening_seed": opening.get("opening_seed"),
    }


def attach_opening_history(bot, opening) -> bool:
    """Call ``bot.load_opening_history`` when the bot offers it.

    The bot derives its own keys: its Zobrist is not the referee's, so handing
    it the move list (not our hashes) is the only correct way to keep both
    repetition histories exact.  Bots without the hook keep working - they just
    cannot score a repeat of a pre-opening position as a draw.
    """
    hook = getattr(bot, "load_opening_history", None)
    if not callable(hook) or not opening or not opening.get("moves"):
        return False
    hook(dict(opening))
    return True


def valid_move_shape(move):
    return isinstance(move, (list, tuple)) and len(move) == 2 and all(
        isinstance(point, (list, tuple)) and len(point) == 2
        and all(type(value) is int and 0 <= value < 9 for value in point)
        for point in move
    )


def build_proxy(version: dict, side: str, ordered_decisions: list[dict], seed: int,
                opening: dict | None = None, ply_offset: int = 0):
    bot = load_bot(version, seed)
    attach_opening_history(bot, opening)

    class Proxy:
        def __init__(self):
            self.elapsed = 0.0
            self.exception = None
            self.seed = seed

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
                "ply": ply_offset + len(ordered_decisions) + 1,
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
    """Course referee that records every accepted board.

    ``apply_opening`` drives ``Tablut.make_move``/``check_if_game_over``
    directly, so an opening leaves exactly the state a real game would have:
    the referee hash list starts at the standard position, each half-move is
    appended with the side to move that follows it, and ``rounds_played``
    counts the opening plies.  Nothing here re-implements a rule.
    """

    def __init__(self, after_move=None):
        super().__init__()
        self.boards = [["".join(row) for row in self.board]]
        self.after_move = after_move
        self.opening_moves = []
        self._replaying_opening = False

    def make_move(self, is_attacker, moves):
        accepted = super().make_move(is_attacker, moves)
        if accepted:
            self.boards.append(["".join(row) for row in self.board])
            if self.after_move and not self._replaying_opening:
                self.after_move(self.boards[-1])
        return accepted

    def apply_opening(self, opening) -> int:
        """Replay a stored opening; returns the number of plies applied."""
        if self.opening_moves:
            raise RuntimeError("An opening was already applied to this game")
        moves = opening_moves(opening)
        self.winner = None
        self.past_positions = [self.compute_zobrist_hash(True)]
        if not moves:
            return 0
        self._replaying_opening = True
        try:
            for index, move in enumerate(moves):
                attacker = index % 2 == 0
                if not Tablut.make_move(self, attacker, move):
                    raise ValueError(f"Illegal opening move at ply {index + 1}: {move!r}")
                self.boards.append(["".join(row) for row in self.board])
                captured = io.StringIO()
                with contextlib.redirect_stdout(captured):
                    over = Tablut.check_if_game_over(self, not attacker)
                if over:
                    raise ValueError(
                        f"Opening ends the game at ply {index + 1} (winner={self.winner!r})")
                self.opening_moves.append((attacker, move))
        finally:
            self._replaying_opening = False
        if self.after_move:
            self.after_move(self.boards[-1])
        return len(self.opening_moves)

    def play(self, attacker_player, defender_player):
        if not self.opening_moves:
            return super().play(attacker_player, defender_player)
        return play_recorded(self, attacker_player, defender_player)


def play_recorded(game, attacker_player, defender_player):
    """The referee's own loop with the opening already replayed.

    ``Tablut.play`` seeds ``past_positions`` itself, so an opening cannot be
    applied before calling it.  This loop mirrors ``Tablut.play`` line by line -
    same order, same messages, same clock accounting, same precedence - and
    ``tests/test_v4_openings.py`` diffs it against the referee on a full
    scripted game, so a referee change cannot silently desynchronise this copy.
    """
    attacker = len(game.opening_moves) % 2 == 0
    remaining = {True: TIME_BUDGET, False: TIME_BUDGET}
    callbacks = {True: attacker_player.play_attacker, False: defender_player.play_defender}
    labels = {True: "Attackers", False: "Defenders"}
    rounds_played = 0
    first_in_round = attacker
    if not game.past_positions:
        game.past_positions = [game.compute_zobrist_hash(attacker)]

    while True:
        if attacker == first_in_round:
            rounds_played += 1
        board = copy.deepcopy(game.board)
        start_time = time.time()
        try:
            move = callbacks[attacker](board)
        except Exception:
            print(f"Exception caught for {labels[attacker]}!")
            game.winner = 'D' if attacker else 'A'
            break
        remaining[attacker] -= time.time() - start_time
        if remaining[attacker] < 0:
            print(f"{labels[attacker]} exceeded time limit!")
            game.winner = 'D' if attacker else 'A'
            break
        if not game.make_move(attacker, move):
            print(f"Illegal move by {labels[attacker]}!")
            game.winner = 'D' if attacker else 'A'
            break
        attacker = not attacker
        if game.check_if_game_over(attacker):
            break

    if game.winner == 'A':
        print("Game over, Attackers won!")
    elif game.winner == 'D':
        print("Game over, Defenders won!")
    else:
        print("Game over, it is draw, no winner!")
    print("Rounds played: " + str(rounds_played))


def play_game(attacker_id: str, defender_id: str, seed: int, batch_id: str, run_id: str,
              watch_live=False, opening=None, attacker_seed=None, defender_seed=None) -> dict:
    """Play one game; ``opening`` is optional and never counted as bot time."""
    attacker_version = resolve_version(attacker_id)
    defender_version = resolve_version(defender_id)
    opening = opening_payload(opening)
    opening_plies = opening["plies"]
    decisions = []
    attacker = build_proxy(attacker_version, "attacker", decisions,
                           seed ^ 0xA77AC if attacker_seed is None else attacker_seed,
                           opening, ply_offset=opening_plies)
    defender = build_proxy(defender_version, "defender", decisions,
                           seed ^ 0xD3F3D if defender_seed is None else defender_seed,
                           opening, ply_offset=opening_plies)
    def publish(board):
        step = decisions[-1] if decisions else None
        save_json(BATCHES_DIR / f"{batch_id}.live", {"board": board, "step": step})

    game = RecordedTablut(publish if watch_live else None)
    if watch_live:
        publish(game.boards[0])
    game.apply_opening(opening)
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
    decisions = decisions[:len(game.boards) - 1 - opening_plies]
    opening_steps = [
        {"side": "attacker" if index % 2 == 0 else "defender", "kind": "opening",
         "move": move, "elapsed_seconds": None}
        for index, move in enumerate(opening["moves"])
    ]
    moves = opening_steps + [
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
        "bot_seeds": {"attacker": attacker.seed, "defender": defender.seed},
        "seeds": {"opening_seed": opening["opening_seed"],
                  "attacker_bot_seed": attacker.seed,
                  "defender_bot_seed": defender.seed},
        "players": {"attacker": attacker_id, "defender": defender_id},
        "version_hashes": {"attacker": attacker_version["sha256"], "defender": defender_version["sha256"]},
        "result": result,
        "end_reason": "exception" if exception else "timeout" if timed_out else "illegal_move" if illegal else payload_reason,
        "fault_category": "exception" if exception else "timeout" if timed_out else "illegal_move" if illegal else "clean",
        "attacker_elapsed_seconds": attacker.elapsed,
        "defender_elapsed_seconds": defender.elapsed,
        "elapsed_wall_seconds": wall_seconds,
        "opening_id": opening["opening_id"],
        "opening_plies": opening_plies,
        "opening": {"id": opening["opening_id"], "plies": opening_plies,
                    "side_to_move": opening["side_to_move"],
                    "opening_seed": opening["opening_seed"],
                    "d4_canonical_hash": opening["d4_canonical_hash"]},
        "budget_seconds": TIME_BUDGET,
        "rounds_played": game.rounds_played,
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
        "opening_plies": 0,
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
