"""离线监督走法排序训练器（Python 3.9 + PyTorch 2.3.1 CUDA）。

范围刻意收小：一个**线性 listwise 排序器**（14 个手写特征），导出纯 JSON 权重，
供 Python 3.12（无 torch / 无 numpy）的机器人用标准库加载。不做卷积策略网——
课程门槛是净得分率，先让"可执行 + 可核对"的链路跑通，再谈更大模型。

数据只来自**真实棋谱**（`data/runs/*.json` 或显式路径 / glob）：
  * 只收 ``completed_depth == --depth`` 的决策；
  * 标签只取**同层** ``bound == "EXACT"`` 的候选；
  * 额外接受"同层复搜 EXACT"：``root_sampling.researched`` 里 ``bound == "EXACT"``
    且窗口能证明精确（``alpha < value < beta``）的条目，其余一律拒绝；
  * 少于 2 个 EXACT 候选的决策没有排序信号，跳过并计数。

按开局分组切分：组键优先取记录的 ``opening.d4_canonical_hash``，退化为
``opening_id``。组内做 D4 增广（8 个变换同时作用于棋盘与走法），每个变换都先
用课程裁判验证走法合法；任一项不合法就丢掉该增广并计数。组边界不可跨越。

用法（3.9 环境）::

    py -3.9 tools/ml/train_ordering.py --runs "data/runs/*.json" --depth 6 \
        --out bots/versions/zdh-v4-ml/teamxx_weights.json
    py -3.9 tools/ml/train_ordering.py --runs data/runs/batch-s3-*.json \
        --depth 6 --min-samples 300 --epochs 40 --seed 20261203

退出码：0 训练并导出；2 数据不足拒绝训练；1 其它错误。
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "required_files"))
from Tablut import Tablut  # noqa: E402  (课程裁判：合法性校验的唯一依据)

try:                                    # 训练环境需要 torch；导入失败要给出清楚提示
    import torch
    import torch.nn.functional as F
except Exception:                       # noqa: BLE001 - 可能是 ImportError 或 CUDA 初始化
    torch = None
    F = None

BOARD_SIZE = 9
N_SQUARES = 81
CENTER = 40
EMPTY, CASTLE, ATTACKER, DEFENDER, KING = 0, 1, 2, 3, 4
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))

ROWS = tuple(i // BOARD_SIZE for i in range(N_SQUARES))
COLS = tuple(i % BOARD_SIZE for i in range(N_SQUARES))
EDGE = tuple(ROWS[i] == 0 or ROWS[i] == BOARD_SIZE - 1
             or COLS[i] == 0 or COLS[i] == BOARD_SIZE - 1 for i in range(N_SQUARES))
EDGE_DIST = tuple(min(ROWS[i], COLS[i], BOARD_SIZE - 1 - ROWS[i], BOARD_SIZE - 1 - COLS[i])
                  for i in range(N_SQUARES))
NEAR_CASTLE = tuple((ROWS[i] == 4 and 2 < COLS[i] < 6) or (COLS[i] == 4 and 2 < ROWS[i] < 6)
                    for i in range(N_SQUARES))
NEIGH = []
NEIGH2 = []
for _sq in range(N_SQUARES):
    _r, _c = ROWS[_sq], COLS[_sq]
    _n, _n2 = [], []
    for _dr, _dc in DIRS:
        _r1, _c1 = _r + _dr, _c + _dc
        _r2, _c2 = _r + 2 * _dr, _c + 2 * _dc
        _n.append(_r1 * BOARD_SIZE + _c1 if 0 <= _r1 < BOARD_SIZE and 0 <= _c1 < BOARD_SIZE else -1)
        _n2.append(_r2 * BOARD_SIZE + _c2 if 0 <= _r2 < BOARD_SIZE and 0 <= _c2 < BOARD_SIZE else -1)
    NEIGH.append(tuple(_n))
    NEIGH2.append(tuple(_n2))
NEIGH = tuple(NEIGH)
NEIGH2 = tuple(NEIGH2)

# 特征契约：必须与 bots/versions/zdh-v4-ml/TeamXX.py 的 FEATURE_NAMES 完全一致，
# 机器人加载权重时会逐项核对，不一致就关闭排序。
FEATURE_NAMES = (
    'cap', 'cap_king', 'from_edge', 'to_edge', 'edge_delta',
    'from_king', 'to_king', 'king_delta', 'support', 'enemy_adj',
    'rim', 'near_castle', 'is_king', 'is_defender',
)

TRANSFORMS = (
    ('identity', lambda r, c: (r, c)),
    ('rot90', lambda r, c: (c, BOARD_SIZE - 1 - r)),
    ('rot180', lambda r, c: (BOARD_SIZE - 1 - r, BOARD_SIZE - 1 - c)),
    ('rot270', lambda r, c: (BOARD_SIZE - 1 - c, r)),
    ('mirror_rows', lambda r, c: (BOARD_SIZE - 1 - r, c)),
    ('mirror_cols', lambda r, c: (r, BOARD_SIZE - 1 - c)),
    ('transpose', lambda r, c: (c, r)),
    ('anti_transpose', lambda r, c: (BOARD_SIZE - 1 - c, BOARD_SIZE - 1 - r)),
)


# ---------------------------------------------------------------------------
# 棋盘与特征（与机器人同一套公式，改动必须两边同步）
# ---------------------------------------------------------------------------

def decode(rows):
    if not isinstance(rows, list) or len(rows) != BOARD_SIZE:
        return None
    codes = []
    for row in rows:
        if not isinstance(row, str) or len(row) != BOARD_SIZE:
            return None
        for char in row:
            code = {'.': EMPTY, 'X': CASTLE, 'A': ATTACKER, 'D': DEFENDER, 'K': KING}.get(char)
            if code is None:
                return None
            codes.append(code)
    return codes


def king_square(codes):
    for index in range(N_SQUARES):
        if codes[index] == KING:
            return index
    return -1


def capture_potential(board, t, code):
    """与搜索排序里同一个捕获估计（不是裁判的精确吃子）。"""
    count = 0
    for d in range(4):
        n = NEIGH[t][d]
        n2 = NEIGH2[t][d]
        if n < 0 or n2 < 0:
            continue
        victim = board[n]
        if code == ATTACKER:
            if victim == DEFENDER:
                support = board[n2]
                if support == ATTACKER or support == CASTLE or (support == KING and n2 == CENTER):
                    count += 1
            elif victim == KING:
                count += 3
        elif victim == ATTACKER:
            support = board[n2]
            if support == DEFENDER or support == KING or support == CASTLE:
                count += 1
    return count


def features(board, side, ks, move):
    start, target = move
    code = board[start]
    cap = capture_potential(board, target, code)
    if ks >= 0:
        king_row, king_col = ROWS[ks], COLS[ks]
        from_king = abs(ROWS[start] - king_row) + abs(COLS[start] - king_col)
        to_king = abs(ROWS[target] - king_row) + abs(COLS[target] - king_col)
    else:
        from_king = to_king = 0
    support = 0
    enemy = 0
    for nb in NEIGH[target]:
        if nb < 0:
            continue
        cell = board[nb]
        if cell == EMPTY or cell == CASTLE:
            continue
        if (cell == ATTACKER) == side:
            support += 1
        else:
            enemy += 1
    return (
        cap / 3.0,
        1.0 if cap >= 3 else 0.0,
        EDGE_DIST[start] / 8.0,
        EDGE_DIST[target] / 8.0,
        (EDGE_DIST[start] - EDGE_DIST[target]) / 8.0,
        from_king / 16.0,
        to_king / 16.0,
        (from_king - to_king) / 16.0,
        support / 4.0,
        enemy / 4.0,
        1.0 if EDGE[target] else 0.0,
        1.0 if NEAR_CASTLE[target] else 0.0,
        1.0 if code == KING else 0.0,
        1.0 if code == DEFENDER else 0.0,
    )


# ---------------------------------------------------------------------------
# 棋谱解析
# ---------------------------------------------------------------------------

def flat_move(value):
    """``[[r, c], [r, c]]`` 或 ``[sr, sc, er, ec]`` -> ``(sr, sc, er, ec)``."""
    if not isinstance(value, (list, tuple)):
        return None
    if len(value) == 4 and all(type(item) is int for item in value):
        return (value[0], value[1], value[2], value[3])
    if len(value) == 2 and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in value):
        return (value[0][0], value[0][1], value[1][0], value[1][1])
    return None


def referee_accepts(referee, rows, side, move):
    """用课程裁判验证一步合法（D4 增广逐项校验用）。"""
    referee.board = [list(row) for row in rows]
    referee.rounds_played = 0
    referee.winner = None
    referee.past_positions = []
    return referee.make_move(side, [[move[0], move[1]], [move[2], move[3]]])


def exact_candidates(decision, depth):
    """同层 EXACT 候选 ``{move: score}``；含通过窗口核验的同层复搜 EXACT。"""
    found = {}
    for candidate in decision.get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        if candidate.get("depth") != depth or candidate.get("bound") != "EXACT":
            continue
        move = flat_move(candidate.get("move"))
        score = candidate.get("score")
        if move is None or type(score) is not int:
            continue
        found[move] = int(score)
    sampling = decision.get("root_sampling") or {}
    for entry in sampling.get("researched") or []:
        if not isinstance(entry, dict) or entry.get("bound") != "EXACT":
            continue
        window = entry.get("window")
        value = entry.get("value")
        move = flat_move(entry.get("move"))
        if move is None or type(value) is not int or not isinstance(window, list) or len(window) != 2:
            continue
        alpha, beta = window
        if type(alpha) is not int or type(beta) is not int:
            continue
        if not (alpha < value < beta):
            # 窗口不能证明精确（fail-low / fail-high），不当作标签
            continue
        found[move] = int(value)
    return found


def collect(files, depth, stats, versions):
    samples = []
    for path in files:
        try:
            run = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            stats["bad_files"] += 1
            continue
        if not isinstance(run, dict):
            stats["bad_files"] += 1
            continue
        stats["files"] += 1
        if run.get("timeout") or run.get("illegal_move") or run.get("exception") or run.get("result") == "error":
            continue
        players = run.get("players") or {}
        opening = run.get("opening") or {}
        group = (opening.get("d4_canonical_hash") if isinstance(opening, dict) else None) \
            or run.get("opening_id") or "standard"
        for decision in run.get("decisions") or []:
            if not isinstance(decision, dict):
                continue
            stats["decisions"] += 1
            if decision.get("completed_depth") != depth:
                continue
            stats["depth_hit"] += 1
            rows = decision.get("board")
            codes = decode(rows)
            if codes is None:
                stats["bad_board"] += 1
                continue
            who = decision.get("side")
            if who not in ("attacker", "defender"):
                stats["bad_side"] += 1
                continue
            if versions and players.get(who) not in versions:
                continue
            side = who == "attacker"
            scored = exact_candidates(decision, depth)
            stats["exact_candidates"] += len(scored)
            if len(scored) < 2:
                stats["no_signal"] += 1
                continue
            # Candidates in the record are *sorted by score*, so their order would
            # leak the label.  Re-order them by a deterministic move key instead:
            # the ranking task then really is "which move does the search prefer".
            moves = sorted(scored)
            scores = [scored[move] for move in moves]
            target = max(range(len(moves)), key=lambda index: (scores[index], -index))
            samples.append({"group": str(group), "rows": [str(row) for row in rows],
                            "side": side, "moves": moves, "scores": scores,
                            "target": target})
            stats["samples"] += 1
    return samples


# ---------------------------------------------------------------------------
# D4 增广
# ---------------------------------------------------------------------------

def transform_rows(rows, func):
    grid = [["."] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    for row in range(BOARD_SIZE):
        for column in range(BOARD_SIZE):
            target_row, target_col = func(row, column)
            grid[target_row][target_col] = rows[row][column]
    return ["".join(line) for line in grid]


def d4_augment(samples, referee, stats):
    out = []
    for sample in samples:
        for name, func in TRANSFORMS:
            rows = transform_rows(sample["rows"], func)
            moves = []
            legal = True
            for sr, sc, er, ec in sample["moves"]:
                from_row, from_col = func(sr, sc)
                to_row, to_col = func(er, ec)
                move = (from_row, from_col, to_row, to_col)
                if not referee_accepts(referee, rows, sample["side"], move):
                    legal = False
                    break
                moves.append(move)
            if not legal:
                stats["d4_rejected"] += 1
                continue
            codes = decode(rows)
            if codes is None:
                stats["d4_rejected"] += 1
                continue
            stats["d4_checked"] += 1
            out.append({"group": sample["group"], "rows": rows, "side": sample["side"],
                        "moves": moves, "scores": list(sample["scores"]),
                        "target": sample["target"], "transform": name})
    return out


# ---------------------------------------------------------------------------
# 训练与导出
# ---------------------------------------------------------------------------

class LinearRanker(torch.nn.Module if torch is not None else object):
    """``score(move) = bias + w . phi(position, move)``，参数少、可导出 JSON。"""

    def __init__(self, n_features):
        if torch is None:
            raise RuntimeError("torch is not available")
        super().__init__()
        self.linear = torch.nn.Linear(n_features, 1)
        torch.nn.init.zeros_(self.linear.weight)
        torch.nn.init.zeros_(self.linear.bias)

    def forward(self, features):
        return self.linear(features).squeeze(-1)


def build_tensors(samples, device):
    tensors = []
    for sample in samples:
        codes = decode(sample["rows"])
        ks = king_square(codes)
        vectors = [
            list(features(codes, sample["side"], ks,
                          (sr * BOARD_SIZE + sc, er * BOARD_SIZE + ec)))
            for sr, sc, er, ec in sample["moves"]
        ]
        tensors.append((torch.tensor(vectors, dtype=torch.float32, device=device),
                        torch.tensor([sample["target"]], dtype=torch.long, device=device)))
    return tensors


def top1(tensors, model):
    if not tensors:
        return None
    correct = 0
    with torch.no_grad():
        for features_tensor, target_tensor in tensors:
            predicted = int(torch.argmax(model(features_tensor)).item())
            correct += int(predicted == int(target_tensor.item()))
    return correct / len(tensors)


def nonzero_ones(tensors):
    """数据里有几个决策的目标不是第一个候选（有信号的比例）。"""
    if not tensors:
        return 0.0
    moved = 0
    for _features, target in tensors:
        moved += int(int(target.item()) != 0)
    return moved / len(tensors)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True,
                        help="棋谱文件路径或 glob（如 data/runs/*.json）")
    parser.add_argument("--depth", type=int, required=True,
                        help="只收该 completed_depth 的决策")
    parser.add_argument("--out", type=Path, required=True, help="导出的 JSON 权重路径")
    parser.add_argument("--min-samples", type=int, default=200)
    parser.add_argument("--min-groups", type=int, default=3)
    parser.add_argument("--versions", nargs="+", help="只用指定版本的决策生成标签")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--no-d4", action="store_true", help="关闭 D4 增广（消融用）")
    parser.add_argument("--val-groups", type=float, default=0.1)
    parser.add_argument("--test-groups", type=float, default=0.1)
    args = parser.parse_args(argv)
    if not (args.val_groups > 0 and args.test_groups > 0
            and args.val_groups + args.test_groups < 1):
        parser.error("验证、测试比例必须大于零，且合计小于一")

    if torch is None:
        print("torch 未安装或不可用：本脚本需要 Python 3.9 + PyTorch 2.3.1。", file=sys.stderr)
        return 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    files = []
    for pattern in args.runs:
        matches = sorted(glob.glob(pattern))
        if matches:
            files.extend(matches)
        elif Path(pattern).is_file():
            files.append(pattern)
    files = sorted(set(files))
    if not files:
        print(json.dumps({"ok": False, "reason": "no_files", "patterns": args.runs},
                         ensure_ascii=False), file=sys.stderr)
        return 2

    stats = {"files": 0, "bad_files": 0, "decisions": 0, "depth_hit": 0,
             "bad_board": 0, "bad_side": 0, "no_signal": 0, "exact_candidates": 0,
             "samples": 0, "d4_checked": 0, "d4_rejected": 0}
    samples = collect(files, args.depth, stats, set(args.versions or []))
    raw_samples = len(samples)
    if samples and not args.no_d4:
        referee = Tablut()
        samples = d4_augment(samples, referee, stats)

    groups = sorted({sample["group"] for sample in samples})
    stats["groups"] = len(groups)
    summary = {**stats, "ok": False, "depth": args.depth, "files": len(files),
               "samples_raw": raw_samples, "samples": len(samples),
               "group_count": len(groups), "groups": groups[:20]}
    if raw_samples < args.min_samples or len(groups) < args.min_groups:
        summary["reason"] = "insufficient_data"
        summary["need"] = {"samples": args.min_samples, "groups": args.min_groups}
        print(json.dumps(summary, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2

    rng = random.Random(args.seed)
    shuffled = list(groups)
    rng.shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * args.val_groups)))
    test_count = max(1, int(round(len(shuffled) * args.test_groups)))
    val_groups = set(shuffled[:val_count])
    test_groups = set(shuffled[val_count:val_count + test_count])
    train = [sample for sample in samples if sample["group"] not in val_groups | test_groups]
    val = [sample for sample in samples if sample["group"] in val_groups]
    test = [sample for sample in samples if sample["group"] in test_groups]
    if not train or not val or not test:
        summary["reason"] = "degenerate_split"
        print(json.dumps(summary, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2

    torch.manual_seed(args.seed)
    model = LinearRanker(len(FEATURE_NAMES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    train_tensors = build_tensors(train, device)
    val_tensors = build_tensors(val, device)
    test_tensors = build_tensors(test, device)
    for epoch in range(args.epochs):
        total = 0.0
        for features_tensor, target_tensor in train_tensors:
            optimizer.zero_grad()
            loss = F.cross_entropy(model(features_tensor).unsqueeze(0), target_tensor)
            loss.backward()
            optimizer.step()
            total += float(loss.item())
        if (epoch + 1) % max(1, args.epochs // 5) == 0:
            print("epoch %d loss %.4f" % (epoch + 1, total / max(1, len(train_tensors))),
                  file=sys.stderr)

    weights = [float(value) for value in model.linear.weight.detach().cpu().reshape(-1)]
    bias = float(model.linear.bias.detach().cpu().reshape(-1)[0])
    val_top1 = top1(val_tensors, model)
    test_top1 = top1(test_tensors, model)
    payload = {
        "schema": 1,
        "feature_names": list(FEATURE_NAMES),
        "weights": [round(value, 6) for value in weights],
        "bias": round(bias, 6),
        "meta": {
            "trained_by": "tools/ml/train_ordering.py",
            "depth": args.depth,
            "seed": args.seed,
            "epochs": args.epochs,
            "lr": args.lr,
            "samples_train": len(train),
            "samples_val": len(val),
            "samples_test": len(test),
            "groups_train": len(groups) - len(val_groups) - len(test_groups),
            "groups_val": len(val_groups),
            "groups_test": len(test_groups),
            "val_top1": None if val_top1 is None else round(val_top1, 4),
            "test_top1": None if test_top1 is None else round(test_top1, 4),
            "train_target_moved": round(nonzero_ones(train_tensors), 4),
            "d4": not args.no_d4,
            "d4_checked": stats["d4_checked"],
            "d4_rejected": stats["d4_rejected"],
            "torch": torch.__version__,
            "device": str(device),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    summary.update({"ok": True, "out": str(args.out), "reason": None,
                    "samples_raw": stats["samples"],
                    "samples_train": len(train), "samples_val": len(val), "samples_test": len(test),
                    "val_top1": payload["meta"]["val_top1"],
                    "test_top1": payload["meta"]["test_top1"],
                    "train_target_moved": payload["meta"]["train_target_moved"]})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
