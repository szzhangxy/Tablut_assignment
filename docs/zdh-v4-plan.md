# JC4004 Tablut《zdh-v4 下一代机器人研发与训练计划》

> 版本：v1.0（2026-12-03 制定）
> 主责：棋类引擎 / 机器学习 / 实验设计
> 适用范围：`D:/homework/计算智能/jc4004`，Python 3.12 9×9 Tablut 课程机器人
> 课程截止：2026-12-14 23:00（北京时间）
>
> **图例约定**：文中明确标注 `[已核实事实]`（源自仓库只读查证）、`[待验证假设]`（需在指定阶段通过命令或实验核实）与 `[工程决策]`（负责人拍板的默认路线与阈值）。

---

## 1. 一页决策摘要

### 1.1 总体结论

在距离课程截止（**2026-12-14 23:00 北京时间**，共 11 天）的窗口内，**`zdh-v4` 采用"纯搜索优先交付 + 轻量监督排序增强 + 可选 RL 冲刺"的双轨渐进路线**。任何阶段中断，系统都必须拥有一个已通过 60 秒规则、多开局评测和回归测试的可提交版本。

### 1.2 V4 首发必含内容（Core Release，纯 Python 标准库，CPU 可直接提交）

1. **多开局与严格实验基建（模块 A）**：构建合法、去重、覆盖攻守压力的开局库（`openings.json`），彻底拆分 `opening_seed` / `bot_seed` / `train_seed`，修复 `matches.py` / `arena.py` 硬编码 `"standard"` 的问题，并在决策遥测中明确区分 `EXACT / LOWER / UPPER` 分数口径。
2. **分阶段走法排序与动态时间控制（模块 C1）**：针对"排序占剖析耗时约 70%"的问题，将全量排序改造为 `TT 最佳着 -> 立即胜负 -> 必防/吃子（按 MVV/LVA 类潜力）-> Killer/History -> 静着` 的懒惰/分阶段生成器；增加每层耗时/节点遥测与下一层耗时预测，支持软停时与硬截止。
3. **根节点安全有界随机性（模块 B）**：在完成精确复搜（有界 Re-search）确认候选真实分差后，仅在开局/均势安全窗口内对**真同分或极小分差（≤ Δ_safe）**且通过 1-ply/2-ply 战术安全检查的着法做有界抽样，解决 112 局仅有 8 条棋谱的退化问题。
4. **攻守不对称阶段评价（模块 C2）**：保留单一核心与统一视角，但引入阶段因子（Phase）与角色条件特征——攻方强化封锁逃路、封路子支援与收网时机；守方强化王的逃生通道、可承受一次应对的出口及双逃路防同时封堵。

### 1.3 实验性功能与训练升级的合入条件（Gated Upgrades）

| 升级项 | 默认状态 | 合入 V4 最终提交的硬性条件 | 失败/超时回退 |
| :--- | :--- | :--- | :--- |
| **D. 对手画像** | 可关闭开关（默认 `off` 用于基线对比） | 1. 仅用当前棋盘与历史走法，零标签泄露；<br>2. 对抗受控原型与历史池，**开启相比关闭净得分率 ≥ +2.0% 且误分类/风格突变场景不低于基线 -1.0%**；<br>3. 单步额外耗时 ≤ 0.5 ms。 | 保持开关 `off` 或从发布版移除，零风险。 |
| **E1. 监督走法排序小模型（PyTorch）** | 仅在根节点/浅层排序启用 | 1. 在 Python 3.12 课程环境（CPU 或已验证 CUDA）下正常加载与推理；<br>2. 含模型加载与推理的整局 P95 用时 ≤ 45 s（最大值 < 54 s），**净对局得分率相对纯搜索 V4 基线 ≥ +2.5%**；<br>3. 权重缺失时自动无缝退回纯搜索排序。 | 提交纯搜索版 `zdh-v4-search`。 |
| **E2. 自对弈强化学习（RL）** | 仅在 E1 通过且距截止 ≥ 4 天时启动 | 1. 吞吐预实验证明本地 RTX 4060 8 GB + 多进程能跑通自对弈闭环；<br>2. 相对 E1 或纯搜索基线在独立多开局测试集上**得分率 ≥ +3.0%** 且无超时/非法步回归。 | 保留 E1 监督版或纯搜索版。 |

---

## 2. 已核实事实、待查项、关键风险与验证办法

### 2.1 已核实事实 `[已核实事实]`

1. **裁判核心规则（`jc4004/required_files/Tablut.py`）**：
   - **预算与哈希**：`TIME_BUDGET = 60.0`（L7），`ZOBRIST_SEED = 42`（L8），`past_positions` 在 `play()` 初始化时已写入初始攻方局面（L257）。
   - **终局判定优先级（`check_if_game_over`, L174-246）**：① 王在任意边界格（`row/col in {0, 8}`）→ 守方胜；② 棋盘无王 → 攻方胜；③ 攻方棋子数 < 2 → 守方胜；④ 当前行动方无合法步 → 和棋（`winner = None`）；⑤ 当前局面含行动方 Zobrist 哈希首次重复 → 和棋。**注：胜负判定严格优先于无步/重复和棋。**
   - **城堡 `'X'` 与特殊吃子（`make_move` L144-169, `test_captures` L62-113）**：
     - 棋子可穿越空城堡 `'X'`，但终点必须为 `'.'`（L140, L146, L150）；王离开 `(4,4)` 后原位变为 `'X'`（L159-160）。
     - `'X'` 可作为守方吃攻方、攻方吃守方，以及王在城堡或邻接格（`NEAR_CASTLE`）时四面包围的支撑格（L75, L81, L108）。
     - 王在城堡 `(4,4)` 时，若有 3 个攻方相邻，攻方夹击与王相邻的守方可吃掉该守方（L85-92）。
     - 王在非 `NEAR_CASTLE` 格时，仅需两面被 `'A'` 夹击即可被吃（L98-101，`'X'` 不会出现在非近城堡处，边界本身不支撑吃子）；王在城堡上被吃时格子变为 `'.'`（L111）。

2. **当前候选 `zdh-v3-context-search` 状态（`jc4004/bots/versions/manifest.json` & `TeamXX.py`）**：
   - `zdh-v3-classic-search` 与 `zdh-v3-context-search` 源码 SHA-256 完全一致（`8248d6e9...`），且 `zdh-v3-context-search/TeamXX.py` L73 的 `VERSION_ID` 仍写为 `'zdh-v3-classic-search'`。
   - 使用纯标准库迭代加深 Negamax Alpha-Beta，含重复历史上下文摘要 `context`、固定大小 TT、`MAX_DEPTH = 8`、`SAFETY_MARGIN = 6.0`（内部可用池 54s）、`MAX_MOVE_BUDGET = 2.5`。
   - `TeamXX.py` L1185-1196 的根节点循环对第一个走法用 `(-INF, INF)`，后续走法用 `(-INF, -alpha)`，**晚搜候选若被剪枝只得到上界（`UPPER`），但遥测直接将整数 `value` 写入 `candidates`（L1399-1401），未标记 `bound`**，导致 3,249 次决策中 2,609 次出现"并列最高分"的假象。

3. **对局器与环境（`jc4004/tools/observer/matches.py`, `server.py`, `required_files/requirements.txt`）**：
   - `load_bot` 仅在模块存在 `random` 属性时注入 `random.Random(seed)`（`matches.py` L44-45），当前 V3 未导入 `random`。
   - `arena.py` 和 `matches.py` 目前将 `opening_id` 硬编码为 `"standard"`（`arena.py` L134, `matches.py` L166）。
   - `requirements.txt` 包含 `torch==2.5.1`、`numpy==2.4.6`、`scikit-learn==1.9.0`、`numba==0.66.0`、`tensorflow==2.21.0` 等。`server.py` 支持最多 8 个 CPU 子进程（`MAX_BATCH_WORKERS = 8`）。

### 2.2 待查项与待验证假设 `[待验证假设]`

| 编号 | 待查项 / 假设 | 核实方法（只读/轻量验证命令） |
| :--- | :--- | :--- |
| **H1** | 除 `v1-telemetry` 对 `random`（60.293s，142 步）外，历史运行目录 `data/runs/` 中是否还存在其他未归档的超时或异常棋谱。 | 运行只读脚本扫描 `jc4004/data/runs/*.json` 的 `timeout`、`illegal_move`、`exception` 与 `end_reason` 字段，按版本与角色汇总。 |
| **H2** | 深度 4 开局剖析中"走法排序占 70%"是否在残局、王近边、多吃子局面中同样成立。 | 在 Stage 2 使用 `cProfile` 对 5 类代表局面（开局、中盘对攻、王外围逃逸、残局少子、重复拉锯）做固定深度 5 剖析。 |
| **H3** | 课程 Python 3.12 环境在本机是否完全缺失 CUDA 版 PyTorch，或是否可通过共享/轻量推理（如纯 NumPy 导出权重 + Python 3.12 推理）规避重新下载大包。 | 检查本机 Python 3.12 与 Python 3.9 环境的 `torch.__version__`、`torch.cuda.is_available()` 及 `pip list`；**若需下载大文件，须先向用户说明大小并获同意**。 |
| **H4** | 根节点 `batch-a6ea95bf62f5` 中 2,609 次并列最高分，剥离 `UPPER` 上界后，真实 `EXACT` 并列或分差 ≤ 15 的比例是多少。 | 在 Stage 1 完成 `bound` 标记与有界复搜后，重跑 20 局多开局遥测统计 `EXACT` 候选分布。 |

### 2.3 关键风险与对策

1. **伪并列抽样导致送王/丢势**：若未区分 `UPPER` 与 `EXACT` 直接对并列着抽样，可能选到只因剪枝而虚高的败着。→ **对策**：先修 `bound` 口径，仅对 `EXACT` 且通过战术安全检查的候选抽样。
2. **多开局引入非法历史/重复判定失真**：若开局库只传最终棋盘而不传开局前驱历史，机器人和裁判的重复局面判定会与真实开局脱节。→ **对策**：开局库保存 `moves` 序列，由裁判从初始局面逐步 `make_move` 重放至开局终点，保证 `past_positions` 与 `rounds_played` 完全一致。
3. **搜索优化破坏上下文相关 TT 正确性**：引入 PVS、选择性剪枝或阶段排序时，若误用剪枝或漏掉合法步，会导致棋力倒退或判负。→ **对策**：每项搜索优化必须单因素消融，先过固定深度节点一致性/战术题回归，再跑墙钟对弈。
4. **ML 模型在 Python 3.12 超时或权重缺失**：PyTorch 初始化或 CPU 推理过慢导致 60s 超时。→ **对策**：重初始化放 `__init__`；优先支持"PyTorch 3.9 CUDA 训练 → 纯 NumPy / ONNX / 轻量化线性-MLP 权重导出 → Python 3.12 零额外依赖推理"的备选路径。

---

## 3. 模块设计、关键接口、伪代码与拟修改文件

### 3.1 模块 A：合法开局库、种子隔离与日志协议 `[工程决策]`

1. **开局库生成与过滤规范（`experiments/openings.py` & `experiments/openings.json`）**：
   - **生成方式**：从标准初始局面出发，使用固定 `opening_seed`（如 `10000` 起），运行"浅层随机化启发式对弈"（如深度 2–3 的 V3 + 温度抽样），生成长度 **L ∈ {2, 4, 6, 8} 半回合（plies）** 的合法走法序列。
   - **过滤条件**：① 非终局（`check_if_game_over` 为 `False`）；② 双方均无 1 步直接胜着（避免开局即送王/必杀）；③ 静态评分绝对值 `|eval| ≤ 180`（过滤极端劣势开局）；④ 子力平衡（攻方 ≥ 14，守方 ≥ 7）；⑤ 行动方与标准/非标准分布均衡。
   - **对称去重（D4 群 8 种旋转/镜像）**：计算每条开局终局面的 8 种二面体群（D4：4 旋转 × 2 镜像）规范型 Zobrist 哈希（含行动方），确保开局库中**无任何两条开局在 D4 对称下同构**。
   - **分层覆盖**：首批构建 **40 个唯一开局**（1 个 `standard` + 39 个分层开局），按开局长度（2/4/6/8）、攻方主动压迫/侧翼调动/守方出王倾向分层。评估开局集在版本对比前**冻结**，严禁根据候选成绩临时挑局。
2. **回放与历史一致性**：
   - `openings.json` 每条记录包含 `opening_id`、`plies`、`moves`（`[[sr,sc],[er,ec]]` 列表）、`side_to_move`、`d4_canonical_hash`。
   - `RecordedTablut` 新增 `apply_opening(opening_moves)`：从标准初始盘面逐手调用 `make_move` 并更新 `past_positions`，确保裁判与 `Player` 的 `self._history` 均包含完整开局历史。
   - **Player 同步历史**：因为课程直接调用 `Player.play_attacker(board)` 时只传入当前 `board`（不传历史），`Player.__init__` 默认记录标准初始局面；在本地多开局测试时，提供可选的 `bot.load_opening_history(history_hashes)` 钩子（`hasattr` 调用，**不破坏课程 `Player()` 无参构造签名**）；课程实盘总是从标准开局开始，无任何兼容问题。
3. **三类种子严格拆分**：
   - `opening_seed`：决定选用哪个开局（配对测试时，交换攻守双方使用**完全相同的 `(opening_id, bot_seed)`**）。
   - `bot_seed`：由 `matches.py` 通过 `bot.set_seed(seed)`（新增标准方法，若无则回退 `module.random = random.Random(seed)`）注入独立的 `self._rng = random.Random(seed)`，**绝不触碰全局 `random` 和 Zobrist 生成器**。课程直接调用 `Player()` 时，默认 `self._rng = random.Random(0x5EED2026)`（确定性默认行为，也可通过环境变量或构造参数覆盖）。
   - `train_seed`：仅用于训练脚本的数据打乱、网络初始化与自对弈噪声。
4. **去重统计与旧棋谱兼容**：
   - 统计指标新增：`unique_openings`、`unique_prefix_6ply`、`unique_full_games`、`d4_unique_full_games`（旋转镜像去重后完整棋谱数）。
   - 旧棋谱（无 `opening_id` 或为 `"standard"`）在读取时默认映射为 `opening_id = "standard"`、`opening_plies = 0`，不破坏 `verify_records.py` 和 `observations.csv` 重建。

### 3.2 模块 B：有界随机性与根节点评分口径 `[工程决策]`

1. **分数口径修复（`EXACT` / `LOWER` / `UPPER`）**：
   - `AlphaBetaSearch.run` 根节点记录每个候选的 `(move, score, bound, depth)`。
   - 第一个走法用全窗口 `(-INF, INF)`，得到 `EXACT`。后续走法若采用宽窗 `(-INF, -alpha)` 且返回 `val <= alpha`，其真实值 ≤ val，必须标记为 `UPPER`（上界）；仅当 `val > alpha` 时为 `EXACT`（若触发 `beta` 截断则为 `LOWER`）。
   - **遥测分离**：`candidates` 列表中每项显式输出 `{"move": ..., "score": int, "bound": "EXACT"|"LOWER"|"UPPER"}`。
2. **真同分打破 vs 近似同分抽样对比**：
   - *选项 1（仅真同分打破）*：只对 `EXACT` 且分数完全相等的候选随机选一。优点是零棋力风险；缺点是连续特征微调后几乎无真同分，多样性提升有限。
   - *选项 2（有界近似同分抽样，**推荐默认**）*：在满足安全条件的前提下，对与最佳 `EXACT` 分差 ≤ Δ_safe（默认 Δ_safe = 12，约合 0.12 个兵/轻微位置差）的 `EXACT` 候选按 Softmax 抽样。
3. **安全护栏与优先级（严格由高到低）**：
   1. **立即获胜**：`find_immediate_win` 找到直接胜着 → 100% 确定性执行。
   2. **已证实胜负线**：`best_score >= MATE_BOUND`（必胜）或 `<= -MATE_BOUND`（必败，选拖延最长者）→ 100% 确定性。
   3. **唯一必防着**：仅有一个候选未触发 `is_instant_loss` 或其余候选分差 > DEFEND_MARGIN → 100% 确定性。
   4. **领先防重复和棋**：若 `best_score > LEAD_THRESHOLD`（如 +80），过滤所有会导致局面立即重复（`key in history`）的候选。
   5. **预算/阶段门控**：仅在 `ply <= 12`（开局与早期中盘）且剩余池 ≥ 15 s、完成深度 ≥ 3 时启用近似同分抽样；残局或低预算直接选最高分。
   6. **有界复搜确认**：若多个非 `EXACT` 候选在静态排序/浅层接近最佳着，且距离当前步软截止还有 > 30% 预算，允许对前 K=3 个候选做有界窗口 `[best_score - delta, best_score + 1]` 复搜以确认其真实 `EXACT` 分数；若时间不足则保留上一轮完整深度的可靠走法。

```python
# 伪代码：根节点评分口径与有界安全抽样
def select_root_move(scored_candidates, best_move, best_score, ply, pool_left, rng, delta=12, temp=6.0):
    # scored_candidates: list of (score, bound, mv), 已按上一完整深度排序
    if best_score is None or abs(best_score) >= MATE_BOUND:
        return best_move
    if ply > 12 or pool_left < 15.0:
        return best_move

    # 1. 仅保留 EXACT 且在分差阈值内的候选（上限最多 4 个）
    safe_pool = []
    for sc, bound, mv in scored_candidates:
        if bound != "EXACT":
            continue
        if best_score - sc > delta:
            continue
        # 2. 领先时不走立即重复和棋着法
        if best_score > 80 and causes_immediate_repetition(mv):
            continue
        # 3. 1-ply 安全检查（若搜索深度 < 2 或需二次确认）
        if is_instant_loss_1ply(mv):
            continue
        safe_pool.append((sc, mv))
        if len(safe_pool) >= 4:
            break

    if len(safe_pool) <= 1:
        return best_move

    # 4. 温度 Softmax 抽样
    weights = [math.exp((sc - best_score) / temp) for sc, _ in safe_pool]
    return rng.choices([mv for _, mv in safe_pool], weights=weights, k=1)[0]
```

### 3.3 模块 C：攻守切换、分阶段选步与时间优化 `[工程决策]`

1. **统一搜索树内的攻守评价设计（参考 Kyndill & Gionnino9000，按课程规则重推导）**：
   - **统一视角**：`engine.evaluate()` 始终返回**攻方视角分数**（正值利攻，负值利守），Negamax 节点根据 `side` 取反。**绝不在不同搜索层切换评分口径**，避免 Minimax 极小化极大不对称导致的水平线效应。
   - **阶段判据（Phase ∈ [0, 1]）**：依据总子力比例与王的逃逸自由度计算连续阶段值 `phase`（开局布阵 `phase ≈ 1.0` → 围网/突围中盘 → 残局 `phase ≈ 0.0`），平滑过渡权重，避免硬切换震荡。
   - **攻方特征（正分项）**：
     - 封锁逃路：`RAYS[king_sq]` 无阻挡直达边界的通道数惩罚（`OPEN_LANE`），以及攻方一步可封堵该通道的潜力（`LANE_DENY`）。
     - 封路子支援：位于王周围或通道上的攻方子是否有友军保护/构成双子不易被反吃（`SUPPORTED_BLOCKER`）。
     - 包围点占据与抓王时机：当王自由度 ≤ 2 或被逼近边线 2 格内时，从外围 `RING2` 布阵权重平滑转向 `NEAR_KING` 贴身围杀权重（参考 Gionnino9000 阶段化围网）。
   - **守方特征（负分项）**：
     - 王的安全与机动性：王的合法步数、相邻守方护卫数、是否处于 `NEAR_CASTLE`（需 4 面围杀，安全度显著高于普通格）。
     - 可承受一次应对的出口（Safe Escape Threat）：王某方向无阻挡直达边界且边界格/路径不被攻方一步反制或双杀。
     - 双逃路反同时封堵：检查王是否同时拥有 ≥ 2 条正交或反向开放通道，且不存在单个攻方着法能同时切断两条通道（例如王在 (r, c) 有上、左两条畅通边路，单步走法无法同时落在这两条射线上 → 巨大守方优势）。
   - **计算预算控制**：昂贵的"是否可被同一应手同时堵住"及"封路子支援"检查，**优先限制在根节点、静默叶子或深度 ≤ 2 的浅层节点**，以位/数组查表实现，避免全树指数膨胀。

2. **分阶段走法生成与排序（Lazy Move Picker，参考 Stockfish）**：
   - 替代当前 `order_moves` 对所有合法着全量计算 `_capture_potential` 并 `sort` 的做法，改为状态机生成器 `MovePicker`：
     1. `STAGE_TT`：若 `tt_move` 合法，直接产出（O(1)）；
     2. `STAGE_WIN_KILL`：仅检查王走边界（守方）或王邻接夹击（攻方）的立即致胜着；
     3. `STAGE_CAPTURES`：生成全部走法（仅一次 `gen_moves`），筛选出能形成夹吃或威胁王的着法并局部排序；
     4. `STAGE_KILLERS`：产出 `killer[0]`, `killer[1]`（若合法且未在前面产出）；
     5. `STAGE_QUIET`：按 `history` 得分与简易位置启发（无需 `_capture_potential` 全量循环）排序剩余静着，**若在前 4 个阶段触发 Beta 截断，STAGE_QUIET 根本无需排序！**
   - 用 `seen` 位掩码或标记避免重复产出与漏走合法步。

3. **动态停搜与时间控制**：
   - **遥测扩展**：记录每层 `depth_stats`: `[{"depth": d, "time_s": t, "nodes": n, "best_move": mv, "best_changed": bool}]`，以及 `stop_reason`（`max_depth` / `soft_timeout` / `hard_timeout` / `mate_found`）和 `partial_depth_nodes`。
   - **下一层完成时间估计**：利用上一层分支因子估计 `E[t_{d+1}] ≈ t_d × max(1.8, min(4.5, nodes_d / max(1, nodes_{d-1})))`。
   - **软停时（Soft Limit）与硬截止（Hard Limit）**：
     - `soft_deadline = start + alloc * 0.85`（若本层最佳着稳定且 `t_elapsed + E[t_{d+1}] > soft_deadline`，不再开启 `d+1` 层，直接省下时间给后续关键回合）。
     - `hard_deadline = start + min(pool_remaining, alloc * 1.35)`（仅在 `best_move` 刚发生切换或分数骤降时允许借用到 `hard_deadline`，但绝不超过剩余安全池）。
   - **测试口径区分**：排序/搜索效率消融用**固定深度/固定节点数**对比；时间控制与最终棋力用**同一墙钟预算（60s/方）**对比。
   - **PVS / 延伸 / 选择性剪枝消融顺序**（严格单因素独立验证）：
     1. *PVS（Principal Variation Search）*：根节点与内节点首个走法全窗，后续走法用零窗 `(-alpha-1, -alpha)`，失败再重搜。风险：若走法排序不够准，重搜次数增多反而变慢。
     2. *单步将杀/逃逸延伸（Check/Threat Extension）*：仅在王剩 1 条逃路或处于边线 1 格内时延伸 1 层（每条路径最多 1 次，防树爆炸）。
     3. *LMR（Late Move Reduction）*：仅对 `depth >= 3`、非吃子、非杀手、非 TT 的第 4 个之后静着降 1 层。风险：可能漏掉远距离反击，必须经独立战术题回归与 100 局对弈验证。

### 3.4 模块 D：对手画像作为可关闭实验 `[工程决策]`

1. **三种原型及可观测行为特征（仅依赖当前盘面 + 历史对手走法）**：
   - **均衡型（Balanced）**：吃子率、王推进率与封路率接近标准搜索分布。
   - **冒进型（Aggressive）**：
     - *执攻*：高频率走"直接贴王/吃守方"着法，忽视外围封锁（放弃更稳的远程封路着）。
     - *执守*：低子力保护下频繁外冲王（主动离开安全区或打开自身防线求速胜）。
   - **保守型（Conservative）**：
     - *执攻*：偏好外围拉网/加固防线，较少主动兑子或冒险贴王。
     - *执守*：极少主动动王或只走有护卫的格子，宁可被动防守也不打开潜在出口。
2. **数据过滤与防泄露**：
   - 仅统计**非必防、非唯一合理着、且合法走法数 ≥ 8** 的局面；使用 `observed_features`（吃子倾向、王距边变化、贴王距离变化、通道开放度变化）与当前盘面所有合法着均值做 Z-score 对比（结合"当时有哪些实际可选走法"）。
   - 严禁读取版本号、实验标签或未来信息。
3. **轻量贝叶斯更新与滑窗遗忘（每步 < 0.5 ms）**：
   - 先验：均匀先验 P0 = (1/3, 1/3, 1/3)（或偏向 Balanced (0.5, 0.25, 0.25)）。
   - 更新：每观察到对手一步有效过滤后的走法，计算其在三种原型下的似然度，结合衰减因子 γ = 0.85（使早期误判或对手中途转风格时能平滑回归均衡）：
     ```
     P_t(c) ∝ (P_{t-1}(c))^γ · L(move_t | c)
     ```
   - **置信度门槛**：仅当 `max_c P_t(c) >= 0.65` 且有效样本数 `N_obs >= 5` 时激活画像偏置；否则保持 `Balanced`（零偏置）。
4. **作用边界**：画像**只调整应手排序优先级与安全近似同分候选的抽样权重**，绝不篡改 Alpha-Beta 对最强应对的剪枝与终局判断。
5. **验证、开关与撤回**：通过 `use_opponent_model: bool = False` 控制；日志记录 `opp_profile_probs` 与 `opp_active_style`；用受控原型脚本（人工构造的激进/保守/中途转风格 bot）分别评估**分类准确率**与**实际棋力收益**。

### 3.5 模块 E：训练路线与 GPU 条件 `[工程决策]`

1. **两条独立可交付路线**：
   - **路线 1（纯搜索保底，必交）**：Stage 0–3 产出的 `zdh-v4-search`（纯 Python 标准库，CPU 运行，零外部权重依赖）。
   - **路线 2（监督走法排序小模型 → 自对弈 RL 增强）**：在纯搜索基线稳固后推进。
2. **最小学习试验（监督走法排序模型）**：
   - **标签定义**：从深度 6–7 的 V4 纯搜索对局中收集局面：
     - 仅使用有 `EXACT` 值的候选；若有多个 `EXACT` 并列或含 `UPPER` 未重搜走法，对最优着赋予主目标，对次优 `EXACT` 按 Softmax(score/τ) 形成软概率分布；未完成深度的残局搜索直接丢弃，不入库。
   - **数据格式与切分**：NPZ/Parquet 存储 `(board_planes[5, 9, 9], side_to_move, move_policy_target[81*81 或 factored_from_to], value_target)`。**严格按 `game_id` 与 `opening_id` 分组切分**（80% 训练 / 10% 验证 / 10% 测试），严禁同局或同 D4 对称开局跨集泄露。按攻守分别统计分布。
   - **旋转/镜像增广验证**：对样本做 D4 8 倍增广后，必须用 `Tablut.py` 规则校验增广后棋盘与目标走法合法性 100% 通过。
   - **模型结构与推理成本**：轻量级残差/深度可分离卷积或小型 MLP-Policy（输入 6×9×9 平面，输出走法先验打分，参数量 ≤ 150K）。先仅接入根节点与深度 ≥ 4 节点的走法排序。**工程决策**：支持导出为纯 NumPy 权重（`teamxx_weights.npz`）或 TorchScript，若权重缺失或加载超时则自动无缝退回纯搜索排序。
3. **自对弈强化学习（仅在监督模型通过门槛后启动）**：
   - **架构**：采用轻量 MCTS（或带价值网络的浅层 Alpha-Beta + 策略先验）在多开局池 + 历史版本池（V0/V1/V3/V4-search）中自对弈。
   - **标签与结构**：终局胜/和/负（+1, 0, -1）作为 Value 目标，搜索访问分布/根节点分差分布作为 Policy 目标；采用角色条件输入（输入平面包含 `is_attacker` 标志）或攻守双头。
   - **训练机制**：保留最近 200k–500k 局面的滑动回放缓冲（参考 TaflZero 经验：足够大的 Replay Window 比盲目加大网络更关键）；Dirichlet 噪声仅在根节点前 10 步启用；每 500 步保存 Checkpoint，通过 SPRT 或 40 局配对赛晋级；连续 3 个 Checkpoint 相对锚点无提升则触发停训。
4. **CPU 与 RTX 4060 8 GB 资源分工及吞吐预估**：
   - **CPU（多进程 `workers=4..8`）**：负责纯搜索数据生成、多开局评测与课程 3.12 环境复核。
   - **CUDA（本机 Python 3.9 + RTX 4060 8 GB）**：负责监督模型训练与 RL 批量自对弈推理/梯度更新。**在承诺大规模训练前，必须先跑 5 分钟短样本吞吐测试**，实测每秒对局数与 Python 3.12 CPU 单步推理耗时（目标：单步推理 < 1.5 ms）。

### 3.6 拟修改与新增文件清单

| 文件路径 | 职责与改动内容 |
| :--- | :--- |
| `experiments/openings.py` & `experiments/openings.json` *(新增)* | 合法开局生成、D4 对称去重、分层采样与冻结开局库。 |
| `tools/observer/matches.py` & `records.py` | 支持 `opening_id` 重放、`bot.set_seed()`、`load_opening_history()`、扩展去重与分阶段耗时日志。 |
| `experiments/arena.py` | 支持 `--opening-set`、输出攻守分开得分率、95% 配对区间、故障/无故障子集拆解与去重统计。 |
| `bots/versions/zdh-v4-search/TeamXX.py` *(新增)* | V4 纯搜索主线：修复 `VERSION_ID`、`bound` 标记、有界抽样、Lazy MovePicker、阶段攻守评价、动态停搜、可选画像开关。 |
| `tools/ml/` *(新增目录，离线使用)* | 数据提取、D4 增广校验、Python 3.9 CUDA 训练脚本、权重导出与吞吐基准测试。 |

---

## 4. 按依赖顺序列出的阶段计划

| 阶段 | 目标与输入 | 核心工作项 | 交付物 | 验收命令 / 操作与通过条件 | 失败回退 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 1**<br>实验基建与口径修复 | **目标**：建立可信的多开局评测与正确遥测。<br>**输入**：`Tablut.py`、`arena.py`、`matches.py`、`zdh-v3-context-search`。 | 1. 核查历史超时/异常记录（H1）；<br>2. 构建 40 个去重合法开局库；<br>3. 修复 `arena.py`/`matches.py` 开局重放与种子注入；<br>4. 修复 V4 起步模板的 `VERSION_ID` 与根节点 `EXACT/LOWER/UPPER` 标记。 | `openings.py`、`openings.json`、更新后的 `arena.py`/`matches.py`、V3 基线多开局跑批报告。 | 运行 20 局冒烟 + 80 局 V3 vs V1 多开局配对：`python experiments/arena.py batch-s1-base --versions zdh-v3-context-search v1-telemetry --opening-set openings.json --pairs 40`。<br>**通过**：0 非法步/异常；唯一完整棋谱率 > 85%；`bound` 字段完整。 | 回退至标准开局只读模式，先修重放逻辑。 |
| **Stage 2**<br>分阶段排序与动态停搜 | **目标**：消除 70% 排序瓶颈，提升深度与时间安全性。<br>**输入**：Stage 1 基线与 5 类剖析局面。 | 1. 复测多局面 `cProfile`（H2）；<br>2. 实现 `MovePicker` 懒惰排序；<br>3. 实现每层耗时遥测、分支因子预测与软/硬停时；<br>4. 单因素消融 PVS。 | `zdh-v4-search`（排序+停搜版）、剖析对比报告。 | 固定深度 5 节点/耗时测试 + 80 局墙钟配对 vs V3。<br>**通过**：排序耗时占比 < 35%；同等时间平均完成深度 ≥ +0.5 层；棋力不降（得分率 ≥ 49%）且 P95 用时下降 ≥ 20% 或深度显著提升。 | 关闭 PVS 或回退全量排序，保留动态停搜。 |
| **Stage 3**<br>有界随机性与攻守阶段评价 | **目标**：打破套路化，显著提升攻守棋力。<br>**输入**：Stage 2 版本。 | 1. 实现安全有界抽样（模块 B）；<br>2. 分别实现攻方围网/封锁与守方双逃路/护卫评价（模块 C）；<br>3. 构建裁判战术题回归集（含城堡吃子、近城四面围、重复和棋）。 | `zdh-v4-search` 完整纯搜索候选、战术回归测试集 `tests/test_tactics_v4.py`。 | 战术题 100% 通过；120 局多开局配对 vs V3。<br>**通过**：对 V3 配对得分率 ≥ 56%（95% CI 下界 > 51%），0 超时，最大单方用时 < 50 s。**达成首个可提交里程碑！** | 回退超标的特征权重或调小 Δ_safe。 |
| **Stage 4**<br>对手画像（可关闭）+ 监督排序小模型 | **目标**：验证轻量学习与自适应增益。<br>**输入**：Stage 3 棋谱与数据。 | 1. 实现并离线验证对手画像（含误分类/风格突变测试）；<br>2. 收集 Stage 3 自对弈/互测 `EXACT` 数据，D4 增广校验；<br>3. Python 3.9 CUDA 训练小模型并导出；<br>4. 接入 Python 3.12 评测。 | 画像验证报告、监督模型权重与 3.12 推理封装。 | 画像与模型分别做单因素 120 局配对 vs Stage 3。<br>**通过**：仅当各自净得分率 ≥ +2.0% / +2.5% 且 3.12 下 P95 ≤ 45 s 时合入；否则保持开关关闭/不合入。 | 保持 `zdh-v4-search`（Stage 3 纯搜索版）作为主提交。 |
| **Stage 5**<br>可选自对弈 RL + 最终冻结 | **目标**：若时间充裕则冲刺 RL 上限；否则执行最终冻结验收。<br>**输入**：Stage 4 模型或 Stage 3。 | 1. 若距截止 ≥ 4 天，跑 5 分钟吞吐预实验，通过后启动多开局自对弈 RL；<br>2. 对最终候选执行全量回归与 200 局公允计时复核；<br>3. 打包 `TeamXX.py`（及可选权重）并在纯 `Tablut.py` 独立环境验证。 | 最终提交包、`SHA-256` 冻结清单、完整实验汇总。 | 在 `workers=1..2` 低负载下完成公允计时复核，0 超时/异常/非法步，直接运行 `python required_files/Tablut.py` 正常完赛。 | 直接交付 Stage 3 或 Stage 4 已冻结通过的最高版本。 |

---

## 5. 实验矩阵、日志示例、统计口径与资源估算

### 5.1 单因素增量实验矩阵

| 编号 | 实验组 | 对照组 | 固定条件 | 样本单位与规模 | 主要指标 | 失败标准 | 晋级决策 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **E0** | 冻结 V3 基线 | `v1-telemetry` | 标准开局 + 40 局多开局 | 80 局（40 对换边） | 攻守得分率、用时 P95、唯一棋谱数 | 出现非法步/异常或基线不可复现 | 基准锚点 |
| **E1** | 多开局评测工具验证 | 同版本 V3 自对弈 | 40 冻结开局，同 SHA | 80 局（40 对换边） | 攻守平衡度、D4 去重率 | 同一开局反复出现相同终局 > 15% | 进入 E2 |
| **E2** | 排序优化 + 动态停搜 | V3 基线 | 40 开局，先固定深度 5 再 60s 墙钟 | 20 局冒烟 → 80 局初筛 | 排序耗时占比、完成深度、P95 用时、得分率 | 得分率 < 49% 或时间优化 < 15% | 决定是否合入 |
| **E3** | + PVS / 选择性延伸（独立消融） | E2 版本 | 同 E2 | 80 局/项 | 节点数、战术题通过率、得分率 | 战术题失败或得分率 < 50.5% | 仅保留净胜者 |
| **E4** | + 根节点有界随机 | E2/E3 胜出者 | 40 开局，同种子换边 | 80 局 | 唯一棋谱数、得分率 | 得分率下降 > 1.5% 或送王 | 合入 V4 主干 |
| **E5a** | + 攻方评价增强 | E4 版本 | 同 E4 | 120 局（60 对） | **执攻得分率**、总得分率 | 执攻得分率未提升或总分下降 | 合入攻方评价 |
| **E5b** | + 守方评价增强 | E5a 版本 | 同 E5a | 120 局（60 对） | **执守得分率**、总得分率 | 执守得分率未提升或总分下降 | 冻结 `zdh-v4-search` |
| **E6** | + 对手画像（开 vs 关） | E5b（画像关） | 历史池 + 3 种受控原型 | 120 局 + 30 局突变测试 | 分类准确率、净得分率、突变稳健性 | 净得分率 < +2.0% 或突变掉分 > 1% | 决定开关默认 |
| **E7** | + 监督排序模型 | E5b 纯搜索 | Python 3.12 CPU 墙钟 60s | 120 局（60 对） | 净得分率、P95 用时、深度 | 净得分率 < +2.5% 或 P95 > 45 s | 合入 `zdh-v4-ml` |
| **E8** | + 自对弈 RL（可选） | E7 或 E5b | 独立保留开局集 | 200 局（100 对） | 净得分率、95% CI 下界 | 相对最佳非 RL 版 < +3.0% | 最终提交候选 |

### 5.2 日志与决策遥测示例（JSON）

```json
{
  "schema_version": 2,
  "experiment_id": "batch-v4-e5b-00012",
  "opening_id": "op_017_d4",
  "opening_plies": 4,
  "seeds": {"opening_seed": 10017, "attacker_bot_seed": 42017, "defender_bot_seed": 89123},
  "players": {"attacker": "zdh-v4-search", "defender": "zdh-v3-context-search"},
  "version_hashes": {"attacker": "<sha256_v4>", "defender": "8248d6e9..."},
  "result": "attacker_win",
  "end_reason": "king_captured",
  "fault_category": "clean",
  "attacker_elapsed_seconds": 18.42,
  "defender_elapsed_seconds": 24.10,
  "decisions_sample": {
    "ply": 9,
    "side": "attacker",
    "completed_depth": 6,
    "stop_reason": "soft_timeout",
    "depth_stats": [{"d": 4, "t": 0.08, "n": 1240}, {"d": 5, "t": 0.41, "n": 5890}, {"d": 6, "t": 1.32, "n": 18400}],
    "move_picker_ratio": 0.24,
    "candidates": [
      {"move": [3, 4, 3, 2], "score": 68, "bound": "EXACT"},
      {"move": [1, 4, 2, 4], "score": 62, "bound": "EXACT"},
      {"move": [0, 3, 0, 2], "score": 59, "bound": "UPPER"}
    ],
    "sampling_applied": true,
    "opp_profile": {"probs": [0.55, 0.25, 0.20], "active": "balanced"}
  }
}
```

### 5.3 统计口径、样本量选择与时间估算

- **主指标**：换边配对得分率 `S̄ = (胜 + 0.5 × 和) / 已完成局数`，分别报告执攻、执守与配对总体 95% Bootstrap 置信区间。严格区分**官方成绩（含裁判判负）**、**无故障子集**与**执行器故障**。同 SHA 别名（如 `zdh-v3-classic-search` 与 `zdh-v3-context-search`）在汇总时自动合并标识，禁止重复计为独立证据。
- **样本量与停止规则**：
  - *冒烟*：20 局（10 对开局），仅检查 0 故障与耗时趋势，约 3–5 分钟（4 进程并发）。
  - *初筛*：80 局（40 对），单对标准差经验值约 `σ_pair ≈ 0.35`，可稳定检出 ≥ 11% 的大幅差异；若领先 ≥ 15% 或落后 ≥ 10% 可提前终止。
  - *最终复核*：200 局（100 对，若含多开局扩展至 50 对 × 2 轮），可检出约 ±5% 得分差（`SE ≈ 0.35 / √100 = 3.5%`）；若时间不足导致样本数 < 100 对，报告中必须显式给出实际样本数 N 与 95% CI 宽度，不得宣称统计显著。
- **并发控制**：棋力跑批使用 `workers=4`（保留 CPU 防抖）；**公允计时复核强制使用 `workers=1` 或 `2`**，杜绝多进程争抢导致的虚高耗时。
- **机器时间估算**：单局平均约 35–45 秒（双方合计），4 进程并发下，**80 局初筛约 12–15 分钟**，**200 局最终复核（`workers=2`）约 60–75 分钟**。

---

## 6. 截止前排期、检查点与保底提交清单

当前时间 **2026-12-03**，距课程截止 **2026-12-14 23:00** 共 11 天：

| 日期窗口 | 阶段与核心目标 | 可停止检查点（Checkpoint） |
| :--- | :--- | :--- |
| **12-04 ~ 12-05** | **Stage 1**：完成历史故障核查、40 开局库生成与去重、评测器与 `bound` 口径修复。 | **CP1**：可信的多开局评测基线就绪。 |
| **12-06 ~ 12-07** | **Stage 2**：`MovePicker` 分阶段排序、动态停搜、PVS 消融。 | **CP2**：耗时显著下降且深度提升的纯搜索版。 |
| **12-08 ~ 12-09** | **Stage 3**：有界随机性 + 攻守阶段评价 + 战术回归。 | **CP3（保底可提交版 `zdh-v4-search`）**：全面超越 V3，0 故障，纯标准库可直接提交。 |
| **12-10 ~ 12-11** | **Stage 4**：对手画像消融 + 监督排序小模型（3.9 CUDA 训练 → 3.12 推理验证）。 | **CP4（ML 增强版 `zdh-v4-ml`）**：仅当跨过 +2.5% 门槛且 3.12 计时安全时晋级。 |
| **12-12 ~ 12-13** | **Stage 5**：若 CP4 提前完成且吞吐达标，跑短周期 RL 冲刺；否则直接进入 200 局公允计时复核。 | **CP5（最终冻结版）**：锁定 SHA-256 与提交包。 |
| **12-14（截止日）** | 纯 `required_files/Tablut.py` 独立环境冒烟、文档与证据归档、**20:00 前完成最终提交**（留 3 小时缓冲）。 | 最终交付。 |

**训练赶不上时的保底提交清单**：

1. 冻结源码：`TeamXX.py`（`zdh-v4-search`，纯 Python 3.12 标准库，无任何外部权重与大文件依赖）。
2. 独立裁判验证记录：在 `required_files/Tablut.py` 下直接运行完赛日志（0 异常/0 非法步/单方用时 < 50 s）。
3. 多开局配对证据：相对 V3 基线的 120–200 局换边配对得分率报告、95% CI、唯一棋谱去重统计与战术回归测试通过记录。

---

## 7. 第一阶段派工单（可直接交给实现 AI）

> **任务单 ID**：`ZDH-V4-STAGE1`
> **目标**：修复评测基建与分数口径，构建去重合法开局库，跑通 V3 基线多开局评测。
> **严格边界**：**禁止**修改 `required_files/Tablut.py` 与 `required_files/requirements.txt`；**禁止**破坏 `Player()` 无参构造及 `play_attacker`/`play_defender` 接口；**禁止**安装依赖或下载大文件。

### 具体工作项

1. **历史故障盘点（只读脚本）**：编写临时只读检查命令扫描 `jc4004/data/runs/*.json`，输出所有 `timeout=True`、`illegal_move=True`、`exception!=""` 或 `result=="error"` 的记录清单（含 `experiment_id`、双方版本、角色、耗时、步数），确认除 `v1-telemetry` 对 `random`（60.293s）外是否还有其他待定位事件。
2. **构建开局库（`experiments/openings.py` & `experiments/openings.json`）**：
   - 使用 `Tablut.py` 从标准开局以浅层启发式+随机种子生成 L ∈ {2, 4, 6, 8} 步的候选开局；
   - 过滤掉已终局、存在 1 步直接胜着、或静态分 `|eval| > 180` 的局面；
   - 实现 D4 8 种旋转/镜像规范型哈希去重，输出 **40 个唯一开局**（含 `standard`），保存完整 `moves` 序列与 `opening_id`。
3. **升级对局器与汇总器（`tools/observer/matches.py`, `records.py`, `experiments/arena.py`）**：
   - `RecordedTablut` 支持传入 `opening_moves` 并从标准初始盘面逐步 `make_move` 重放，保留完整 `past_positions`；
   - `load_bot` 优先调用 `bot.set_seed(seed)`（若存在），其次保留 `module.random` 兼容；若 bot 有 `load_opening_history` 则传入开局历史哈希；
   - `arena.py` 新增 `--opening-set` 参数，按 `(opening_id, seed)` 配对换边，汇总输出中增加：攻守分开得分率、95% 配对区间、同 SHA 版本合并提示、唯一开局/6-ply 前缀/完整棋谱/D4 去重棋谱计数，并兼容旧记录（缺省 `opening_id` 视为 `"standard"`）。
4. **起步模板口径修复（复制 `zdh-v3-context-search/TeamXX.py` 为 `zdh-v4-search/TeamXX.py`）**：
   - 修正 `VERSION_ID = 'zdh-v4-search'`，并在 `manifest.json` 注册；
   - 为 `AlphaBetaSearch.run` 的根节点候选增加 `bound`（`EXACT` / `LOWER` / `UPPER`）记录并写入 `decisions` 遥测；
   - 增加 `set_seed(seed)` 与 `load_opening_history(keys)` 可选方法，确保不破坏 `Player()` 默认调用。

### 验收标准与回归命令

1. **单元测试**：校验 `openings.json` 中 40 个开局全部合法、无终局、D4 互不同构，且回放后棋盘与 `Tablut.py` 一致。
2. **冒烟与基线跑批**：
   - 运行 20 局多开局冒烟：`python jc4004/experiments/arena.py batch-s1-smoke --versions zdh-v4-search zdh-v3-context-search --opening-set jc4004/experiments/openings.json --pairs 10`；
   - 检查输出：0 异常、0 非法步、0 超时；`decisions` 中 `candidates` 均含合法 `bound` 字段；报告中 `d4_unique_full_games` 显著高于此前 112 局仅有 8 条棋谱的水平。
