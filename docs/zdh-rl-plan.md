# Tablut 强化学习（RL）流水线：设计与执行记录

本文件记录 `tools/rl/` 的设计、每阶段的门控、实测数字与**偏离原计划的决定**。
结论性数字全部来自 `..\rl-work\` 下的批次报告（该目录在工作区根，见 §1.3）。

## 1. 目录与运行环境

### 1.1 代码位置

| 文件 | 作用 |
| --- | --- |
| `tools/rl/rules.py` | 以 importlib 加载 `submission/v5/TeamXX.py`，**只**复用其规则核（`Engine` / `RAYS` / Zobrist） |
| `tools/rl/env.py` | 锁步批量沙盒 `BatchEnv`、2592 维动作映射、16 平面观测、可选热力平面 |
| `tools/rl/symmetry.py` | D4 八重对称的棋盘/动作置换（含暴力自检） |
| `tools/rl/model.py` | 16 平面 ResNet-Tiny 策略价值网络 + `OpponentEncoder` |
| `tools/rl/opponents.py` | 规则对手：random / 1-ply 贪心 / soft 1-ply |
| `tools/rl/profile.py` | 对手行为特征（阶段 3 编码器输入） |
| `tools/rl/train_ppo.py` | 阶段 1 PPO + GAE + D4 增广 + 混合对手池（阶段 2/3 复用） |
| `tools/rl/train_styles.py` | 阶段 2 奖励塑形风格分化 |
| `tools/rl/train_counter.py` | 阶段 3 画像槽位 + 对策训练 |
| `tools/rl/eval_gate.py` | 分级评测（random / greedy1 / v5-depth1 / v5-depth2，分攻守） |
| `tools/rl/check_referee.py` | 阶段 0 门控：与官方裁判逐手对拍 |
| `tools/rl/run_referee_gate.ps1` | 门控分片启动器（8 进程并发） |
| `tools/rl/gate_summary.py` | 合并分片报告并判定通过 |
| `tools/rl/export_bot.py` | 导出独立 `TeamXX.py` + `tablut_rl_weights.npz`（NumPy 前向） |
| `tools/rl/isolation_test.py` | 隔离测试：未修改的 `required_files/Tablut.py` 直接对局 |
| `tests/test_rl_env.py` | 动作空间/对称性/平面布局/策略头布局的不变量测试 |

### 1.2 动作空间与观测

动作：`a = sq * 32 + dir * 8 + (step - 1)`，`sq∈[0,80]`、`dir=(上,下,左,右)`、`step∈[1,8]`，
共 `81×4×8 = 2592` 维，其中真实可落子动作 **1296** 个（每格两两有序对），其余为掩码填充。

策略头按**位置优先**展平（通道在最后），因此 `logits[sq*32+c]` 与动作索引一一对应；
这一点由 `tests/test_rl_env.py::PolicyHeadLayoutTest` 固定，导出脚本的 NumPy 前向也用同一顺序。

观测 `[16, 9, 9]`：`0..2` 棋子 one-hot、`3` 城堡格、`4` 边线格、`5` 行动方、`6` 子数/24、
`7` 半回合/160、`8..11` 对手最近四手（阶段 1–2 置 0）、`12..15` 画像后验（阶段 1–2 置 0）。

平面 `3` 用**常量**掩码：引擎只在 40 号格写 `'X'`，而任何棋子都不能再落回该格
（`gen_moves` 会滑过 `CASTLE` 但不停留），所以对任何非终局局面「中心为空」与「中心是 `'X'`」
是同一件事；唯一例外是王在城堡上被四面包围吃掉后留下 `'.'`，而那一手立刻结束棋局
（`k_count == 0` → 攻方胜），因此不会被观测到。

### 1.3 运行产物的位置（与原计划的偏离）

原计划把训练产物放在仓库 `data/rl/`。本机的沙箱进程以「低完整性」运行，而
`jc4004` 内部既有子目录（`data/`、`bots/`、`experiments/`、`submission/`）没有低完整性标签、
其所有者又不能在非提权下修改，所以**沙箱内的训练脚本无法写入这些目录**。
因此：

* 代码仍在仓库 `tools/rl/`（用编辑工具写入，不经沙箱）；
* 运行产物（权重、指标、门控报告、评测报告）写到工作区根的 `..\rl-work\`，
  可用 `JC4004_RL_OUT` 覆盖（见 `tools/rl/paths.py`）；
* 最终交付件（导出的 `TeamXX.py` + 权重）在收尾时一次性复制进仓库。

### 1.4 解释器

* 训练/导出/评测：`F:\software\anaconda3\envs\AI\python.exe`（3.9.15 + torch 2.3.1 + CUDA，RTX 4060 Laptop）
* 竞赛环境：Python 3.12，`required_files/requirements.txt` 里同时有 `numpy==2.4.6` 与 `torch==2.5.1`；
  仓库自带的 `.venv` 是**空环境**（无第三方包），所以本地隔离测试用 `AI` 解释器跑 NumPy 版本。

## 2. 阶段 0：批量沙盒与裁判对拍（已通过）

`tools/rl/check_referee.py` 让 `BatchEnv` 与 `required_files/Tablut.py` **锁步**跑同一局：
每一手都对比①引擎掩码 vs 由 `Tablut.make_move` 亲自确认过的候选集合；②81 格棋盘（含 `'X'`）；
③终局判定与和棋原因（`Player cannot move` / `Repeated position found`）；④半回合数。

```powershell
pwsh -File tools\rl\run_referee_gate.ps1 -Games 2000 -Shards 8 -Seed 20261205
py -3.12 -B -m tools.rl.gate_summary --expect-games 2000
```

结果（`rl-work/gate/gate-report.json`）：

| 项 | 值 |
| --- | --- |
| 局数 | 2000（8 分片，seed 20261205 起） |
| 逐手校验的半回合数 | 204 199 |
| 平均半回合/局 | 102.1 |
| 终局分布 | 守方胜 1645 / 攻方胜 317 / 和棋 38（全部为重复局面） |
| 一致性 | **100%**（legal set / board / 终局原因 / 半回合数） |
| 耗时 | 255 s（8 进程） |

## 3. 阶段 1：基础模型

配置：PPO-Clip(`eps=0.2`)、GAE(`gamma=0.995, lam=0.95`，价值头按行动方、隔手取反)、
每样本随机 D4 增广、256 步 minibatch 512、Adam `3e-4`、`max_plies=160`（截断用价值头 bootstrap）、
奖励 = 胜 `+1` / 负 `-1` / 和 `-0.05`。

对手池（**相对计划有调整**，见 §3.2）：自对弈 + 历史快照 + 规则对手，规则份额按课程从 10% 升到 40%。

### 3.1 训练吞吐

`64 局 × 64 半回合/迭代`（4096 半回合），GPU 上约 1.2–1.5 s/迭代，
即约 2 100 半回合/秒（≈ 20 局/秒）。1400 迭代 ≈ 570 万半回合 ≈ 6 万局。

### 3.2 与计划的偏离：规则对手份额

计划写的是 70% 自对弈 / 20% 快照 / 10% 规则。实测按此比例训练到第 166 迭代时，
对 `greedy1`（1-ply 静态贪心）得分率只有 7.5%，而门控要求 ≥60%：
10% 的规则份额里 `greedy1` 只占约 3%，模型几乎没有机会面对门控对手。
因此加入**课程**（`--p-rule 0.10 --p-rule-final 0.40 --p-rule-ramp 400`，
规则桶内部 `random:greedy1:soft = 0.20:0.65:0.15`），从第 166 迭代的权重续训。
自对弈份额相应降到约 40%，其余不变。

## 4. 阶段 2：风格分化

四种风格只改奖励塑形，权重都从阶段 1 的 `base_ckpt.pt` 初始化、优化器重置，
因此行为差异不能来自不同的网络或不同的对手池。整形向量
`(capture, step, king_pressure, king_escape, draw)`，其中压力项与逃路项随行动方翻号，
所以一个向量描述的是「风格」而不是「角色」：

| 风格 | capture | step | pressure | escape | draw |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 0 | 0 | 0 | 0 | 0 |
| aggressive | +0.05 | -0.002 | +0.020 | 0 | -0.20 |
| conservative | 0 | 0 | -0.005 | +0.020 | 0 |
| tactical | +0.02 | +0.001 | +0.010 | 0 | +0.05 |

验收看 `eval_gate.py` 的行为统计（平均局长、吃子数、和棋率、王位移）是否显著分化，
且各风格对 `random` ≥85%。

## 5. 阶段 3：对手画像

打开平面 `8..15`：`8..11` 是最近四手对手走子，`12..15` 是 `OpponentEncoder` 输出的 4 维风格后验。
编码器**只**看 `tools/rl/profile.py` 的可观测行为特征（滑行长度、贴王率、吃子/丢子率、
回撤率、王位移率、城堡圈内比例、阶段），真实风格标签**只**用于监督编码器（交叉熵），
后验在写入观测平面之前 `detach`，策略无法反传进编码器。

热启动：从 `base_ckpt.pt` 载入，把 `stem` 对输入平面 `8..15` 的权重置 0（`--zero-planes 8-15`）。

对手池：阶段 2 风格模型 60%（`--p-style`）+ 规则对手（其中 greedy1 占大头）。
**偏离**：计划里的 `zdh-style-*`（仓库内的搜索式风格机器人）是墙钟搜索选手，
跑一手需要数十毫秒到数秒，无法放进锁步沙盒，因此该 20% 份额并入规则/快照桶，
并在报告里注明。

消融：同一权重分别以「打开平面 8..15」与「置 0 消融版」跑同一盲测池，比较得分率。

## 6. 阶段 4：部署

`tools/rl/export_bot.py` 生成两个文件：

* `TeamXX.py`：v5 规则核（逐字节复制）+ NumPy 前向 + `Player`（策略 argmax + 1-ply 战术兜底：
  能立刻赢就直接赢，会立刻输就换次优着法）；
* `tablut_rl_weights.npz`：`Player.__init__` 里用相对路径加载，不计入 60 s。

导出后会与 PyTorch 网络在真实局面上逐位对比 logits（`--verify`，默认开）。
若 `numpy` 缺失，`Player` 退化为同引擎上的 1-ply 贪心，保证不会走出非法着法。
