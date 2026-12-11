# JC4004 Tablut

9×9 Tablut 课程机器人，以及用于对弈、复盘、批量评测和训练的本地工具。机器人与全部工具
只依赖 Python 3.12 标准库（训练脚本可选使用 GPU，见 §5 文档索引）。

**当前提交件：[`submission/v5/TeamXX.py`](submission/v5/TeamXX.py)**，
SHA-256 `c2071743f67a54117a8029a193d20dc36191873ce70b036f0a11021df281a52a`。
实测结果、门控判定与勘误见 [V5 验收记录](docs/zdh-v5-results.md)。

> 提交前需把文件名与文件内的 `XX` 换成实际组号（`SHA256SUMS.txt` 同步改文件名，内容不要动）。

## 1. 运行环境与启动面板

### 1.1 解释器位置

课程要求 **Python 3.12**，环境由课程提供；依赖清单见
[required_files/requirements.txt](required_files/requirements.txt)。

| 项 | 位置 / 值 |
| --- | --- |
| 本机开发用解释器 | `jc4004\.venv\Scripts\python.exe` |
| 该环境的 Python 版本 | **3.12.7** |
| 创建方式 | `F:\software\anaconda3\python.exe -m venv .venv`（见 `.venv\pyvenv.cfg`） |
| 课程提供的依赖 | `required_files/requirements.txt`（torch / tensorflow / numpy / pandas 等） |

`.venv/` 被 `.gitignore` 排除、**不随仓库分发**。子机或组员机器上：

- 若 `py -3.12` 可用，直接用 `py -3.12 -B <脚本>`；
- 否则请先准备一个 3.12 环境，或在本机用课程提供的解释器另建一份：
  `python.exe -m venv .venv`（Python 版本必须是 3.12）。

**本文档与 `docs/` 里的命令统一写成 `py -3.12 -B ...`；在本机实际执行时把它替换成
`jc4004\.venv\Scripts\python.exe -B ...`，其余参数不变。**

### 1.2 提交件的依赖

`submission/v5/TeamXX.py` 只 `import math, random, time` —— 纯标准库，**评测时不需要安装
任何第三方包**。训练脚本（`tools/ml/`）才需要 §1.1 里的 torch/tensorflow。

### 1.3 启动面板

Windows 上双击 [启动观察面板.bat](启动观察面板.bat)，或在仓库根目录运行：

```powershell
py -3.12 -B tools/observer/server.py
```

然后打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。面板支持人机对弈、批量测试、
决策复盘；[重启观察面板.bat](重启观察面板.bat) 会先检查批次与服务归属，避免打断正在跑的实验。

本机若没有注册 3.12 到 `py` 启动器，用仓库自带虚拟环境：
`jc4004\.venv\Scripts\python.exe -B tools/observer/server.py`。

## 2. 模型现状

仓库内保留 **22 个版本目录**（`bots/versions/`），另有 **27 个已废弃实验移出仓库**。
模型文件不随仓库分发，但每一条的结论、SHA 与取回方法都记在
[已归档模型索引](docs/zdh-archived-versions.md) 里。

### 2.1 现行版本

| 版本 | 状态 | 说明 |
| --- | --- | --- |
| `zdh-v5-release` | **release** | 正式提交件，与 `submission/v5/TeamXX.py` 逐字节相同 |
| `zdh-v5-timepvs` | candidate | 与发布件同一份字节（源码内 `VERSION_ID` 保留此名） |
| `zdh-v5-timev5` | candidate | 纯自适应时间分配器（用于隔离 PVS 的单独贡献） |
| `zdh-v5-role` | candidate | Phase 3 角色权重候选，200 局 48.00%，**判舍弃**，源码留档 |
| `zdh-v4-search` | frozen baseline | V4 冻结基线：候选生成器的 BASE，多数工具与测试的参照 |
| `zdh-v4-plyfix` | candidate | 只修 `_game_ply` 奇偶偏移；E2 的对手 |
| `zdh-v3-context-search` | candidate | V3 上下文安全搜索；E3-A 的对手 |
| `zdh-v4-ml` / `zdh-v4-stage1` / `zdh-v4-order-time` / `zdh-v4-phase` / `zdh-v4-opt-fullorder` | 工具依赖 | 训练脚本、`profile_v4.py` 与部分测试需要的历史内核 |
| `zdh-style-aggressive` / `-balanced` / `-conservative` | opponent | 训练导出的三类风格对手，E3-B 用 |
| `zdh-v4-search-aa` | alias | 与 `zdh-v4-search` 逐字节相同，只为让 arena 能跑 A-vs-A 噪声底 |
| `zdh-rl-joint-v3-4h-agg` / `zdh-rl-pol-att-10h-agg` | candidate | 强化学习（NN 先验 + PVS 深搜 + 双因子压力 + 上下文注意力）；对 `zdh-v4-search` 最高 **69.50%**，对 `zdh-v5-release` **51.0%–59.0%**，内战 `pol-att-10h-agg` **52.00%** 胜出，全部 0 故障 |
| `random` / `v0-original` / `v1-telemetry` / `zdh-p0-budget` / `v2-p0-budget` | baseline | 课程随机基线与项目原始版本（溯源用） |

### 2.2 各代模型的结论

| 代 | 做法 | 结论 |
| --- | --- | --- |
| v0 / v1 | 项目原有搜索 + MCTS/Alpha-Beta 遥测 | 起点基线 |
| 阶段 0 | 快速棋盘表示 + 整局计时 | 预算安全，未做棋力优化 |
| v3 | 把重复历史与祖先路径摘要纳入置换表键 | 修掉旧缓存键复用；被 `zdh-v3-context-search` 取代 |
| **v4（冻结）** | 置换表分键核验、分段排序、有界安全抽样、动态停搜、48 s 内部时间池 | 200 局复核确认；**平均深度仅 3.28 层、每方整局只用 5.2 s（9% 预算）** |
| v4 单因素 | 全量排序 / 关抽样 / 守方阶段评价 / 精确同分 / 停搜放宽 / PVS / 角色权重 | 全部未晋级：47.25%、48.08%、44.23%、51.25% 等 |
| v4-ml | 监督排序（只改根节点顺序） | 51.25%，未达 52.5% 门槛 |
| v4-rl | 自对弈值修正（深度 2 生成对局） | 200 局 48.50%，**执攻 69.50% / 执守 27.50%**，偏科，未晋级 |
| v4-coeff-rl | 8 个评估系数的终端奖励策略梯度 | 80 局确认 46.88%，未晋级 |
| v4-profile | 对手画像（可关闭） | 四原型大多判「均衡」+ 单步 0.53–0.84 ms 超 0.5 ms 门槛，未晋级 |
| **v5（发布）** | 重写时间分配器 + 尾部保留 + PVS + 奇偶修复 | **深度 4.03 层（+0.73）、利用率 38%、对冻结版 200 局 67.25%**，全部 0 故障 |
| v5-rl（深度+压力+注意力） | `TablutNet` + NN 先验 PVS 深搜 + 双因子压力 + 未落地伏笔记忆 + 策略空间注意力 | **对 `zdh-v4-search` 最高 69.50%（100 局），对 `zdh-v5-release` 51.0%–59.0%（50 局）**，全部 0 故障 |

一句话总结这条曲线：**瓶颈从来不是评估函数不够花哨，而是每手只给了 0.6 秒**。v4 之前所有
权重/排序/学习类改动都在这个浅地基上做，因此测不出收益；v5 先把时间放开，深度才真正上去。

## 3. 工具用途

### 3.1 对局与评测（`experiments/`）

| 工具 | 用途 |
| --- | --- |
| [`arena.py`](experiments/arena.py) | 配对批次：`--versions A B --pairs N --workers 2`，每对打换边两局；`--single A B` 只打一局 |
| [`openings.py`](experiments/openings.py) | 开局库生成（`generate`）、重放校验（`verify`）、摘要（`summary`），含 D4 去重 |
| [`analyze.py`](experiments/analyze.py) | 批次统计：得分率、Bootstrap 区间、按角色/版本拆分、完整性检查 |
| [`timer.py`](experiments/timer.py) | 逐手耗时与预算利用率表 |
| [`profile_v4.py`](experiments/profile_v4.py) | **固定深度**对照（不碰墙钟）：验证排序/PVS/TT 只改效率不改分数 |
| [`build_v4_optimization.py`](experiments/build_v4_optimization.py) | 候选生成器：从冻结基线按补丁生成 `timev5` / `timev5pvs` / `v5role` 等，带 safety markers 与 SHA 校验 |
| [`stress_allocator.py`](experiments/stress_allocator.py) | 长局压力回放：把历史最长局逐手喂给候选 `Player`，测真实墙钟下的池底与深度 |
| [`v5_report.py`](experiments/v5_report.py) | 把 arena 比分与决策遥测（深度/用时）合成一张验收表 |

### 3.2 观察面板与记录（`tools/observer/`）

`server.py`（面板后端）、`matches.py`（对局驱动 + `RecordedTablut`）、`records.py`
（记录/版本解析，内嵌版本哈希校验）、`verify_records.py`（全量棋谱回放校验）。
字段说明见 [data/SCHEMA.md](data/SCHEMA.md)。

### 3.3 训练（`tools/ml/`，可选）

| 工具 | 用途 | 现状 |
| --- | --- | --- |
| `label_v4_search.py` | 用固定深度搜索给局面打精确标签 | 可用 |
| `train_ordering.py` | 训练监督排序小模型 | 已跑，51.25% 未晋级 |
| `train_selfplay.py` | 自对弈 + 值函数回归 | 已跑，48.50% 未晋级 |
| `train_v4_coefficients.py` | 8 个评估系数的终端奖励策略梯度 | 已跑，46.88% 未晋级 |
| `v4_style_models.py` | 训练并导出三类风格 agent | 已跑，产出现行 `zdh-style-*` |
| `profile_prototypes.py` | 生成更弱的风格原型（不搜索） | 已被训练导出版取代 |
| `eval_style_prediction.py` | 评估风格预测（对手画像方向） | 可用 |

训练脚本需要 Python 3.9 + PyTorch/CUDA（本机 RTX 4060 验证过）；**课程 3.12 环境只需标准库**。

### 3.4 强化学习流水线（`tools/rl/`）

从零开始的策略价值网络（2592 维动作空间、16 平面观测、D4 增广、PPO）、
风格分化、对手画像与导出工具。设计与数字见
[RL 流水线设计](docs/zdh-rl-plan.md) 与 [RL 结果](docs/zdh-rl-results.md)；
动作空间/对称性/观测布局的不变量测试在 [`tests/test_rl_env.py`](tests/test_rl_env.py)。
运行产物写到工作区根的 `..\rl-work\`（沙箱内进程无法写入仓库内部目录，见设计文件 §1.3）。

```powershell
# 阶段 0 门控：BatchEnv 与官方裁判逐手对拍 2000 局
pwsh -File tools\rl\run_referee_gate.ps1 -Games 2000 -Shards 8
py -3.12 -B -m tools.rl.gate_summary --expect-games 2000

# 阶段 1 训练 / 分级评测 / 导出
F:\software\anaconda3\envs\AI\python.exe -m tools.rl.train_ppo --iters 1600
F:\software\anaconda3\envs\AI\python.exe -m tools.rl.eval_gate --ckpt <ckpt> --opponents random,greedy1,v5-depth1,v5-depth2
F:\software\anaconda3\envs\AI\python.exe -m tools.rl.export_bot --ckpt <ckpt> --version-id zdh-rl-v1
```

**训练数据**：全部 3,757 份对局记录以压缩包形式随仓库分发在
[`data/datasets/`](data/datasets/README.md)（43.2 MB，解压后 511 MB），解压到 `data/runs/`
即可供 `label_v4_search.py` / `v4_style_models.py` / `train_ordering.py` 直接使用；
`data/batches/` 的 46 个批次 JSON 已直接入库。

## 4. 常用命令

```powershell
# 全量单元测试（非受限终端；受限沙箱下 tempfile 清理会假失败）
py -3.12 -B -m unittest discover -s tests -p "test_*.py" -v

# 校验开局库（legal / 无终局 / D4 互不同构）
py -3.12 -B experiments/openings.py verify experiments/openings-release-100.json

# 配对批次（公允计时固定 --workers 2，且不要同时跑两个 arena）
py -3.12 -B experiments/arena.py batch-xxx --versions zdh-v5-timepvs zdh-v4-search `
    --opening-set experiments/openings-release-60.json --pairs 20 --workers 2 --seed 60000

# 只看已有批次的结果与机制指标
py -3.12 -B experiments/v5_report.py batch-xxx

# 全量棋谱回放校验
py -3.12 -B tools/observer/verify_records.py

# 重新生成 v5 候选并核对 SHA（不写盘）
py -3.12 -B experiments/build_v4_optimization.py --only timev5 timev5pvs v5role --check
```

批次的统计口径、样本量与并发约束见
[批次测试、计时与统计](experiments/benchmarking.md) 与 [protocol.json](experiments/protocol.json)。

## 5. 文档索引

| 文档 | 内容 |
| --- | --- |
| [各阶段最终版本索引](docs/final-versions-summary.md) | **各阶段最终定型版本清单、路径、核心改动与结论汇总** |
| [V5 验收记录](docs/zdh-v5-results.md) | **当前提交件的完整证据链**：门控逐条判定、长局压力测试、偏差与勘误 |
| [RL 流水线设计](docs/zdh-rl-plan.md) | 强化学习的动作空间、观测平面、对手池、目录与偏离说明 |
| [RL 结果](docs/zdh-rl-results.md) | 阶段 0–5 汇总：2000 局裁判对拍、门控与后续融合进展 |
| [RL 深度与压力实验](docs/zdh-rl-depth-pressure-results.md) | NN+PVS 深度搜索、双因子压力系统、联合训练与上下文注意力实测对比 |
| [V5 报告资料](docs/zdh-v5-report-material.md) | 可直接改写进课程报告的方法、实验矩阵与结论 |
| [V4 计划](docs/zdh-v4-plan.md) | V4 的模块设计、实验矩阵与统计口径 |
| [V4 结果](docs/zdh-v4-results.md) | V4 冻结过程与训练门槛 |
| [V4 优化与验收](docs/zdh-v4-optimization-results.md) | 单因素矩阵与监督排序（含 58.97% 的勘误） |
| [V4 权重调优](docs/zdh-v4-weight-tuning.md) | 权重方向初筛与留出复核 |
| [V4 强化学习验证](docs/zdh-v4-rl-results.md) | 自对弈值修正三轮实验与续训记录 |
| [已归档模型索引](docs/zdh-archived-versions.md) | 27 个移出仓库的废弃版本：结论、SHA 与取回方法 |
| [V4 第二轮计划](docs/zdh-v4-round2-plan.txt) | 单因素实验矩阵与门槛（纯文本） |

## 6. 提交

`submission/v5/` 含提交件与 `SHA256SUMS.txt`。把 `TeamXX.py` 放到课程 `Tablut.py`
同一目录并使文件名与裁判导入名一致（裁判在**脚本所在目录** `__import__("Team00")`，
所以本地验证时要把提交件复制成 `Team00.py` 放在 `Tablut.py` 旁边）。
课程框架通过 `Player.play_attacker(board)` 与 `Player.play_defender(board)` 调用，
每方每局累计思考时间 60 秒。截止时间 2026 年 12 月 14 日 23:00（北京时间）。
