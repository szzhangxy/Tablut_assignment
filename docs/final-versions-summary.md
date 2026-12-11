# 各阶段最终版本索引与说明

本文档按研发阶段整理 `jc4004` 中已定型/最终确认的对战模型版本、对应路径、核心改动与实测结论，便于查阅与提交选用。

> 当前课程正式提交件为 **`zdh-v5-release`**（位于 [`submission/v5/TeamXX.py`](../submission/v5/TeamXX.py)），纯 Python 3.12 标准库实现，不依赖第三方权重或包。

---

## 一、各阶段最终版本总览

| 阶段 | 最终版本名 | 仓库位置 | 核心做法 | 关键实测结论 |
| --- | --- | --- | --- | --- |
| 起点基线 | `v1-telemetry` | [`bots/versions/v1-telemetry/TeamXX.py`](../bots/versions/v1-telemetry/TeamXX.py) | 攻方 MCTS + 守方 Alpha-Beta + 候选决策记录 | 项目既有基线（存在守方长局超时风险） |
| 阶段 0（预算安全） | `zdh-p0-budget` | [`bots/versions/zdh-p0-budget/TeamXX.py`](../bots/versions/zdh-p0-budget/TeamXX.py) | 攻守统一迭代加深搜索 + 整局预算控制 | 保证不超时，未做深度棋力优化 |
| 阶段 1 / V3（上下文安全） | `zdh-v3-context-search` | [`bots/versions/zdh-v3-context-search/TeamXX.py`](../bots/versions/zdh-v3-context-search/TeamXX.py) | 将重复历史与祖先路径摘要纳入置换表键 | 避免上下文相关和棋分数误复用；与根目录 [`TeamXX.py`](../TeamXX.py) 源码一致 |
| V4（纯搜索冻结版） | `zdh-v4-search` | [`bots/versions/zdh-v4-search/TeamXX.py`](../bots/versions/zdh-v4-search/TeamXX.py)<br>提交件：[`submission/v4/TeamXX.py`](../submission/v4/TeamXX.py) | 置换表分键核验、分段走法排序、动态停搜、有界安全抽样、48 s 内部时间池 | 对 V3 200 局 **64.75%**（95% CI 55.73%–71.98%），0 故障 |
| **V5（课程正式发布版）** | **`zdh-v5-release`** | [`bots/versions/zdh-v5-release/TeamXX.py`](../bots/versions/zdh-v5-release/TeamXX.py)<br>提交件：[`submission/v5/TeamXX.py`](../submission/v5/TeamXX.py) | 自适应时间分配器（`SAFETY_MARGIN=4`、`TAIL_RESERVE=7`、动态剩余手数估计）+ PVS 主变搜索 + `_game_ply` 奇偶修复 | 对 V4 200 局 **67.25%**、对 V3 120 局 **80.42%**、平均深度 3.31 → **4.03**，全部 0 故障（与 `zdh-v5-timepvs` 逐字节一致） |
| RL 阶段 1（基础纯策略冻结） | `zdh-rl-v1` | [`bots/versions/zdh-rl-v1/`](../bots/versions/zdh-rl-v1/TeamXX.py) | 从零开始的 PPO 策略价值网络（2592 动作空间、16 平面观测、D4 增广、1099 迭代） | 对 `random` **100%**、对 `greedy1` **71.9%**（80 局），0 故障 |
| RL 搜索融合基线 | `zdh-rl-v3-prehour-baseline` | [`bots/versions/zdh-rl-v3-prehour-baseline/`](../bots/versions/zdh-rl-v3-prehour-baseline/TeamXX.py) | `ppo-v3` 权重 + 根节点 NN 先验 PVS 深搜 + 连续双因子压力控时 | 对 `zdh-v4-search` 100 局 **60.50%**，0 故障 |
| RL 联合训练最佳抗衡版 | `zdh-rl-joint-v3-4h-agg` | [`bots/versions/zdh-rl-joint-v3-4h-agg/`](../bots/versions/zdh-rl-joint-v3-4h-agg/TeamXX.py) | `TablutNet` 201 维表征共享 + 4h 大小网络联合训练 + 激进双因子压力控时 | 对 `zdh-v4-search` 原版 100 局 **69.50%**；激进控时版对 `zdh-v5-release` 50 局 **59.00%**（执守 **84.00%**），0 故障 |
| **RL 最终演进版（策略注意力）** | **`zdh-rl-pol-att-10h-agg`** | [`bots/versions/zdh-rl-pol-att-10h-agg/`](../bots/versions/zdh-rl-pol-att-10h-agg/TeamXX.py) | 未落地伏笔记忆 + 空间注意力接入策略头 + `0.22s` 深搜老师蒸馏（累计 10h）+ 激进控时 | 对 `zdh-v5-release` 50 局 **51.00%**；内战对 `zdh-rl-joint-v3-4h-agg` 50 局 **52.00%** 胜出，全部 0 故障 |

---

## 二、各阶段版本详细说明

### 1. 传统搜索主线（V0 → V5）
- **`v0-original` / `v1-telemetry`**：[`bots/versions/v0-original/TeamXX.py`](../bots/versions/v0-original/TeamXX.py)、[`bots/versions/v1-telemetry/TeamXX.py`](../bots/versions/v1-telemetry/TeamXX.py)。项目最初的搜索实现与带 MCTS/Alpha-Beta 决策记录的基线版本。
- **`zdh-p0-budget`**：阶段 0 最终版本。统一了攻守双方迭代加深搜索框架与整局预算控制，消除超时隐患。
- **`zdh-v3-context-search`**：V3 最终版本。修正了置换表键未区分重复历史与祖先路径的问题，保证上下文相关的和棋判分互不串用。
- **`zdh-v4-search`**：V4 最终冻结版本（SHA-256 `4a3c481b…`）。在 V3 基础上完成置换表分键核验、分段走法排序、动态停搜与有界安全抽样；受限于 48 s 内部池与保守单步预算（每方均用时仅约 5–7 s），平均搜索深度约 3.3 层。
- **`zdh-v5-release`**（**当前课程提交件**，SHA-256 `c2071743…`）：V5 最终冻结版本，源码与 `zdh-v5-timepvs` 完全一致。通过重写自适应时间分配器释放算力（预算利用率 11% → 38%），并开启 PVS 剪枝与 `_game_ply` 奇偶修复，将平均深度推进至 4.03 层；在 860 局全量验收中实现 0 超时、0 非法步、0 异常，对 V4 取得 **67.25%** 胜率。

### 2. 强化学习（RL）主线（V1 → 注意力融合）
> 注：RL 系列均由 `TeamXX.py` 推理代码与同目录下的 `tablut_rl_weights.npz` 权重文件组成，运行时仅需标准库 + NumPy。

- **`zdh-rl-v1`**：阶段 1 纯神经网络基线（第 1099 迭代冻结），无前瞻搜索，主要验证动作空间、D4 增广与课程对手训练可行性。
- **`zdh-rl-v3-prehour-baseline`**：将训练后的 `TablutNet` 接入根节点先验 + PVS 深搜与双因子压力控时，棋力从纯策略一举跨越到超越 `zdh-v4-search`（100 局 **60.50%**）。
- **`zdh-rl-joint-v3-4h` / `zdh-rl-joint-v3-4h-agg`**：引入 `SearchMoveSelector` 与主干 201 维表征共享联合训练 4 小时（`6,916` 局）；`zdh-rl-joint-v3-4h` 对 V4 达 **69.50%**，放开压力控时后的 `zdh-rl-joint-v3-4h-agg` 在 50 局测试中对 `zdh-v5-release` 取得 **59.00%**。
- **`zdh-rl-ctx-att-8h-agg`**：在观测中加入未落地伏笔记忆与空间注意力通道（累计训练 8h），对 `zdh-v5-release` 50 局 **52.00%**、对 `zdh-v4-search` 50 局 **65.00%**。
- **`zdh-rl-pol-att-10h-agg`**：将空间注意力直接接入策略头并用 `0.22s` 深搜老师蒸馏至 10 小时，是 RL 线最后定型的最终版本，内战以 **52.00%** 胜过 `zdh-rl-joint-v3-4h-agg`，对 `zdh-v5-release` 50 局 **51.00%**。

---

## 三、相关详细验收文档
- V4 冻结验收：[docs/zdh-v4-results.md](zdh-v4-results.md)
- V5 正式发布验收：[docs/zdh-v5-results.md](zdh-v5-results.md)
- RL 基础阶段记录：[docs/zdh-rl-results.md](zdh-rl-results.md)
- RL 深度搜索、联合训练与注意力实验记录：[docs/zdh-rl-depth-pressure-results.md](zdh-rl-depth-pressure-results.md)
- 已归档废弃模型索引：[docs/zdh-archived-versions.md](zdh-archived-versions.md)
