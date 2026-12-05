# 训练数据包

`runs-20261205.zip` 是本项目 2026-12-05 之前产生的全部对局记录，用于**离线训练与复核**。
原始 `data/runs/*.json`（3757 份、511 MB）因体积原因不直接入库，改以本压缩包分发。

| 项目 | 值 |
| --- | --- |
| 文件 | `data/datasets/runs-20261205.zip` |
| 体积 | **43.2 MB**（原始 JSON 511.3 MB，压缩比约 11.8x） |
| SHA-256 | `527994f98bc6c6a0a71bfacd3a68173a85507d7e25979a056b23f92262d93814` |
| 对局数 | **3757** 份 |
| 批次 | 46 个（`data/batches/*.json` 已直接入库） |
| 生成时间 | 2026-12-05 |

## 恢复方法

```powershell
# 在仓库根目录执行，解压到 data/runs/
Expand-Archive -Path data\datasets\runs-20261205.zip -DestinationPath data\runs -Force
```

解压后 `data/runs/` 会多出 3757 个 `*.json`；`data/runs/` 被 `.gitignore` 排除，不会污染工作区。
校验解压结果：

```powershell
py -3.12 -B tools/observer/verify_records.py      # 应全部"通过"
```

## 每份记录里有什么

字段定义见 [data/SCHEMA.md](../SCHEMA.md)。训练用得上的主要是：
- `moves[]`：逐手 `side` / `move` / `kind`（`opening` 为开局前缀）
- `boards[]`：每手之后的棋盘快照（9 行字符串），可直接构建局面
- `decisions[]`：每手决策遥测 —— `completed_depth`、`nodes`、`score`、`bound`、`time_control`、`sampling`
- `result` / `end_reason` / `opening_id` / `opening_plies` / `version_hashes`

## 按批次分布（前 20）

| 批次前缀 | 对局数 |
| --- | ---: |
| `batch-v4-opt-screen` | 280 |
| `batch-p0-fullorder-even100-20261204` | 200 |
| `batch-v4-final` | 200 |
| `batch-v4-rl-e8` | 200 |
| `batch-v5-p2-even100-20261205` | 200 |
| `batch-v5-p3-role-even100-20261205` | 200 |
| `batch-v4-weight-screen` | 160 |
| `batch-v4-opt-feature-confirm` | 156 |
| `batch-p0-fullorder-mixed60-20261204` | 120 |
| `batch-v4-e5a` | 120 |
| `batch-v4-e5b` | 120 |
| `batch-v4-s3-v3` | 120 |
| `batch-v5-p2-mixed60-20261205` | 120 |
| `batch-v5-p2-vs-v3-even60-20261205` | 120 |
| `batch-a6ea95bf62f5` | 112 |
| `batch-v5-p0-baseline-aa-20261205` | 100 |
| `batch-p2-exactsample-even40-20261204` | 80 |
| `batch-p2-pvs-even40-20261204` | 80 |
| `batch-s1-base` | 80 |
| `batch-v4-coeff-rl-confirm` | 80 |

## 哪些工具会用到它

| 工具 | 用法 |
| --- | --- |
| `tools/ml/label_v4_search.py` | 用固定深度搜索给局面打精确标签，输入就是 `data/runs` |
| `tools/ml/v4_style_models.py` | 拟合三类风格偏好并导出 agent |
| `tools/ml/train_ordering.py` | 在标签上训练监督排序模型 |
| `tools/ml/train_selfplay.py` / `train_v4_coefficients.py` | 自己生成对局，不依赖本数据包 |
| `experiments/analyze.py` / `v5_report.py` | 统计与机制指标复核 |
| `tools/observer/verify_records.py` | 全量回放校验 |

数据包不含 `data/batches/*.live`（运行中状态文件）与 `data/batches/*.log`。
