# 对局数据约定

## 文件和持久化

- `runs/<run-id>.json`：机器人互测完整记录。
- `human-games/<game-id>.json`：人机对局记录。
- `batches/<batch-id>.json`：实验设置、固定赛程、已完成场次和恢复进度。
- `batches/<batch-id>.live`：单局机器对弈的临时棋盘快照，场次结束后可丢弃。
- `observations.csv`：由 JSON 记录生成的可汇总索引，不是完整对局数据源。

JSON 文件是复盘的依据。CSV 可随时重建，展示版统计也能按批次、角色和对手重新计算。服务先写临时文件，再替换目标文件，避免进程中断留下半个 JSON。

## 对局字段

| 字段 | 含义 |
|---|---|
| `experiment_id` | 单局或人机对局唯一编号 |
| `batch_id` | 所属实验批次。人机对局为空 |
| `players` | 攻击方和防守方的版本 ID 或 `human` |
| `version_hashes` | 对局开始时机器人源码 SHA-256 |
| `seed` | 每个 bot 独立随机数流使用的种子 |
| `opening_id` | 使用的开局标识，当前为标准初始局面 |
| `result` | `attacker_win`、`defender_win`、`draw` 或执行错误 |
| `end_reason` | 捕王、国王逃脱、重复局面、超时、非法走法、异常等 |
| `moves` | 所有已接受走法，含执棋方和机器人/人类来源 |
| `boards` | 初始和每个已接受走法后的棋盘快照 |
| `decisions` | 有搜索遥测的机器人走法及候选信息 |
| `attacker_elapsed_seconds` | 攻击方机器人的总耗时；人类执攻时为空 |
| `defender_elapsed_seconds` | 防守方机器人的总耗时；人类执守时为空 |
| `timeout`、`illegal_move`、`exception` | 可靠性事件标志和异常信息 |

时间以 Python 3.12 当前运行环境的单调计时器测量。课程框架 60 秒规则决定比赛结果，记录器的读数用于诊断。

## 搜索遥测说明

Alpha–Beta 的 `score` 是当前代码的内部根节点分数。MCTS 的 `attacker_win_rate` 是本批随机模拟样本的比例。它不是已经校准的胜率。没有计算的遥测字段省略或留空。人类走法不生成机器人搜索分数。

## CSV 注入和复现

汇总 CSV 导出时把以 `= + - @` 开头的文本字段做兼容处理，避免电子表格把外来字符串当公式。复盘以相同课程引擎、版本 SHA、种子和逐步走法进行，不从候选分数倒推机器人“想法”。
