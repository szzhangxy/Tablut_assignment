# 批次测试、计时与统计

本文说明如何用现有课程裁判跑固定赛程，再用仓库内的两个标准库工具复核计时和成绩。
工具不重新实现对弈、裁判或棋谱重放：

- 跑固定赛程用 [arena.py](arena.py)（课程裁判 + `--versions V1 V2 --pairs N --seed SEED`，
  单场用 `--single A D`）。
- 重放棋谱用 [verify_records.py](../tools/observer/verify_records.py)。
- 计时看 [timer.py](timer.py)，批次统计看 [analyze.py](analyze.py)。
- 数据字段见 [SCHEMA.md](../data/SCHEMA.md)，实验口径见 [protocol.json](protocol.json)。

两个工具都只依赖 Python 3.12 标准库；不会联网、启动 GUI 或安装依赖。

## 1. 先跑批次，再分析

从仓库根目录执行（下面用 `v1-telemetry` 和 `v0-original` 举例，版本 ID 以
`bots/versions/manifest.json` 为准）：

```powershell
# 1) 用课程裁判跑固定赛程。arena 会写出 data/batches/<batch-id>.json 和
#    data/runs/<batch-id>-00001.json、-00002.json……
py -3.12 -B experiments/arena.py batch-benchmark --versions v1-telemetry v0-original --pairs 20 --seed 42000

# 2) 计时：按攻守 + 版本给出每步/每局耗时、预算剩余、遥测和最慢步
py -3.12 -B experiments/timer.py <batch-id> --format markdown

# 3) 统计：官方成绩、棋力子集、配对 bootstrap 和预检问题
py -3.12 -B experiments/analyze.py <batch-id> --format markdown
```

`arena.py` 的批次 ID 会出现在它写出的批次文件中；也可以直接看 `data/batches/`。
如果想先确认数据是否齐全，不计算统计：

```powershell
py -3.12 -B experiments/analyze.py <batch-id> --check-only --format json
```

### 输入形式

`timer.py` 和 `analyze.py` 都接受：

- 批次 ID，例如 `batch-2026-12-03`；
- 单局 run ID，例如 `batch-2026-12-03-00001`；
- 对应 JSON 路径，例如 `data/runs/B-04.json`。

批次按有序 `schedule` 映射到 `data/runs/<batch-id>-00001.json` 等序号文件。序号至少
五位；扫描只认 `<batch-id>-<数字序号>.json`，`batch-zdh-v3-v1-rep-00001.json` 不会
被当成 `batch-zdh-v3-v1` 的额外 run。赛程外但同前缀且数字合法的 run 会被判为赛程问题，
`--check-only`/`--strict` 返回非零。

近期批次每一步可能没有 `opening_id`，批次本身也可能没有；按 `protocol.json` 的
`default_opening_id`（当前为 `standard`）处理。因此批次/赛程默认标准开局时，run 明确写
非标准开局会被判为不匹配；直接单局没有赛程约束，可保留非标准开局作为描述性记录。

批次 JSON 可以放在 `data/batches/` 之外，用 `--data-dir` 指向 run 所在的 data 目录：

```powershell
py -3.12 -B experiments/analyze.py path/to/batch.json --data-dir data
```

历史 B-04 这类只有 run、没有批次文件的记录可以直接作为 `run ID` 或 JSON 路径分析；
缺失哈希、缺失耗时或仅摘要会保留为描述性结果，不会被置零或伪造。

## 2. 计时工具

```powershell
py -3.12 -B experiments/timer.py <batch-id>
py -3.12 -B experiments/timer.py <batch-id> --format json > timer.json
py -3.12 -B experiments/timer.py <run-id> --slowest 20
py -3.12 -B experiments/timer.py data/runs/B-04.json --format markdown
py -3.12 -B experiments/timer.py --version v1-telemetry --role attacker
py -3.12 -B experiments/timer.py --version v1-telemetry --role attacker --export-csv data/timer.csv
py -3.12 -B experiments/timer.py --format markdown
```

省略输入时，timer 依次分析 `data/batches/*.json`；没有批次时退回 `data/runs/*.json`。
`--version` 可重复，`--role` 可选 `attacker`/`defender`；过滤只影响分组、最慢步、
运行清单和导出，全局可靠性仍按输入 run 统计。未匹配任何 run/侧时报告过滤提示并返回非零。

### 样本与口径

- **逐步样本**优先取 `moves[].elapsed_seconds`。缺失的步会按 `(side, ply)` 用
  `decisions[].elapsed_seconds` 补齐；同一步只产生一个样本，不会把 moves 和 decisions
  的耗时重复累计。
- **每局总耗时**优先取 `attacker_elapsed_seconds` / `defender_elapsed_seconds`。
  只有总耗时缺失且该侧所有已测步都完整时，才用逐步样本求和重建，并标记
  `moves_sum` / `decisions_sum`。缺失耗时保持缺失，不按 0 填充。
- **遗留格式**：run 完全没有 `moves` 而有 `decisions` 时，才把 decisions 当作逐步样本，
  并给出 `legacy_decisions_only` 提示。
- **攻守 + 版本分组**：每一组输出每步、每局总耗时的样本数、均值、P50、P95、P99、最大值。
  分位数使用线性插值，位置 `(n - 1) * p / 100`。
- **预算**：优先用 run 的 `budget_seconds`，其次用 `protocol.json` 的
  `per_player_time_budget_seconds`（60 秒）。按每局每侧计算剩余预算，报告均值/最小值、
  超预算局数。watchdog/worker 失败 run 不进入计时样本，更不会被算作机器人超时。
- **遥测**：读取 `decisions[].completed_depth` 汇总完成深度；读取带 `nodes` 的决策，
  按 `sum(nodes) / sum(elapsed)` 计算吞吐。只有同时有可用节点的决策才进入吞吐；缺少耗时
  的决策单独计数，不伪造吞吐。
- **最慢步**：列出最慢的 N 步，包含批次/run ID、ply、攻守、版本和来源
  （moves 或 decisions）。
- **兼容性提示**：run 的 `plies` 与 `moves` 长度、或 decisions 的 `ply`/`chosen_move`
  与 moves 不一致时，计时报告用 `move_alignment` 提示，不静默按错误棋谱计时。
- **全局可靠性**：输入级统计 timeout、illegal_move、exception 的分子/分母/比例；
  worker/调度失败 run 跳过，不计入分母，也不按机器人超时处理。

JSON 输出只写标准输出；诊断和警告写标准错误，便于 `> timer.json` 后直接解析。
`--output PATH` 与 `--export-csv PATH` 可写文件；若目标解析后等于任一输入 batch/run，
工具拒绝覆盖并返回非零。普通报告文件仍可按惯例覆盖。

## 3. 统计分析

```powershell
py -3.12 -B experiments/analyze.py <batch-a> <batch-b> --format markdown
py -3.12 -B experiments/analyze.py data/batches/<batch-a>.json --format json
py -3.12 -B experiments/analyze.py <batch-a> --strict
py -3.12 -B experiments/analyze.py <batch-a> --check-only --format json
py -3.12 -B experiments/analyze.py <batch-a> --export-csv data/summary.csv
py -3.12 -B experiments/analyze.py <batch-a> --bootstrap 5000 --bootstrap-seed 7
```

`--output` 和 `--export-csv` 在写入前会把目标路径 resolve；若等于任一输入 batch/run，
拒绝覆盖并返回非零。普通报告文件仍可覆盖。

### 3.1 完整性与赛程预检

`analyze.py` 会按有序赛程逐槽检查：

- 批次 ID/文件名、`status`、`completed_games`、`total_games` 与赛程长度；
- 每条 run 的 `experiment_id`、`batch_id`、`players` 攻守角色、`seed`、`opening_id`；
- `version_hashes` 的格式与批次声明是否一致；批次声明了某侧哈希但 run 缺失时，按赛程
  校验的正式成绩和棋力子集都排除，并使 `--check-only`/`--strict` 非零；直接遗留单局
  可保留缺失哈希作为描述性记录；
- `result` 是否合法、对局是否完成、`plies`/`moves` 是否截断；赛程模式仅有摘要、没有
  moves/decisions 时不算正式成绩，直接遗留单局可保留为描述性记录；
- 赛程默认 `standard` 而 run 明确声明其他开局时按不匹配排除；
- 赛程中完全重复的项、重复 run、缺失 run、坏 JSON、赛程外 run。

`--strict` 在存在完整性或赛程问题时返回非零；`--check-only` 只做预检并同样在存在
阻断性问题时返回非零。机器人故障（超时/非法走法/异常）属于课程裁判会判负的合法结果，
不被视为数据完整性问题，但会在成绩统计中特别处理。

退出码：

- `0`：成功（非 `--strict` 时可能仍有警告，警告会写进报告/标准错误）；
- `1`：输入完全不可用，或 `--strict`/`--check-only` 发现阻断性问题；
- `2`：argparse 拒绝的命令行参数。

### 3.2 官方成绩与棋力子集

两组分数同时给出：

- **官方成绩**：按课程裁判判定的 `result` 计分。机器人超时、非法走法、异常造成的判负
  计入官方成绩。得分口径为胜 2、和 1、负 0；得分率
  `(wins + 0.5 * draws) / games`（即 `points / (2 * games)`）。
- **棋力子集**：把含机器人故障（`timeout`、`illegal_move`、`exception`）的对局整局剔除，
  避免把对手的故障算成自己的棋力胜利。

两套分数都排除：

- 人机对局（`players` 中有 `human`，按 `protocol.json` 不进入机器人标准强度汇总）；
- 调度/worker 失败（`worker_error`、`worker_timeout`、没有裁判胜负的机器人执行错误）；
- 缺失 run、坏 JSON、截断记录、身份不符（`experiment_id`/`batch_id`/角色/seed/开局）、
  哈希不符；
- 重复 run（同版本、同角色、同 seed、同开局、同哈希）只保留第一次出现，避免重复计分和
  伪重复样本。

按“版本 + 对手 + 攻守”输出 W/D/L、积分、得分率、胜率、均值/中位数/P95/最大耗时，
并另给按攻守汇总。耗时缺失单独计数，不按 0 填充。

报告会列出批次、`seed`、`opening_id` 和版本哈希（表格中显示前 8 位，JSON 中有完整值）。

### 3.3 全局故障率与分母

报告中的超时、非法走法、异常、故障、重复局面、重复记录率都同时给出分子和分母：

- 超时/非法/异常/故障率的分母是 **官方成绩局数**（`official_games`）；
- `repeated_position`（正式重复局面率）的分子是 `end_reason=repeated_position` 的
  已计分对局，分母同样是官方成绩局数；它区别于输入记录重复的 `duplicate`；
- 另给一张以所有数据可用 run（`data_runs`，不含缺失/坏 JSON/worker 失败）为分母的
  全局可靠性表，方便看被排除的故障事件；
- 重复记录率（`duplicate`）的分母是找到的 run 数（`runs_found`）；
- 缺失、坏 JSON、截断、哈希不符、worker 失败另行计数，不混进上述分母。

Wilson 95% 区间只用于二项比例（胜率、故障/超时/非法/异常率）。得分率含 0.5 分和局，
**不使用 Wilson 区间**。

### 3.4 换边配对与 bootstrap

配对键包含同一 matchup、双方哈希、`seed`、`opening_id`，并要求攻守互换：

1. 先在同一批次内找完整的一对 run（A 执攻 vs B，以及 B 执攻 vs A）；
2. 再把不同批次的不同 seed 合并到同一 matchup；
3. 同一 seed/开局/哈希的配对若重复出现，只保留第一次，不重复当独立样本；
4. 不同哈希不会被合并进同一配对或同一条跨批次样本；
5. 不完整配对只统计单局成绩，不进入配对 bootstrap，并给出提示。

对每个 matchup 报告：

- 官方与棋力子集各自的完整配对数、两个版本的分角色得分率；
- 配对内 A 相对 B 的得分率差（每对等权），以及固定种子、以完整配对为重采样单位的
  95% bootstrap 区间；
- 攻守（先手/后手）效应：同一批配对里攻方与守方的得分率差及其 bootstrap 区间；
- 配对差值分布、`seed` 列表、完整哈希。

默认 `--bootstrap 2000 --bootstrap-seed 0`；相同命令行会得到相同区间。配对太少、
差值退化（所有配对结果相同）或样本分布单一时，报告会明确写“只能作为方向性证据”。

## 4. 统计假设与已知限制

- 成绩只读取 run 的 `result`，不根据搜索分数重推胜负；棋谱本身用
  `tools/observer/verify_records.py` 复核。
- “官方”指课程裁判已给出胜负的记录；没有裁判胜负的 worker/调度错误不进入官方分母。
- 棋力子集是整局剔除故障局，不是只剔除故障方的一步或一局；这会损失对手的样本，
  但能避免把故障当成实力胜利。
- 重复 run 的判定包含哈希；同一版本 ID 但不同 SHA-256 是不同构建，不能合并成一个
  “独立样本”。
- 得分率区间只用配对/分组 bootstrap；Wilson 只处理二项比例，不能处理 0.5 分和局。
- bootstrap 假设配对是抽样单位；同一配对内的两局不是独立样本。没有完整换边配对时
  不提供配对效应。
- P50/P95/P99 用线性插值，和部分统计软件的默认算法可能略有差异；这是刻意固定的口径。
- 耗时是观察器读数，不是课程裁判的官方计时；课程规则仍以 60 秒预算和裁判判罚为准。
- 小样本、分布退化、组内只有一个结果、缺失耗时较多时，报告会给出证据局限提示；
  不要把宽区间当成确定性结论。

## 5. 复跑测试

```powershell
py -3.12 -B -m unittest discover -s tests -p "test_experiment_tools.py" -v
```

测试用临时 fixtures 覆盖：

- 机器人故障在官方成绩中计负、在棋力子集中剔除；
- `worker_timeout` 被排除且不计作机器人超时；截断 run、赛程仅摘要、声明哈希缺失、
  默认开局不符均被排除；
- 共享前缀批次不会互相误认，真正多出的数字序号 run 使严格模式非零；外部批次 JSON
  配合 `--data-dir` 可读取；
- 缺失 run、坏 JSON、严格模式非零退出；版本哈希不符从两套分数排除；
- 换边配对、跨批次不同 seed 合并、重复 seed 去重、不完整配对提示；
- W/D/L、积分、得分率、正式重复局面率、耗时均值/中位数/P95/最大值的具体数值；
- timer 的 moves 优先、decisions 不重复累计、缺失耗时不为 0、遗留格式、预算、
  遥测吞吐、最慢步、版本/角色过滤、全局可靠性和棋谱不一致提示；
- JSON 标准输出可解析，Markdown 含人读小节，CSV 导出，输出不覆盖输入，非法参数退出码 2。
