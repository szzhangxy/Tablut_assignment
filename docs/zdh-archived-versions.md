# 已归档模型索引（模型文件不在仓库内）

本文件是**仓库内的权威索引**：说明哪些模型版本被移出仓库、为什么、以及如何取回。
模型文件本身在维护者本机的 `jc4004-support/archive/versions/`（与仓库同级，不随仓库分发），
因此 clone 仓库后看不到它们的源码，但**每个版本的结论与 SHA 都记录在这里**，
需要复核时按 §4 取回即可。

- 归档日期：2026-12-05（V5 发布后）
- 归档前完整 manifest 快照：`jc4004-support/archive/manifest-before-archive.json`
- 现行 manifest：`bots/versions/manifest.json`（只登记仓库内现存版本）

## 1. 为什么移出

V5 发布后 `bots/versions/` 有 48 个目录，其中 27 个是已经给出结论、不再被任何工具、
测试或证据链引用的实验体。留在仓库里会让「哪个是提交件、哪个是死实验」不可读。移动而不是
删除，是因为这些目录承载着 `docs/` 里若干结论的源码证据。

## 2. 移出清单与理由

| 版本 | 移出理由 |
| --- | --- |
| `zdh-v3-classic-search` | 与 `zdh-v3-context-search` 同一 SHA-256（`8248d6e9…`）的历史别名，后者保留 |
| `zdh-proto-aggressive` / `-balanced` / `-conservative` / `-switch` | 手写风格原型（不搜索），已被训练导出的 `zdh-style-*` 取代 |
| `zdh-v4-opt-c2def` | 守方阶段评价单因素，78 局复核 44.23%，已证伪 |
| `zdh-v4-opt-c2role` | 角色权重单因素，20 对初筛 50%；V5 阶段以 `zdh-v5-role` 重测 200 局 48.00%，判舍弃 |
| `zdh-v4-opt-pvs` / `-nosample` / `-exactsample` / `-stop` / `-mlorder` | V4 单因素扫描，均未晋级（48.08% / 51.25% 等） |
| `zdh-v4-opt-fullorder-plyfix` | 可由 `experiments/build_v4_optimization.py --only fullorder-plyfix` 逐字节重新生成 |
| `zdh-v4-profile` | 对手画像实验版，四原型大多判「均衡」+ 单步 0.53–0.84 ms 超门槛，未过验收 |
| `zdh-v4-coeff-rl` | 8 系数策略梯度训练版，80 局确认 46.88%，未晋级 |
| `zdh-v4-rl` | 自对弈值修正版，200 局 48.50%（执攻 69.50% / 执守 27.50%），未达 +3 pp 门槛 |
| `zdh-v4-rl-resumed` | 续训三轮，提案 43.75% / 46.67% / 43.75%，均未通过换权重筛选 |
| `zdh-v4-rl-corrected` | 文档明确记录的**无效试跑**（行动方取反），从未作为证据 |
| `zdh-v4-attack-phase` / `zdh-v4-sampling` / `zdh-v4-stage3-control` / `zdh-v4-release-check` | 阶段性对照与发布检查的中间构建，结论已进 `docs/` |
| `zdh-v4-tune-block` / `-defender-58` / `-defender-82` / `-escort` / `-mobility` | 权重扫描网格点，方向性结论已并入权重调优文档 |

## 3. 仓库内保留的版本及原因

| 版本 | 用途 |
| --- | --- |
| `zdh-v5-release` | **正式提交件**，与 `submission/v5/TeamXX.py` 逐字节一致 |
| `zdh-v5-timepvs` | 发布件的同一份字节（源码内 `VERSION_ID` 保留此名） |
| `zdh-v5-timev5` | 纯时间分配器候选，用于隔离 PVS 的单独贡献 |
| `zdh-v5-role` | Phase 3 角色权重候选（200 局 48.00%，判舍弃，源码留档） |
| `zdh-v4-search` | 冻结基线：候选生成器的 BASE，多数工具与测试的参照 |
| `zdh-v4-ml` | 生成器摘取监督排序模块的来源 |
| `zdh-v4-stage1` / `zdh-v4-order-time` / `zdh-v4-phase` | `profile_v4.py` 与 `test_tactics_v4.py` 需要的历史内核 |
| `zdh-v4-opt-fullorder` | `test_v4_optimization.py` 直接引用 |
| `zdh-v4-plyfix` | E2 的对手版本，奇偶修复的证据载体 |
| `zdh-v3-context-search` | E3-A 的对手版本 |
| `zdh-style-aggressive` / `-balanced` / `-conservative` | E3-B 的三类风格对手（训练导出） |
| `zdh-v4-search-aa` | 与 `zdh-v4-search` 逐字节相同的孪生别名，只用于 A-vs-A 噪声底 |
| `random` / `v0-original` / `v1-telemetry` | 课程随机基线与项目原始版本（溯源用） |
| `v2-p0-budget` / `zdh-p0-budget` | 阶段 0 版本及其历史别名（旧批次 ID 引用） |

## 4. 如何取回某个版本

向维护者索取 `jc4004-support/archive/versions/<版本名>`，然后：

```powershell
Move-Item '<support>/archive/versions/<版本名>' 'bots/versions/<版本名>'
```

`bots/versions/manifest.json` 不会自动补条目；如需登记，从
`manifest-before-archive.json` 里取回对应条目（其中含 `sha256`，可与源码核对）。
