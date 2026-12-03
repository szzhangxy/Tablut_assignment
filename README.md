# JC4004 Tablut

本仓库包含 9×9 Tablut 课程机器人的提交候选，以及组员用来对弈、复盘和评估机器人版本的工具。机器人和面板均可用 Python 3.12 的标准库运行。课程提供的 [requirements.txt](required_files/requirements.txt) 列出了评测环境允许使用的第三方库。

## 启动面板

Windows 上双击 [启动观察面板.bat](启动观察面板.bat)。也可以在仓库根目录运行以下命令，再打开 [本机面板](http://127.0.0.1:8765/)。

```powershell
py -3.12 -B tools/observer/server.py
```

使用已安装的 Python 3.12 执行同一脚本也可以。面板运行期间保持服务终端打开，按 Ctrl+C 退出。

## 重启面板

双击[重启观察面板.bat](重启观察面板.bat)。脚本会先检查批次和服务归属，避免中断正在运行的实验或停止其他项目的服务。

- **对弈**：双方各选机器人版本或人类，可指定参与者一执攻、执守，或在开局时随机分配攻守。
- **批量测试**：选择机器人版本、局数和种子，支持换边和版本循环赛。实验建议和统计口径见 [protocol.json](experiments/protocol.json)。
- **决策复盘**：从历史对局进入。仓库随附 B-04 自对弈（105 步）和种子 42137 的超时样本（142 步），便于查看搜索记录和复现计时问题。样例来自既有实验。

## 开发与结果

根目录的 [TeamXX.py](TeamXX.py) 是当前提交候选。`bots/versions/` 保存供面板测试的独立版本快照和随机走子基线。评估新改动时请建立新版本目录，并登记到 [manifest.json](bots/versions/manifest.json)。

面板使用 [课程裁判](required_files/Tablut.py)。新对局、批次和汇总写入本地 `data/` 并由 Git 忽略。可以在面板导出 CSV，或用下面的命令校验本地棋谱。字段说明见 [SCHEMA.md](data/SCHEMA.md)。

```powershell
py -3.12 -B tools/observer/verify_records.py
```

在终端运行配对比赛、查看机器人耗时、检查批次完整性和导出统计报告的用法见[批次测试、计时与统计](experiments/benchmarking.md)。

## 提交前测试

把 [TeamXX.py](TeamXX.py) 放到课程提供的 `Tablut.py` 同一目录。课程框架通过 `Player.play_attacker(board)` 与 `Player.play_defender(board)` 调用机器人，每方每局累计思考时间为 60 秒。

## 提交

用实际组号替换 `TeamXX.py` 与 `ReportXX.pdf` 中的 `XX`，并在 MyAberdeen 上传这两份文件及运行必需的额外文件。截止时间为 2026 年 12 月 14 日 23:00（北京时间）。报告待完成。
