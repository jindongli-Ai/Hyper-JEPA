# 换电脑后如何继续 Hyper-JEPA

[首页](../README.md) · [方法](PIPELINE.md) · [实验台账](EXPERIMENTS.md) · [逐种子结果](RESULTS.md) · [复现](REPRODUCE.md) · [版本记录](../CHANGELOG.md)

## 先恢复上下文

```bash
git clone https://github.com/jindongli-Ai/Hyper-JEPA.git
cd Hyper-JEPA
git status -sb
git log -3 --oneline
```

已有工作区先检查未提交改动，再执行 `git fetch origin main`。本地干净且能快进时用 `git merge --ff-only origin/main`。打开仓库根目录，让 Codex 阅读 [AGENTS.md](../AGENTS.md) 和本页。可以直接给它这句话。

> 继续 Hyper-JEPA。先比对 GitHub 最新提交与本地工作区，再核对实验机实际队列、可用卡和已验证的模型。按实验台账推进。每完成一个版本就更新文档、测试、同步并核对远端提交。

GitHub 保存代码、协议和汇总。训练数据、权重、原始日志、逐局结果及连接凭据在私有环境中单独保管。新设备需要单独获得实验机访问权限。无法连接时仍可从公开材料阅读方法、复现合成实验、做代码检查，不能凭旧快照判断队列已停止。

## 当前阶段

**2027-01-03 · 优先保住 P04，P22 停在恒等检查。** 运行目录仍为 `run/proworld_26eef828`。北京时间 00:44 左右 P04 第 31 轮，92,000/302,300 步。第 30 轮验证损失 0.258756。当前开发机将先于训练结束而停止。先查旧进程，不要用历史时间估计替代实际日志。

1. 私有盘已核实保存作者源码、完整 HDF5、运行日志与断点。`handoff_0103` 内有轮询器、`watch.log`、`runtime.tar` 和 `runtime.sha256`。已验证第 30 轮 `e030/ready.json` 与 2,766,018,560 字节的补充依赖包。后续整轮以最新有效清单为准。环境包需要匹配的基础镜像。
2. 旧实例仍在工作时保留原作业。结束后按[跨实例续训](RESUME.md)核对最后一轮、启动一次单机四卡任务并复核首批。原实例等待评估的进程不会迁移。新入口只在训练成功后评估第 100 轮。尚未提交新实例任务。
3. 1 月 2 日 19:00 记录第 26 轮 77,400 步，第 21–25 轮平均 71.92 分钟。之前预计 1 月 6 日中午完成，未计停机、恢复和排队时间，需按新日志重估。

- P10 读 `p10_shell/queue.log` 末尾 `P10_COMPLETE 50`、`eval50/audit_shell.npy`、`eval50/audit.json`。50 局已完成，结果在[台账](EXPERIMENTS.md#p10-结果)。两局自检独立保留。
- P11 读 `p11_caps/summary.json`、`queue.log` 中的 `P11_COMPLETE`。已核查无坏样本或顺移重试。公开入口显式禁止邻近样本替换并打印索引摘要。实际运行用紧凑脚本，未输出该摘要。
- P12 已核对 `p12_shift_c/queue.log` 的 `P12_COMPLETE 50`、`eval50/shift.json`、`eval50/audit.json` 和 `eval50/cases.npz`。首段一致 50/50，全程一致 29/50。两个误差头只覆盖 2/50，停用其控制方案。前两次 `p12_shift` 与 `p12_shift_b` 为自检记录，不可拼到 50 局。
- P14 的 `p14_domain/domain.npz` 已齐，`D14_DONE` 后退出码 0。原版搜索相对同起点专家重放误差为 10.75 倍。先读 [P14 结果](EXPERIMENTS.md#p14-结果)，再读 [复现命令](PROWORLD.md#p14-至-p21-误差来源)。
- P15 至 P17 完成。读 `p15_commands/inputs.npz`、`pred.npz`、`p16_controls/replay.npz` 和 `p17_pool/g00.npz` 至 `g47.npz`、`DONE` 与各自 `queue.log`。P15 与 P12 首段物理距离一致 46/50，命中一致。P16 的裁剪、平滑均未提高首段命中。P17 的 48 个池只有 16 个独立起点。
- P18 至 P21 完成。读 `p18_prefix/prefix.npz`、`p19_axes/axes.npz`、`p20_joint/joint.npz` 和同目录 `means.npz`。P20 和 P21 共用一个队列，核到 `D21_DONE` 且进程退出码 0。P20 诊断依赖专家指令，P21 事后评分使用未来帧。仅用于分析，不能作为上线输入。各组数字见[实验台账](EXPERIMENTS.md#p20-结果)。
- **[P22 已暂停](EXPERIMENTS.md#p22-恒等检查未通过)。** `p22_first` 留存训练窗口核验和拟合记录。`p22_b/identity/eval50` 已有仿真 `DONE`、`audit.json`、`shift.json`，没有 `P22_OK`。首段只对齐 46/50，`queue.log` 记录非零退出。停止分组和联合采样，禁止补写完成标记。
- `summary.log` 已记录 `QUEUE_STOPPED`，只列 P01 和 P05。先用已有私有输出比对四个偏离窗口的首个动作差、候选与模拟状态，区分求解器与模拟器差异。重跑另开目录。
- [配对脚本](PROWORLD.md#p22-首块采样复现) 的基准分别指向 `p01_a/eval42`、`p05_ar08/eval42`、`p12_shift_c/eval50`。全程和前缀须分开报告。禁止将专家指令、真帧或 P11 离线头接入控制。

**先跑 Protocol A 主实验，Protocol B 排第二。** 看[实验协议](EXPERIMENTS.md#实验协议)再调度。P04 正是 A 的随机窗口复现，先查该作业和末轮评估，保留原种子、日程与输出目录。冻结基线后从同一版本分别做单模块对照。B 用独立的训练名单、归一化统计、权重与任务清单，待 A 的比较方案确定后再安排。D 系列的整轨迹开发集不作为 B 的结果。

**2027-01-01 · 优先复现作者版本。** 阅读 [ProWorld 复现命令](PROWORLD.md)和 [P01 结果](EXPERIMENTS.md#p01-最终结果)。运行目录为 `run/proworld_26eef828`。P01 三组各 50 局均已完成，物理审计 122/150，初始未达标子集 66/93。逐组证据在 `p01_a/eval{42,1337,3407}` 的 `DONE`、`author.txt`、`audit.json` 和 `cases.npz`。并行派发后原串行队列在已存在的目录退出，三组均有独立完成标记，不要重跑。P02 单卡短跑为 `p02_b`，P03 四卡短跑采用固定依赖的 `p03_b`，排除键名不一致的 `p03_a`。

**P04 已启动第一组从零训练。** 进入上述运行目录，核实 `p04_seed42/launch.pid` 对应进程及其子进程，查看 `p04_seed42/train.log`、`cache/p04_seed42/progress.jsonl`、每轮损失和便携断点的真实更新时间。打开新设备先查状态，禁止重复派发。当前只安排种子 42。2027-01-01 22:48 核实第 8 轮断点、验证损失 0.3104 和第 9 轮第 26,900 个全局训练步。每轮 3,023 批。查 `p04_seed42/after.pid` 和 `after.log`，正常结束后在同一节点执行 `--trained42`，检查第 100 轮和 302,300 步，逐行对齐 P01 起点。结果在 `p04_seed42/eval42`。节点释放或进程中断时需检查是否有可用断点及后续评估进程。勿重新提交 D11，D12 继续暂停。

**与复现并行的单变量实验。** 以下均在上述 ProWorld 目录下。先读[新实验台账](EXPERIMENTS.md#p05--固定-proworld-公开权重只改-cem-采样)，按[复现说明](PROWORLD.md)核对。不要把规划器改动和精度改动组合后归因于一个模块。

- P05 读取 `p05_ar08/verify.log`、`paired.json` 和三个 `P05_VERIFIED` 标记。仅改公开权重上的 CEM 噪声。核验对照为 `p01_a`，保留原始逐局证据。
- P06 有效输出为 `p06_precision_b/result.json`，首个目录因公开参数字典格式不匹配未完成。P07 训练梯度为 `p07_diag/result.json`。P08 配对短训查看 `p08_pair/probe.log` 和 `result.json`，应有 64 对更新、4 对验证，断点摘要与 P07 一致。所有副本独立于 P04。
- [P09 已完成](EXPERIMENTS.md#p09-最终结果)，无需重复派发。`p09_confirm/confirm.log` 有 `P09_CONFIRM_COMPLETE`，六个 `DONE` 齐全。用 `proworld_confirm.py` 重算 `base` 和 `variant`，与 `paired.json` 一致。新任务 120/150 → 124/150，初始未达标 55/83 → 57/83。区间含零，保留为候选。接下来先检查 P04 的新断点，继续保留原版训练和原版 CEM。

**2026-12-31 归档状态**　D01 已完成 76/76，失败 0，跳过 0。已验证 34/34 个模型，按原始记录复核 1,700 局。请勿重复启动本轮队列。后续实验单独命名，使用独立输出目录。

D02 多步检索和 D03 固定动作候选已完成，各覆盖 24 个几何模型。D04 已完成种子 42 的 288 条候选仿真。D05 至 D09 已完成并核验，分别有 36、24、4、30、18 组闭环评估，共 5,600 局，另外完成 D07 的 4 组训练。见[规划结果](PLANNER_RESULTS.md)、[跨轨迹复核](FOLLOWUP.md)及[台账中的预热对照](EXPERIMENTS.md)。运行状态保存在实验机 `run/d05_queue.json` 至 `run/d09_queue.json`。先前的 `engine/status.py` 主要读取 D01 的旧快照。

**2027-01-01 · 先复现、再逐个替换。** D10 已完成 12/12 组、核验 600 局。D11 种子 42 两个 100 轮训练及最终开发评估已完成，勿重复提交。核对 `run/d11/<task>42_hyp_time/DONE` 与 `eval/d11/full/<task>42_hyp_time/summary.json`。当前机器使用隔离的 `run/d11_code` 代码快照，老模型评估继续沿用原入口。D11 是向原文靠拢的独立实现，禁止将多项校准的总差值归为单个模块的增益。

D11 另在 22,500 步做了并行中途复核。断点与配对摘要保存在 `run/d11_interim/22500/`，模拟结果在 `eval/d11_interim/22500/`。该目录与 100 轮最终评估分开。见[台账](EXPERIMENTS.md#d11-最终结果)。相对 D10 的同种子双曲时间组，Cube-S 从 25/50 变成 27/50，Scene 从 17/50 降到 11/50。先在 Scene 上检查首次规划。可按窗口匹配 `eval/d10/full/scene42_hyp_time/results.jsonl` 和 D11 同名记录，筛出旧版成功、新版失败的 7 局。本地私有归档 `results/planning/d11_seed42/paired_audit.json` 保存了案例索引和配对结果。

D12 是前一阶段启动的探索。现已停掉其后续派发，保留种子 42 已启动的四组，另外八组暂缓。不要从旧的 `run/d12_queue.json` 推断运行状态，检查 `run/d12_hold.json` 与各组实际文件。不要自动续跑 D12。两个开发面板都已查看，不得作为首次报告的独立测试。

- D01 使用 Cube-S 与 Scene 的训练集，留出完整轨迹作为开发集。两个任务各有 3 个训练种子，5 个主模型，另各有 2 个单种子消融。34 个模型各训练一次、评估一次，加上 6 个标签生成作业、2 个复位审计，共 76 个作业。报告中的模型进度与调度器的作业进度分开看。
- [结果页](RESULTS.md)顶部有时间和验证数。先看全体、再看初始未达标的子集。首次记录时两个任务分别有 32/50、43/50 个窗口初始未达标，原始动作回放在这两组都达到 100%。新协议要重新审计。
- 三种子闭环中，Cube-S 的双曲图与双曲时间打平，Scene 双曲图多赢 6 局，但与欧氏图只净差 1 局。已检验相同 CEM 候选下的选择质量和候选覆盖，见[实验台账](EXPERIMENTS.md)。尚未解封独立测试集。
- 这轮使用环境专用启动器。公开版把解释器、设备、缓存和跨作业锁目录改为可配置项。已有队列使用原工作目录与原参数续跑。避免用新克隆直接覆盖在跑的目录。

## 实验机检查与归档

从实际运行目录执行，解释器与环境变量见[复现说明](REPRODUCE.md)。第一条只读状态。看到旧快照时核对进程、日志、断点和完成标记，先排除重复启动。

```bash
python -B engine/status.py
python -B engine/full_report.py --verify-checkpoints
```

- 若汇总退出码为 2，检查 `run/full_report.json` 的 `errors`、任务清单、完成标记和权重摘要。保留上次有效快照，记录失败原因。禁止把失效或尚未评估的模型记为零分。
- 把复核后的 `run/full_report.json` 通过私有连接取回本地 `results/full_dev/full_report.json`，执行 `python -B tools/render_results.py`。脚本只把汇总输出到 [RESULTS.md](RESULTS.md)。核对共同种子、分母、排除项和配对差。结论改变时给台账追加一条有日期的判断。只改了生成时间无需发布。
- 曾因共享盘写满中断。**40 GiB 是暂停派发的剩余空间阈值**。可用空间和配额要在实际挂载点上复查。恢复版原子写状态，空间不足时暂存到节点缓存。缓存随节点释放而消失。状态脚本会选时间较新的记录。
- `PAUSE` 暂缓新任务。`STOP` 使调度器停止派发并请求训练保存退出。恢复要确认旧进程已退出，使用原有参数和有效断点，保留历史日志。不要清掉在用的缓存、唯一可恢复的权重和支撑论文数字的逐局记录。

## 每个版本怎么发

Git 钩子由每个克隆单独启用。先读 [钩子](../.githooks/post-commit) 和 [同步脚本](../tools/sync_main.py)，检查本机是否已有钩子。未配置其他钩子时执行以下命令。

```bash
git config --local core.hooksPath .githooks
python tools/sync_main.py --check
```

默认从环境寻找 Python 3。也可以用 `git config --local hyperjepa.python "/absolute/path/to/python"` 指定本机解释器。该路径只存在本地 Git 配置中。原生推送需要可用的 GitHub 网络连接和本机已授权的 Git 身份。

1. 每个能独立复查的版本都更新 [CHANGELOG](../CHANGELOG.md)、方法或实验记录。按文件暂存，执行 `git diff --cached --check` 和 `git diff --cached`，确认没有敏感内容。
2. 用 `git commit -m "Hyper-JEPA vX.Y.Z · 这次改了什么"` 完成版本。钩子只在本地 `main` 提交后运行，只允许目标仓库和规定路径，逐个检查尚未同步的提交，使用普通快进推送。它不暂存、不监控每次文件保存，也不替代人工保密检查。
3. 对照 `git rev-parse HEAD` 与 `git ls-remote origin refs/heads/main`。钩子失败时本地提交仍在。核实原因并执行 `python tools/sync_main.py` 重试。`--check` 只做离线检查，本地 `origin/main` 可能过时。
4. Git 传输不可用时，让有权限的 Codex 用 GitHub 连接器读取远端、核对上个版本，再按原有提交顺序发布相同文件树。发布前后核对父提交、树和远端分支。连接器创建的提交可能有不同 SHA，保留本地历史以核对，禁止强推覆盖新提交。
5. 另一个人或另一台机器已经更新时先合并核对，解决分歧后再发。换机前务必从 GitHub 确认已收到提交。
