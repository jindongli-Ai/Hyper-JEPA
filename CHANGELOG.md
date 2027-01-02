# Hyper-JEPA 版本记录

版本号写在提交标题里。完整历史见 [main 提交记录](https://github.com/jindongli-Ai/Hyper-JEPA/commits/main/)。这里记录每次改变研究判断的证据。

## v0.7.1 · 2027-01-03

- 新增 [P04 整轮快照、检查和跨实例续训](docs/RESUME.md)。真实第 30 轮断点的 CPU 读取、摘要和补充依赖归档已核验。训练参数与评估预算保持不变。
- [P22 恒等检查](docs/EXPERIMENTS.md#p22-恒等检查未通过)首段 46/50 局对齐。记录退出原因和未执行的两组，不以总成功局数替代逐步一致性。
- 本地 58 项测试中 57 项通过，缺少 PyTorch 跳过 1 项。合成测试覆盖断点、快照、四进程协调与末轮评估调度。真实四卡续训和第 100 轮评估尚未验证。未发现独立随机状态字段，不能保证逐位复现。

## v0.7.0 · 2027-01-02

- [P22](docs/EXPERIMENTS.md#p22-首块采样对照) 提前进入公开权重上的闭环开发对照。新增训练窗口拟合、恒等检查、首块分组及联合采样、[配对统计](docs/PROWORLD.md#p22-首块采样复现)。P04 继续原版四卡训练。
- 本地 37 项测试中 36 项通过，缺少 PyTorch 跳过 1 项。实验机独立脚本已验证训练窗口、求解器自测和两局首段。公开模块尚未端到端复跑。正式对照与两局自测分开，尚未确认新方法收益。

## [v0.6.2](https://github.com/jindongli-Ai/Hyper-JEPA/commit/ae4c1ecf9cd1e0eecb350593be19e4165723f242) · 2027-01-02

- 补全 [P15 至 P21](docs/EXPERIMENTS.md#p15-结果)。在相同起点核对指令、渲染、动作干预和真实历史。记录失败的裁剪与平滑对照。单块联合恢复专家 z 和夹爪使误差降低 79.39%，只用于归因。
- P17 完成 1,536 条固定候选回放，P21 另执行 144 条均值计划。公开 [复现入口](docs/PROWORLD.md#p14-至-p21-误差来源)、统计与 [P22 采样设计](docs/ICML.md#固定回放后的下一项实验)。31 项 CPU 测试通过。结果来自实验机独立脚本，公开模块未在实验机端到端重跑。P22 尚未闭环评估。

## [v0.6.1](https://github.com/jindongli-Ai/Hyper-JEPA/commit/4c148ce35abb6590dc38d7f750a61d7c72cc0bce) · 2027-01-02

- [P12](docs/EXPERIMENTS.md#p12-正式结果) 完成 50 局。离线误差头转到执行动作后只覆盖 2 局。保留首段逐步一致与全程复现偏差。
- [P14](docs/EXPERIMENTS.md#p14-结果) 完成同起点的重渲染及专家回放。记录 P15 至 P17 的干预和固定候选计划，加入对应采集脚本。24 项 CPU 测试通过。各组共用开发起点，不能据此宣称新规划器的闭环提升。

## [v0.6.0](https://github.com/jindongli-Ai/Hyper-JEPA/commit/cb94b2e0e59f499827195f785f92c1f276861028) · 2027-01-02

- 新增 [ICML 研究设计](docs/ICML.md)、五步代价区间、CEM 均值最坏方向及临界尺度的 CPU 参考实现。尚未用其替换线上规划器。
- P10 完成 50 局，双精度下 3,000 轮固定半径均不改变前 30 名。P11 离线角宽缩小 6.49%，条件头 463/512 条五步全覆盖。P12 正在检查实际规划动作，首段与整局可重复性分开记账。
- 21 项 CPU 测试通过，包含 288 组小问题穷举、五步代价端点、时间对齐及原版配对评估。相同半径下的等价性不代表训练几何无效，离线覆盖不保证自适应搜索结果。

## [v0.5.10](https://github.com/jindongli-Ai/Hyper-JEPA/commit/ed42fa35eb14ba0773893d84c4a11224a18cdd67) · 2027-01-01

- [P09 新任务确认](docs/EXPERIMENTS.md#p09-最终结果)已完成。六组逐局重算与已存汇总一致，同权重的原版与相关采样分别成功 120/150、124/150。95% 配对区间包含零，未达确认标准。
- 核实原版 P04 已完成第 8 轮并写出断点，第 9 轮已记录到 26,900 步。保留原训练计划和评估流程。

## [v0.5.9](https://github.com/jindongli-Ai/Hyper-JEPA/commit/d916474c6079aa509512478a6ad72abdeb88e14d) · 2027-01-01

- 完成 [P05 规划器配对](docs/EXPERIMENTS.md#p05-最终结果)。只改变 CEM 采样，固定 ProWorld 公开权重，Cube Expert 从 122/150 提到 129/150，初始未达标子集从 66/93 提到 72/93。核对 15,000 个环境步，保留种子 42 的退步。P09 已启动。
- [P06–P08](docs/EXPERIMENTS.md#p06--冻结断点核对对比距离) 比较同一组点的 BF16、FP32 和 FP64 距离，在训练模式复核两侧梯度。两组各短训 64 步，严格命中从 24/1,536 升到 95/1,536，但真实动作预测距离变大。未将修正写入 P04。
- 增加 P09 的新任务选择与配对审计，固定三组共 150 条评估轨迹，全部与首批评估轨迹互斥。更新[接手步骤](docs/HANDOFF.md)和[复现命令](docs/PROWORLD.md)。通过六项本地测试及原版求解器的零相关一致性自测。

## [v0.5.8](https://github.com/jindongli-Ai/Hyper-JEPA/commit/ec07038419a6d8e6ddbed2574bfe2ee0a0da9af6) · 2027-01-01

- 确定[实验优先级](docs/EXPERIMENTS.md#实验协议)。Protocol A 按窗口随机划分训练与验证，作为 ProWorld 复现和逐模块对照的主实验。Protocol B 留出完整轨迹，作为第二优先级补充实验。早期开发结果维持原协议。
- 核对 P04 四进程配置、前两轮断点和验证损失。当前训练已采用 A，未重启或改动在训作业。B 尚未派发。区分 GeoWorld 式 17 与 ProWorld 自身的锥约束。

## [v0.5.7](https://github.com/jindongli-Ai/Hyper-JEPA/commit/e2599ebf8b84e9fc406901335d398b77f0f26838) · 2027-01-01

- 在[逐项对照](docs/BASELINE_REVIEW.md)中区分原作、LeWM 所链接的公共脚本、ProWorld 发布包与论文实跑证据。补充 Cube GCIQL 随机窗口配置、GeoWorld 的视频级划分限制、H-JEPA 论文与仓库部分四层结果差异。
- 更正上一版 [H-JEPA 的 Cube 预算](docs/BASELINE_SPLITS.md)。任务生成字段 50，正式评估 30 个环境步。[元数据核查工具](tools/hjepa_tasks.py)验证四份任务包的索引，每包 50 个互异的轨迹与起点组合，Cube 和 Push-T 各涉及 50 和 21 个轨迹 ID。未下载完整张量或重跑模型。

## [v0.5.6](https://github.com/jindongli-Ai/Hyper-JEPA/commit/18ee47006f3fc2e2e835ff0f1e57b16ea9ba09d9) · 2027-01-01

- 逐项核对 [ProWorld 表 1 各篇基线、GeoWorld 与 H-JEPA](docs/BASELINE_SPLITS.md)的原文和公开实现，分别记录训练与验证划分、规划任务来源和证据限制。LeWM 与 Sub-JEPA 的默认代码随机划分窗口，H-JEPA 的 Cube 则按完整轨迹留出最后 200 条。
- 结合 P02 重建的训练索引说明 P04 的适用范围。本次只更新文档，未改变训练或评估。

## [v0.5.5](https://github.com/jindongli-Ai/Hyper-JEPA/commit/af11f58449403383eaf39b4001c48ad7423b0755) · 2027-01-01

- [P01 结果](docs/EXPERIMENTS.md#p01-最终结果)已核实。作者公开权重在 Cube Expert 的三组评估共成功 122/150，初始未达标子集 66/93。[复查工具](tools/proworld_verify.py)核实 7,500 个环境步、示范回放与 P02 重建划分中的帧重合。
- 四卡短跑修正依赖版本后通过。为[训练入口](tools/proworld_train.py)增加版本检查、完整日程与进度记录，启动 P04 种子 42 从零训练。未完成论文的三次独立训练及 Scene 复现。

## [v0.5.4](https://github.com/jindongli-Ai/Hyper-JEPA/commit/ec30c537c342ba8c623b4a1aaa935d653fbd0f6a) · 2027-01-01

- [作者版本复现](docs/PROWORLD.md)已完成 310 个张量的严格加载、原模型前向、Cube Expert 两局预跑和 3 步训练验证。记录真实目标帧、物理复位、初始达标率及权重计数器。新增 CUDA 加载、评估审计、训练检查工具及审计单元测试。已派发三组各 50 局，四卡短跑等待评估结束。完整独立训练尚未开始。

## [v0.5.3](https://github.com/jindongli-Ai/Hyper-JEPA/commit/08caf96a607838b1b369da71f9cd17c421e03a43) · 2027-01-01

- 更正 [ProWorld 公开状态](docs/PROWORLD.md)，固定 GitHub 和 Hugging Face 来源。记录默认数据、目标函数、规划与评估流程的差异和缺少的 Scene 配置。[权重提取工具](tools/proworld_weights.py)已校验 310 个数值数组。尚未完成模型前向与闭环评估，D11 原始成绩不变。

## [v0.5.2](https://github.com/jindongli-Ai/Hyper-JEPA/commit/6719ee1db5d38d3f95d98262e8eee0374e0c5fa3) · 2027-01-01

- [D11 最终结果](docs/EXPERIMENTS.md#d11-最终结果)核验通过。两个任务完成 100 轮，使用种子 42 和 D10 原开发清单。Cube-S 最终 27/50，Scene 最终 11/50。Scene 相比 D10 同种子少赢 6 局，优先检查首次规划。尚未达到复现目标，D12 保持暂停。

## [v0.5.1](https://github.com/jindongli-Ai/Hyper-JEPA/commit/8c087fc4031e0f9c78b482f58b5f7cef8c5edca6) · 2026-12-31

- [实验台账](docs/EXPERIMENTS.md)核对 D11 两个任务的训练与开发轨迹、窗口和更新次数。利用另外两张卡并行复核 22,500 步的中间权重，Cube-S 23/50，Scene 14/50。沿用既有开发窗口，不增加独立样本数，100 轮基线仍在训练中。

## [v0.5.0](https://github.com/jindongli-Ai/Hyper-JEPA/commit/cb983a7dcb9d347d3b035fbc00b226dd33bb83f7) · 2026-12-31

- 先校准 ProWorld 基线，冻结后每次只改一个模块。补充[执行顺序](docs/EXPERIMENTS.md)、[复现与恢复](docs/REPRODUCE.md)及交接说明。
- D10 核验 12 组、600 局。保留 D01 模型与窗口，将每次搜索候选评估数从 1,000 增至 9,000，双曲时间组 Cube-S 和 Scene 分别增加 2.00、3.33 个百分点。该预算下双曲图与时间相差 +4.00、−0.67 个百分点，均无法确认稳定增益。
- D11 独立时间监督训练已启动。增加可选的动作通道卷积和按轮调度，保留旧模型默认值。完成新旧权重加载、动作输入、调度和 CEM 测试。D12 暂停后续派发，仅保留 4 组种子 42 的开发结果。

## [v0.4.3](https://github.com/jindongli-Ai/Hyper-JEPA/commit/8a2bbf79536a0e6438b94b4cd08e0e50dde841cf) · 2026-12-31

- [实验台账](docs/EXPERIMENTS.md)补充闭环案例审计。D05–D09 的 5,600 局覆盖 200 个不同案例，其中 151 个开局未达标。按源轨迹合并两批开发记录，分别报告平滑采样、几何与图标签的配对差异和投稿前待做的对照。本次复用原始记录，没有新增训练或测试集结果。

## [v0.4.2](https://github.com/jindongli-Ai/Hyper-JEPA/commit/709e0f6fa1fa7a235db720389d360038ed9cd3ef) · 2026-12-31

- D07 单种子在 Cube-S 有提高，Scene 两组各少赢 3 局，未达到补种子的条件。四个训练和四个评估均完成。
- D08 在另一批 100 条开发轨迹上复核 30 组。双曲图平滑采样相对独立噪声在 Cube-S 和 Scene 分别增加 8.67 和 6.00 个百分点。两项任务中相对同样平滑采样的欧氏图都只净赢 2/150 局。回放失败敏感性分析未改变方向。
- D09 新增 18 个预热对照。两批都看到预热模型换采样有正向点估计，但区间均含零。补充动作时间相关性的事后诊断。D05 至 D09 合计复核 5,600 条闭环结果，没有访问独立测试集。

## [v0.4.1](https://github.com/jindongli-Ai/Hyper-JEPA/commit/8b60a6775d43a5bc0f9d688191ab24ab1c7bdc67) · 2026-12-31

- 固定 D08 的新开发集清单，每个任务从 D01 闭环未用过的 50 条源轨迹各取一局。保留 D01 的四个模型组、原权重和三个训练种子。独立原动作回放在 Cube-S 与 Scene 初始未达标子集为 34/34 和 41/42。
- 增加 D07 权重与训练参数复核、D08 跨轨迹调度、逐种子对比与结果页生成器。加入回放失败窗口的敏感性分析。主对比保留全部窗口。

## [v0.4.0](https://github.com/jindongli-Ai/Hyper-JEPA/commit/52961b39f313107728975bfb8b2e97c63f01431d) · 2026-12-31

- 收齐 D05 与 D06 的 60 项对照，核验 3,000 条逐局记录。双曲图使用平滑采样后，在 Cube-S 和 Scene 分别提升 6.00 与 9.33 个百分点。Cube-S 上欧氏图依旧更强。高频反馈未改善成功率。
- 训练新增可选的同一起点动作排序损失。默认为 0，开启时比较记录动作和替换动作各自预测的后继。梯度、训练模式、随机数、全跳过与正负方向测试通过。
- D07 已开始 4 个单种子训练，后接相同窗口闭环评估。D08 的跨轨迹复核方案见[台账](docs/EXPERIMENTS.md)。

## [v0.3.0](https://github.com/jindongli-Ai/Hyper-JEPA/commit/583c02955945a5ed6801a0c2a1a5a90c424bb56c) · 2026-12-31

- 新增 D04 四组 CEM 动作交叉评分，完成 288 条候选的仿真审计。Scene 12 个起点中只有 2 个在首轮候选池内有解，四个模型都没有选对。
- 新增 D05 反馈频率和搜索预算的 36 项对照、D06 动作采样时间相关性的 24 项对照。冻结 D01 的模型、窗口及训练种子。详见[实验方案](docs/PLANNING.md)。
- CEM 候选、AR(1) 采样与配对统计自检通过。D05 已运行，D06 安排在 D05 成功结束后。未触及独立测试集。

## [v0.2.1](https://github.com/jindongli-Ai/Hyper-JEPA/commit/50c470fb8a865e10e793bddd0f018dcc09e28c47) · 2026-12-31

- 收齐 D01 的 76 个作业，34 个模型通过检查点和协议校验。复核 1,700 条逐局结果。[结果表](docs/RESULTS.md)新增训练种子间的均值与标准差，[实验台账](docs/EXPERIMENTS.md)新增配对胜负次数。
- Scene 双曲图相对双曲时间从前两个种子的 +2 变为三种子 +4 个百分点，对欧氏图只净赢 1 局。Cube-S 两个双曲组均值持平。没有独立测试集领先的证据。
- 补齐 D02 三种子，共 24 个几何模型。D03 用相同模型给 640 条开环仿真候选打分。Scene 初始未达标子集去掉原示范后没有可行候选。下一步检验实际 CEM 候选。
- 增加两个诊断的[运行命令](docs/REPRODUCE.md)。保持训练及闭环评估方法不变。

## [v0.2.0](https://github.com/jindongli-Ai/Hyper-JEPA/commit/0499793a4fe6eae006e7c6200dfd18307269e98d) · 2026-12-31

- 增加[实验台账](docs/EXPERIMENTS.md)、[复现说明](docs/REPRODUCE.md)、[交接步骤](docs/HANDOFF.md)和[结果页](docs/RESULTS.md)。区分试跑、正式开发对照及尚未做的测试。
- Cube-S 补齐双曲组第三个种子，图与时间的平均差由 −1 个百分点变为 0。Scene 前两个种子的平均差为 +2 个百分点。新增 16 个全量模型的 5 块预测诊断，区分记录动作检索与闭环控制。
- 增加结果页生成器、仓库协作约定和可选的提交后推送。训练算法、模型权重和评估协议沿用 v0.1.0。
- 在独立目录运行已发布代码，数据 5 项、图投票 10 项、几何 5 项、环境 2 项测试通过，调度预演列出 76 项。另通过配对统计、CEM 和固定动作候选的自检。未在空白环境重跑完整 GPU 训练。

## [v0.1.0](https://github.com/jindongli-Ai/Hyper-JEPA/commit/bdab978238409e3986a74efce2e062a3e6bdf1ff) · 2026-12-31

- 收录从视觉轨迹预测、跨轨迹投票、欧氏与 Lorentz 读出到 CEM 仿真评估的独立实现。公开启动器支持配置解释器、缓存、设备与可选的共享锁目录。
- 记录合成实验、23 个迷宫模型、11 个小数据操作模型和 640 条候选仿真。保留排名改善但第一步下降的负结果。
- 记录恢复逻辑和配对报告代码。大文件、原始运行目录、计算环境和访问凭据不进版本库。
