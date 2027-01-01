# ProWorld 逐项对照、GeoWorld 与 H-JEPA

2027-01-01。本文核对的是论文报告、作者公开代码和发布数据。下列成功率都来自引文，未新增训练。另见[逐篇切分源码](BASELINE_SPLITS.md)、[本组 P01–P04](EXPERIMENTS.md)与[ProWorld 版本差异](PROWORLD.md)。

**最影响对比的是任务怎样产生。** 同样叫 Cube，ProWorld 正文写 Play，公开包默认 Expert，H-JEPA 用 Expert 的最后 200 条再筛抓取。对同一模型，随机窗口验证、随机行抽闭环任务、按未见轨迹测抓取，回答的是三个不同的问题。

## 三套代码分别怎样切分

下面的“窗口”均指先列出轨迹内的连续片段，再按片段索引随机分训练和验证。前两列不等于 ProWorld 实跑版本。第三列只列在作者[固定发布包](https://huggingface.co/datasets/lzhts1/ProWorld/blob/26eef828d49d7319bfc1798d3138773830a49c8a/le-wm-main.zip)里能定位的实现。空缺表示没有找到足够证据，不代表作者没做实验。

| 表 1 对照 | 各方法自己的公开实现 | LeWM 链接的 Stable Worldmodel 脚本 | ProWorld 发布包 |
|---|---|---|---|
| LeWM | 窗口 90/10 | [窗口 90/10](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/scripts/train/lewm.py#L97-L132) | 窗口 90/10 |
| C-JEPA | Push-T 训练与验证按轨迹，分别切窗 | 未定位到相应入口 | 未见对象槽训练、遮蔽和匹配配置 |
| GCIQL | OGBench 按轨迹分文件 | [带目标的窗口 90/10](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/scripts/train/gciql.py#L53-L95) | 有 Cube Expert 窗口 90/10 配置 |
| GCIVL | OGBench 按轨迹分文件 | [带目标的窗口 90/10](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/scripts/train/gcivl.py#L50-L92) | 未见独立入口 |
| PLDM | Wall 等主训练入口未建验证集 | [窗口 90/10](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/scripts/train/pldm.py#L107-L151) | 未见完整实现 |
| EB-JEPA | Two Rooms 按批模拟训练与验证数据 | 未定位到对应控制入口 | 未见具体训练配方 |
| TD-MPC2 | 经验回放在轨迹内采样 | [建连续片段](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/scripts/train/tdmpc2.py#L111-L117)后[随机分 90/10](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/scripts/train/tdmpc2.py#L192-L197) | 未见图像目标转奖励的实现 |
| Sub-JEPA | 窗口 90/10 | 使用自己的 LeWM 改版 | 找到状态探针，未见视觉主训练 |
| GeoWorld-Style | 原版 GeoWorld 按源视频分组 | 不适用 | 附录 E 给出代理实现伪代码，未给划分 |
| Random | 每步从动作空间均匀抽样 | 不训练 | 评估入口可切随机策略 |

[LeWM README](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/README.md#L66-L73)指向公共脚本。上述五个脚本的比例分别见 [LeWM](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/scripts/train/config/lewm.yaml#L10-L11)、[GCIQL](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/scripts/train/config/gciql.yaml#L19-L34)、[GCIVL](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/scripts/train/config/gcivl.yaml#L19-L34)、[PLDM](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/scripts/train/config/pldm.yaml#L9-L12) 和 [TD-MPC2](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/scripts/train/config/tdmpc2.yaml#L14-L26)。普通数据集[按片段编号索引](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/stable_worldmodel/data/dataset.py#L48-L55)，加目标后的 [GoalDataset 仍按片段计数](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/stable_worldmodel/data/dataset.py#L524-L545)。TD-MPC2 在公共库默认仍需指定数据，默认目标键为状态。不能据此认定 LeWM 或 ProWorld 跑过这五份特定脚本。

**包内核查记录。** 复核 103 个压缩包条目，文件摘要见[校验记录](PROWORLD.md)。下列行号相对压缩包内文件。GitHub [公开目录](https://github.com/lzhts1/ProWorld/tree/704671c14a1c2b4b3cede16b9de2fa5cb6e3232b)内容较少。

- **LeWM** 的 `train.py` 第 1049–1078 行及 `config/train/lewm.yaml` 第 1–17 行可核对 90/10、默认种子 3072、100 轮、从零初始化。默认数据是 PushT，切到 `data=ogb` 指向 Cube Expert。
- **GCIQL** 的 `gciql.py` 第 61–111、499–518 行与 `config/train/gciql_cube_npu.yaml` 第 7–49 行给出 Cube Expert、4 帧、步距 5、种子 42、批量 128、10 轮、DINOv2-small 视觉特征，关闭本体感知。先包装 GoalDataset 再随机分 90/10。第 915 行入口默认找 `config/gciql.yaml`，包内只有嵌套的 Cube 配置。需指定实际配置，无法从这一份脚本推出 GCIVL 也如此。
- **ProWorld 自身**的双曲训练在 [train_hyperbolic.py](https://huggingface.co/datasets/lzhts1/ProWorld/blob/26eef828d49d7319bfc1798d3138773830a49c8a/train_hyperbolic.py#L1447)按窗口切分。`eval.py` 第 870–934 行和 `eval_hyperbolic.py` 第 997–1034 行另选合法行。包内 `split_h5_by_episode.py` 做存储分片，不能证明按轨迹留出。Scene 所需特定配置未齐。
- **表 4 的 AntMaze-L 探针**衡量线性和 MLP 读出物理变量的能力。`probe_lewm_mse.py` 第 57–65、414–424 行，`probe_hyperbolic_mse.py` 第 75–83、437–447 行，`probe_subjepa_proworld_state.py` 第 233–255 行默认至多抽 50,000 行，随机分训练/验证/测试 80/10/10。最后一份第 97–102 行输入为 qpos 与 qvel。该文件不能证明表 4 实跑方式，更不能拿 80/10/10 解释表 1 的闭环成绩。

## ProWorld 同表比较

[表 1、表 14、附录 E 和 G](https://arxiv.org/html/2608.01926v1)。成功率单位为 %。表 1 对学习方法报告三个训练种子 42、1337、3407 的均值 ± 标准差，Random 仅给点估计。公开评估配置的 50 局不是每行都有实跑清单的证明。

| 方法 | PushT | Cube-S | AntMaze-L | Scene |
|---|---:|---:|---:|---:|
| LeWM | 83.33±4.04 | 71.33±3.06 | 22.00±4.00 | 57.33±2.49 |
| C-JEPA | 66.67±3.77 | 48.00±7.12 | 20.67±0.94 | 48.00±1.63 |
| GCIQL | 10.00±3.27 | 62.00±1.63 | 23.33±3.40 | 40.67±6.18 |
| GCIVL | 14.00±8.49 | 64.00±4.32 | 18.67±2.49 | 45.33±6.79 |
| PLDM | 80.67±2.49 | 57.33±2.49 | 22.67±3.77 | 58.67±5.25 |
| EB-JEPA | 77.33±2.49 | 56.67±1.89 | 19.33±2.49 | 67.33±0.94 |
| TD-MPC2 | 4.00±1.63 | 44.00±4.32 | 18.67±0.94 | 46.67±3.40 |
| Sub-JEPA | 77.33±5.25 | 46.00±0.00 | 19.33±2.49 | 58.67±4.71 |
| GeoWorld-Style | 72.67±3.06 | 53.33±4.16 | 18.00±2.00 | 51.33±2.49 |
| Random | 0.00 | 42.00 | 14.00 | 36.00 |
| ProWorld | 94.00±2.00 | 77.33±1.15 | 32.00±2.00 | 69.33±0.94 |

按表中显示的均值，ProWorld 相对各列最强对照的优势依次为 **10.67、6.00、8.67、2.00 个百分点**。前两列最强是 LeWM，后两列分别为 GCIQL 和 EB-JEPA。四列平均约 6.84 个百分点。论文的 9.67 是固定对 LeWM 计算。Scene 的 2 个百分点对应每 50 局约 1 局的量级，仅凭均值无法宣称显著。

| 论文任务 | 原文离线数据 | 目标与执行 | 复现差异 |
|---|---|---|---|
| PushT | 20,000 条专家轨迹，平均 196 步 | 公开配置目标偏移 25，表 14 预算 50 | H-JEPA 的 Push-T 文件计数与目标跨度不同 |
| Cube-S | visual-cube-single-play-v0，1,000 条 × 1,000 步 | 未来目标偏移 25，预算 50 | 公开配置 Cube Expert，10,000 条 × 200 步。P01 实测取片段末帧 t+24 |
| AntMaze-L | antmaze-large-navigate-v0，1,000 条 × 1,000 步 | 公开配置偏移 50，表 14 预算 100 | 包内配置指定视觉版 Large，H-JEPA 用 Medium 且额外输入本体感知 |
| Scene | visual-scene-play-v0，1,000 条 × 1,000 步 | 偏移 50，预算 100 | 需按未来状态绑定方块、按钮、抽屉和窗户 |

附录 G 对 OGBench 从同一轨迹选起点及未来目标，预算内任一步发生环境终止即记成功。表 14 的 ProWorld 自身每轮 CEM 采 300 条、选 30 条、优化 30 轮，预测长度分别为 5、5、15、5 个动作块，块长为 5、5、1、5。论文概述数据和预算对齐，未逐项公开四个环境的训练命令、权重来源、切分索引及起点清单。GCIQL 和 GCIVL 直接执行策略，不应给它们套上 CEM 迭代数。

## 每个对照的原始方法与可比范围

下列数值仅在各自实验内部解释。除随机策略外，逐行按表 1 的引用回查。数据切分代码另见[逐篇来源](BASELINE_SPLITS.md)。

| 方法和出处 | 原作怎么学、怎么评 | 原作报告及复现时要核对的变量 |
|---|---|---|
| [LeWorldModel 图 6](https://arxiv.org/pdf/2603.19312v3#page=7) | 像素端到端编码，动作条件未来特征预测加 SIGReg 防坍缩。用 CEM 找终点特征接近目标的动作。 | Push-T 96、Cube 74。[附录 E、F](https://arxiv.org/html/2603.19312v3)给 10 轮，目标偏移 25、预算 50。规划细节列 PushT 30 轮、其余 10 轮。公开 [训练默认 100 轮](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/train/lewm.yaml#L10-L18)、[CEM 默认 30 轮](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/eval/solver/cem.yaml#L4-L8)。不能用默认值代替论文指令。 |
| [Causal-JEPA 表 6、附录 C 和 G](https://arxiv.org/html/2602.11389v2) | 使用对象槽，训练时遮蔽对象做预测，规划时用匈牙利匹配对齐槽位。Push-T 用 4 个对象槽。CEM 300 候选、30 精英、30 轮，每次执行 25 步，总预算 50。 | Push-T 88.67。原文按终点位置误差小于 20 且角误差小于 π/9 计成功。18,410 训、21 验，公开[规划示例](https://github.com/galilai-group/cjepa/blob/412337d0210bf98cee2ca90c3586ab2ea7ca519e/scripts/pusht/test_planning.sh#L9-L24)指定训练文件。ProWorld 只概述预测表征，未见槽模型适配其他三个环境的细节。 |
| [GCIQL，OGBench 表 2](https://arxiv.org/html/2410.20092) | 目标条件 Q 与 V，重标目标后提取策略。原版按预设任务重置，像素任务按 4 个种子、5 个测试目标汇总。 | visual-cube-single-play 30±5、visual-scene-play 12±2。ProWorld 采用同轨迹未来目标，原版 30 和其 62 不构成同一测评的增益。 |
| [GCIVL，OGBench 表 2](https://arxiv.org/html/2410.20092) | 只拟合目标条件 V，不单独学 Q。[LeWM 附录 C](https://arxiv.org/html/2603.19312v3)对两种离线 RL 都用优势加权回归提取策略。 | 相同两项为 60±5、25±3。核对输入是否含本体状态、目标重标信号、策略提取和任务来源。[原版运行入口](https://github.com/seohongpark/ogbench/blob/b001b0d36f03b6eb36d3c4ffbbc04d184a8c366f/impls/main.py#L113-L133)默认每任务 20 局。 |
| [PLDM 表 2](https://arxiv.org/html/2502.14819) | 无奖励数据训练潜动力学，VICReg 类约束加逆动力学。原作规划使用 MPPI，默认每步重规划。 | Two Rooms 预算 200 步，优质数据 97.8±0.7，移除穿门轨迹后 34.4±2.7，3 种子标准误。Push-T 78、Cube 65 来自 LeWM 图 6 的移植。需对齐控制器和多项损失权重。 |
| [EB-JEPA 表 4](https://arxiv.org/html/2602.03604) | 原作是一套 JEPA 库。与控制相关的是动作条件视频模型，模拟跨房间移动，预测多步潜变量，带逆动力学等正则。 | 随机墙 Two Rooms，MPPI 全程代价 97±2，CEM 全程代价 96±2，MPPI 仅终点 89±2。每项为 3 种子 × 3 检查点 × 20 局。Scene 67.33 来自 ProWorld 移植。 |
| [TD-MPC2 图 4、表 1](https://arxiv.org/html/2310.16828) | 隐式世界模型学习动力学、奖励和价值，用策略先验辅助 MPC。104 个在线控制任务，另有 80 任务离线训练。 | 离线 545M 转移、317M 参数模型得 70.6 归一化分。该指标不能换算成 Cube 成功率。要确认从哪获得奖励、如何输入目标图、是否用额外状态。 |
| [Sub-JEPA 表 1](https://arxiv.org/html/2605.09241v1) | 保留 LeWM 主干，将高斯正则改为固定正交子空间。维数 192，PushT 16 个子空间，其余 32 个。[复现命令](https://github.com/intcomp/Sub-JEPA/blob/ef945ed434ce529bc7c5f1995f2e1cf173954843/README.md#L133-L152)为 10 轮。 | 6 个随机种子，PushT 89.00±5.33、Cube 76.33±5.99，同表 LeWM 为 84.67±6.53、67.33±5.01。作者[评估示例](https://github.com/intcomp/Sub-JEPA/blob/ef945ed434ce529bc7c5f1995f2e1cf173954843/README.md#L155-L169)对同一路径切换种子，不宜自动解释为 6 次独立训练。 |
| [GeoWorld-Style，ProWorld 附录 E](https://arxiv.org/html/2608.01926v1) | 用官方 LeWM 编码器和预测器权重，Lorentz 映射，教师强制与展开预测，双曲能量和三角正则，共用 CEM 预算。 | 这是 ProWorld 团队的代理对照。Cube-S 53.33 来自机器人适配。伪代码未展开 `triangle_reg`，预训练见过哪些轨迹也待核。 |
| [Random，ProWorld 附录 E](https://arxiv.org/html/2608.01926v1) | 每步独立均匀抽动作，不读取目标。 | Cube-S 42、Scene 36。建议同时报初始达标、不动策略、全体和初始未达标子集。随机策略成功率不能当成初始达标率。 |

**一个必须解释的排名反转。** Sub-JEPA 相对 LeWM，在自己论文的 Cube 上为 +9.00 个百分点，在 ProWorld 里为 −25.33 个百分点。在 PushT 同样从 +4.33 变为 −6.00。数据、初始化、训练、候选数、评估任务及种子口径都可能改变结果。现有证据无法把反转归因给某一个因素。复现时应先固定同一批输入和目标，仅换全空间与子空间正则，保留两边的完整配置。

## GeoWorld

[CVPR 2026 论文 §4](https://arxiv.org/html/2602.23058v2#S4) · [项目页](https://steve-zeyu-zhang.github.io/GeoWorld/) · [代码](https://github.com/steve-zeyu-zhang/GeoWorld/blob/d76f3257609d6e32d6621efbcae62e70e52f1379/README.md) · [权重](https://huggingface.co/SteveZeyuZhang/GeoWorld)

给教学视频的起点和目标，预测中间的离散动作序列。SR 要求整串标签都正确，mAcc 按位置统计，mIoU 衡量动作集合重叠。机器人 SR 看执行后环境是否成功，两者分表。原版用冻结的 V-JEPA 2、可学曲率的 Poincaré 球和动作条件预测器。监督学习后用记录动作展开，把折扣预测能量反传给预测器和曲率。[官方实现说明](https://github.com/steve-zeyu-zhang/GeoWorld/blob/d76f3257609d6e32d6621efbcae62e70e52f1379/docs/METHOD.md#L98-L133)所称 GRL 没有额外策略网络，离散 CEM 默认 800 候选、80 精英、10 轮。

| 数据 | 论文介绍的数据规模 | [公开元数据和切分说明](https://github.com/steve-zeyu-zhang/GeoWorld/blob/d76f3257609d6e32d6621efbcae62e70e52f1379/docs/DATA.md#L46-L75) | 论文表 2 视频版 SR，3 步 / 4 步 |
|---|---|---|---|
| CrossTask | 4,700 视频，83 个任务 | 18 个主任务有标注，共 2,750 条，默认 2,390 训、360 验，无默认测试名单 | ViT-g384 的 V-JEPA 2 为 50.16 / 35.01，GeoWorld 为 51.71 / 37.04 |
| COIN | 正文 11,287 视频，180 个任务 | 固定标注列 11,827 条，默认 9,030 训、2,797 测，无默认验证名单 | V-JEPA 2 为 42.74 / 31.63，GeoWorld 为 45.29 / 33.29 |

元数据条数不等于实际可用视频数或评估窗口数。公开代码按源视频 ID 分组，[组内取窗口](https://github.com/steve-zeyu-zhang/GeoWorld/blob/d76f3257609d6e32d6621efbcae62e70e52f1379/geoworld/data/dataset.py#L23-L68)。论文没给逐视频名单，仓库也注明未验证默认划分与论文规划基准一致。不能把 COIN 两个不同的总数或 CrossTask 的动作定位验证集直接当成论文测例数。

**实现中值得复核的一项。** [CVF 补充表 4](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Zhang_GeoWorld_Geometric_World_CVPR_2026_supplemental.pdf#page=13)报告调节 β 后 SR 有变化。但作者[方法说明](https://github.com/steve-zeyu-zhang/GeoWorld/blob/d76f3257609d6e32d6621efbcae62e70e52f1379/docs/METHOD.md#L102-L115)和[损失代码](https://github.com/steve-zeyu-zhang/GeoWorld/blob/d76f3257609d6e32d6621efbcae62e70e52f1379/geoworld/losses.py#L40-L56)指出，对满足三角不等式的距离，式 17 的 max(0, d02 − d01 − d12) 在精确算术下恒为零。无法仅据该表归因于这个梯度。ProWorld 的代理函数又多传入目标，不能据此推断其实现也恒为零。

## H-JEPA

[2026-10-05 首版](https://arxiv.org/html/2610.06805v1) · [2026-11-01 修订版](https://arxiv.org/html/2610.06805v2) · [仓库](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/README.md) · [数据卡](https://huggingface.co/datasets/jepa-world-models/h-jepa)。两版附录 B、E 在本次核对的切分和正式预算上相同。这里的 H 是 Hierarchical，研究时间尺度的分层，和 GeoWorld 的双曲表示是不同设计。

**方法。** 第 1 层每步覆盖 5 个环境步，此后逐层加倍。每层有动作条件预测器，上层编码更抽象的状态和宏动作，端到端联合训练。HWM 对照将上层状态编码器设为恒等映射，用于区分分层搜索与分层表征。规划时自上而下传子目标，AdamW 通过潜空间展开优化动作，至多 90 轮，每 10 个环境步重规划。先在另一套任务上按每局平均 100 TFLOPs 的上限选候选数，再固定设置测最终 50 个任务。CEM 的迭代次数不能直接与其梯度步数等同。

### 任务文件核验

核对[作者公开的四份任务包](https://huggingface.co/datasets/jepa-world-models/h-jepa/commit/0ce30a1343a46483e680a012c9328675fb57f87c)。每个包的 50 个 (轨迹 ID, 起点) 组合互异。每个环境的同一组任务重复用于种子 42、43、44，模型和规划种子配对。三次运行可得到 150 个结果，独立任务仍只有 50 个。

| 环境 | 训练与验证 | 任务包和实际采样 | 生成文件的预算字段 → 正式环境步数 |
|---|---|---|---|
| Cube | [按顺序切整条轨迹](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/scripts/data/split_cube.py#L15-L24)，前 9,800 训、后 200 验。H-JEPA [8 轮](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/config/train/base/cube.yaml#L71-L74)，平层 LeWM [10 轮](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/config/train/cube_lewm.yaml#L6-L9) | cube_single_expert_val，200 个候选，seed 42，50 个不同轨迹 ID。先找首次抬升，再回溯接触开始时刻。[每条最多一个候选](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/scripts/generate_dataset_eval_trajs.py#L253-L295)，[无放回筛选](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/scripts/generate_dataset_eval_trajs.py#L346-L365)，配置长度 20 | 50 → [30](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/config/eval/cube_l3.yaml#L92-L98) |
| Push-T | [训练、验证文件分开](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/config/train/base/pusht.yaml#L5-L6)，18,685 训、21 验。验证文件由 DINO-WM 验证数据转换 | [从验证文件分层抽取](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/README.md#L202-L211)，配置长度 75。实读 21 个轨迹 ID，1 条出 1 局、11 条各出 2 局、9 条各出 3 局。文件本身没有原始数据集名称，来源依据为公开生成命令 | 50 → [90](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/config/eval/pusht_l2.yaml#L71-L74) |
| FourRoom Distractors | 3,750 条，验证文件复用了前 150 条。另有训练与验证读取上限 | 专家另行生成跨两个房间的 50 局，任务包有 50 个 ID。不能将此 ID 当作训练文件的行号 | 400 → [210](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/config/eval/fourroom_flat.yaml#L74-L80) |
| Visual AntMaze Medium | 12,500 条 explore 加 12,500 条 stitch，另有 1,250 条 stitch 验证池，[验证预算](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/config/train/base/ant.yaml#L5-L8)为 201,000 行 | 专家在网格距离 3 的单元间移动，50 局。除图像外还用本体状态 | 125 → [350](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/config/eval/ant_flat.yaml#L58-L63) |

- **怎样复核。** 在仓库根目录执行 `python tools/hjepa_tasks.py`。仅用 Python 标准库，每包请求首 128 KiB，检查内层 data.pkl 的 CRC 和长度，用 pickletools 静态统计两份整型索引列表，不反序列化对象。[脚本](../tools/hjepa_tasks.py)只核对元数据及任务计数。未逐帧比对原始 HDF5，未核对完整张量校验和。生成参数、预算及文件来源另查[发布说明](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/README.md#L171-L211)、任务元数据与配置。
- **预算取哪一个。** [正式脚本](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/scripts/eval_depth.sh#L9-L24)按模型深度选配置，[传入环境](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/planning_eval.py#L526-L544)后据此[循环执行](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/stable_worldmodel/world.py#L1188-L1196)。例如 Push-T 的配置还含训练集名称，但[指定了预生成的验证任务](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/config/eval/pusht_l2.yaml#L22)，此时[读取任务包](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/stable_worldmodel/world.py#L944-L974)。FourRoom 和 AntMaze 的数据卡把验证池称为评估来源，正式任务文件的专家生成标记和 README 更具体。
- **偏移参数的含义。** 脚本取 [Cube 片段](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/scripts/generate_dataset_eval_trajs.py#L618-L625)与 [Push-T 片段](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/stable_worldmodel/world.py#L980-L1006)时，结束索引为起点加配置长度。评估步距为 1，见 [Cube](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/config/eval/cube_flat.yaml#L17-L27) 和 [Push-T](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/config/eval/pusht_flat.yaml#L10-L22)。按当前[右端不含的切片](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/stable_worldmodel/data/dataset.py#L204-L222)和[末帧绑定](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/stable_worldmodel/world.py#L1020-L1033)，重新生成时长度 20、75 对应末帧 t+19、t+74。这里是源码推导，复现优先使用发布任务。
- **FourRoom 的重合。** [数据卡](https://huggingface.co/datasets/jepa-world-models/h-jepa#fourroom-distractors)给每条 401 帧。[默认配置](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/config/train/base/fourroom.yaml#L5-L19)设上限为 1,000,000 和 40,000 行。[算法](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/data.py#L46-L96)按最接近预算的整条轨迹数取样。两侧分别用 NumPy 2.3.5 的 `default_rng(0)`，取 3,750 个 ID 随机排列的前 2,494 个和 150 个 ID 随机排列的前 100 个，实算交集 **66**。这是重建的训练与验证索引，未证明原作者运行时的重合数量，亦不能据此断言闭环任务有重合。
- **DROID 另列。** [数据卡](https://huggingface.co/datasets/jepa-world-models/h-jepa#droid)给出 74,896 条训练轨迹，64 条监控轨迹中有 62 条同时出现在训练 CSV。最终 16 条开环评估轨迹另行排除。论文附录 J 使用 Fréchet 保真度，不能与模拟器闭环成功率合并。

### 原表怎样读

[论文表 1、表 9](https://arxiv.org/html/2610.06805v2)报告均值 ± 标准误，ProWorld 表 1 是标准差。这里按论文表格逐项列 H-JEPA 完整分层规划列与平层 LeWM，单位 %。

| 环境 | 单层 LeWM | H-JEPA 两层 | 三层 | 四层 |
|---|---:|---:|---:|---:|
| Cube | 32.0±6.1 | 47.3±2.7 | 60.0±5.0 | 55.3±4.4 |
| Push-T | 40.0±2.3 | 45.3±1.3 | 17.3±3.5 | 0.7±0.7 |
| Visual AntMaze Medium | 18.0±3.5 | 39.3±3.7 | 73.3±3.5 | 63.3±7.7 |
| FourRoom Distractors | 40.7±6.8 | 81.3±6.7 | 96.0±1.1 | 80.0±4.0 |

**来源差异。** 作者仓库[图 6 转录](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/docs/RESULTS.md#L7-L21)的四层 Cube、AntMaze、FourRoom 分别是 62.7、67.3、88.0。论文表 1 和 9 的分层参考列分别是 55.3、63.3、80.0。保留两处记录，不把较大值挑作唯一结论。Cube 三层 60.0 和 Push-T 两层 45.3 在两处一致。根据论文表 7，Cube 三层的最高层预测长度为 1，跳过该层求解器，层数不等于实际求解次数。

## 本组该怎么对比

**已确定的顺序见[实验协议](EXPERIMENTS.md#实验协议)。** 先做随机窗口主实验 A，优先复现 ProWorld，再做单模块对照。轨迹留出 B 排第二。以下编号用于区分分析问题。GeoWorld 式 17 仅涉及其三角正则，P04 使用的[角度和半径约束](https://huggingface.co/datasets/lzhts1/ProWorld/blob/26eef828d49d7319bfc1798d3138773830a49c8a/train_hyperbolic.py#L571)另有定义。

1. **保留 P04。** 它用于核准已发布的 Expert 配置。论文 Play 成绩、公开权重复评、从零重训分别记录。P04 训练索引覆盖所有 10,000 条，不能改标签充当 H-JEPA 留出基线。
2. **先对齐数据，再比较模块。** 若验证划分影响，在后 200 条里固定同一批任务，匹配更新次数、训练种子与规划预算。比较全库随机切窗和只用前 9,800 条重训的相同模型。同时记录训练窗数、归一化数据和预训练来源。这个比较同时改变了可用轨迹与重合度。若要隔离重合本身，可将两组都固定为 9,800 条，只交换同等数量的评估轨迹与非评估轨迹。再冻结模型，单独换随机目标与抓取目标。
3. **单独换规划代价。** [ProWorld 表 6](https://arxiv.org/html/2608.01926v1)的 Cube-S 仅终点为 62，完整规划为 78。[H-JEPA 表 9](https://arxiv.org/html/2610.06805v2)固定同一三层模型的底层规划，Cube 用原生 L1 代价为 24.7，改 L2 为 28.0，改 L3 为 14.0，完整分层为 60.0。完整分层增益不能全部归因给代价。对 Hyper-JEPA 先固定预测器和候选动作，只换等容量欧氏与双曲距离读出。
4. **分开报告不确定性。** 同任务逐对比较。训练种子间报均值和离散度，若估计任务抽样误差，Push-T 按源轨迹整组重采样。50 局乘三个种子要写清独立轨迹数。上述为实验建议，尚无这些新增对照的实测成绩。
