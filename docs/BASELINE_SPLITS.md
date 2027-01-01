# ProWorld 表 1 各篇基线与 H-JEPA 怎样划分数据

2027-01-01 核对论文与公开代码。**在表 1 的九个学习型对照中，回查原作能明确确认按窗口随机分训练和验证的有 LeWM 和 Sub-JEPA。** 证据来自各自公开训练代码。换到其他团队的实现，答案会变。例如 OGBench 原生 GCIQL 按轨迹分文件，ProWorld 包内的 Cube GCIQL 配置却随机分窗口。Random 不训练。

详见[各基线原作、公共实现与 ProWorld 的差异](BASELINE_REVIEW.md)，包含主表成绩、规划预算、可复现范围及逐项出处。

[ProWorld 表 1 和附录 E](https://arxiv.org/html/2608.01926v1)说明各方法使用相同训练数据和规划预算。仅凭这条说明无法确认每一行实际使用的训练索引、验证索引和规划任务都相同。下表追溯各行引用的原作，不能据此替 ProWorld 的重跑版本填写切分方式。

## 先分清三个问题

1. **什么被分给了训练和验证？** 例如同一条轨迹上，窗口 A 用第 10 到 15 帧，窗口 B 用第 11 到 16 帧。随机分窗口可能把 A 分给训练、B 分给验证，两个样本共享 5 帧。先按轨迹分组再切窗，两者一定在同一侧。
2. **训练时怎样抽批次？** 打乱训练样本、随机抽连续片段、随机选择未来目标，都可以在已经分好的训练集里做。单凭这些操作无法判断训练与验证怎样分。
3. **闭环成功率测的是什么？** 规划的起点和目标可以来自训练文件、留出轨迹或环境新生成的任务。验证损失和闭环成功率可能使用不同的数据来源。

## 表 1 逐项核对

| 原作或表中名称 | 训练与验证 | 规划或控制评估 |
|---|---|---|
| [LeWM](https://arxiv.org/html/2603.19312v3) | 论文给出 Cube 共 10,000 条轨迹，每条 200 步。窗口切分见[训练入口](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/train.py#L53-L75)和[默认比例](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/train/lewm.yaml#L11)，先建窗口，随机分 90% / 10%。 | Cube [训练](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/train/data/ogb.yaml#L1-L4)与[评估](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/eval/cube.yaml#L31-L37)指向同一 Expert 数据。[评估入口](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/eval.py#L108-L135)从符合条件的起点抽样，没有限定到那 10% 的验证窗口。 |
| [C-JEPA，即 Causal-JEPA，附录 C.2](https://arxiv.org/html/2602.11389v1) | Push-T 报告 18,410 条训练轨迹、21 条验证轨迹。代码[分别加载两组](https://github.com/galilai-group/cjepa/blob/412337d0210bf98cee2ca90c3586ab2ea7ca519e/src/train/train_causalwm_from_pusht_slot.py#L48-L82)，再[各自取窗口](https://github.com/galilai-group/cjepa/blob/412337d0210bf98cee2ca90c3586ab2ea7ca519e/src/custom_codes/custom_dataset.py#L145-L176)。 | [公开规划命令](https://github.com/galilai-group/cjepa/blob/412337d0210bf98cee2ca90c3586ab2ea7ca519e/scripts/pusht/test_planning.sh#L9-L24)指定 `pusht_expert_train`，[从文件中选起点](https://github.com/galilai-group/cjepa/blob/412337d0210bf98cee2ca90c3586ab2ea7ca519e/src/plan/run.py#L90-L133)。不能把 21 条验证轨迹当成该命令的评估集。 |
| [GCIQL、GCIVL，两行共用 OGBench](https://arxiv.org/html/2410.20092#S7) | [操作任务数据生成器](https://github.com/seohongpark/ogbench/blob/b001b0d36f03b6eb36d3c4ffbbc04d184a8c366f/data_gen_scripts/generate_manipspace.py#L175-L200)按完整轨迹分文件保存。[样本数](https://github.com/seohongpark/ogbench/blob/b001b0d36f03b6eb36d3c4ffbbc04d184a8c366f/data_gen_scripts/generate_manipspace.py#L91-L93)为 N 条训练轨迹，另取 ⌊N/10⌋ 条验证轨迹。 | [按任务编号重置环境](https://github.com/seohongpark/ogbench/blob/b001b0d36f03b6eb36d3c4ffbbc04d184a8c366f/impls/utils/evaluation.py#L69-L81)评估策略。原版任务和从同一示范取起点、未来目标的任务不同。 |
| [PLDM](https://arxiv.org/html/2502.14819#S4.SS1) | [Wall 数据](https://github.com/vladisai/PLDM/blob/1bd7e564ecd961205bc18b23067b19e9ca24ac90/pldm_envs/wall/data/offline_wall.py#L94-L123)含重叠片段。[Wall 与 D4RL 主训练入口](https://github.com/vladisai/PLDM/blob/1bd7e564ecd961205bc18b23067b19e9ca24ac90/pldm/data/dataset_factory.py#L59-L209)中 `val_ds=None`，另有表征探测数据。 | Two Rooms 的起点和目标位于不同房间。 |
| [EB-JEPA](https://arxiv.org/abs/2602.03604) | Two Rooms 控制示例[分别构建训练与验证模拟数据](https://github.com/facebookresearch/eb_jepa/blob/966e61e9285b3a876f49b9774e9720d9a99a7925/eb_jepa/datasets/utils.py#L38-L67)，按批生成。 | [模拟器生成跨房间任务](https://github.com/facebookresearch/eb_jepa/blob/966e61e9285b3a876f49b9774e9720d9a99a7925/examples/ac_video_jepa/README.md#L61-L117)。 |
| [TD-MPC2](https://arxiv.org/abs/2310.16828) | [经验回放](https://github.com/nicklashansen/tdmpc2/blob/5f6fadec0fec78304b4b53e8171d348b58cac486/tdmpc2/common/buffer.py#L17-L24)在轨迹内抽连续片段训练。没有据此划出固定比例的验证窗口。 | [离线训练器](https://github.com/nicklashansen/tdmpc2/blob/5f6fadec0fec78304b4b53e8171d348b58cac486/tdmpc2/trainer/offline_trainer.py#L22-L69)重置环境，按任务测回报或成功率。 |
| [Sub-JEPA，§4.1](https://arxiv.org/html/2605.09241v1) | 论文用验证集选 K。[训练入口](https://github.com/intcomp/Sub-JEPA/blob/ef945ed434ce529bc7c5f1995f2e1cf173954843/train.py#L66-L92)同样先建窗口再随机分，[默认 90% / 10%](https://github.com/intcomp/Sub-JEPA/blob/ef945ed434ce529bc7c5f1995f2e1cf173954843/config/train/lewm.yaml#L10-L15)。 | [说明文档](https://github.com/intcomp/Sub-JEPA/blob/ef945ed434ce529bc7c5f1995f2e1cf173954843/README.md#L155-L169)沿用 LeWM 评估入口，实际起点来源还取决于所传配置。 |
| [GeoWorld-Style](https://arxiv.org/html/2608.01926v1) | ProWorld 附录 E 说明这是用 LeWM 权重初始化的代理实现。原版 GeoWorld 的数据组织见下文。 | 表中成功率来自 ProWorld 的机器人规划设置，无法从原版视频切分推断代理实现的切分。 |
| Random | 无训练。 | 报告随机策略的成功率。 |

判断 LeWM 和 Sub-JEPA 的依据还包括两层依赖。[Stable Worldmodel](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/stable_worldmodel/data/dataset.py#L48-L55)把样本索引映射为轨迹编号和窗口起点，[Stable Pretraining](https://github.com/galilai-group/stable-pretraining/blob/a4cf4c0c572d9ace5457fa05e5d916976834dbd0/stable_pretraining/data/utils.py#L236-L250)随机划分样本索引。判断切分单位要看传入 `random_split` 的数据集，不宜只搜索函数名。公开默认值也无法还原每次论文训练所用的命令和文件。

## H-JEPA 怎样做

[H-JEPA 论文附录 B、C、E](https://arxiv.org/html/2610.06805v2)中的 H 指 Hierarchical。重点是时间层级。文中在自己的实验设置下比较单层 LeWM 和多层模型。即便 Cube 的原始数据来源一致，也要分别核对每篇工作的切分。

| 环境 | 模型数据 | 规划任务 |
|---|---|---|
| OGBench Cube | [切分脚本](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/scripts/data/split_cube.py#L15-L24)按文件顺序取前 9,800 条训练、最后 200 条验证。先分整条轨迹，再[分别建数据集并用训练统计量归一化](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/main_hjepa.py#L162-L195)。 | 从留出轨迹围绕抓取事件取窗口，配置长度 20。50 局来自 50 条不同轨迹。[正式执行预算 30 步](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/config/eval/cube_l3.yaml#L92-L98)。 |
| Push-T | 18,685 条训练轨迹、21 条验证轨迹。此处保留论文自己的数字，与 C-JEPA 的训练数不同。 | 从验证集[分层抽样](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/planning_eval.py#L281-L337)，窗口长度配置为 75。50 局覆盖 21 条轨迹。[正式预算 90 步](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/config/eval/pusht_l2.yaml#L71-L74)。 |
| Visual AntMaze Medium | 训练各用 12,500 条 explore 和 stitch，验证池为 1,250 条 stitch。[验证读取预算](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/config/train/base/ant.yaml#L5-L8)为 201,000 行。 | 专家在网格距离为 3 的迷宫单元间移动，预算 350 步。与 ProWorld 的 AntMaze-L 不同。 |
| FourRoomDistractors | [官方数据卡](https://huggingface.co/datasets/jepa-world-models/h-jepa#fourroom-distractors)注明 150 条验证轨迹就是训练文件 3,750 条中的前 150 条。 | 专家生成跨两间房的任务，预算 210 步。文件级重合不能证明闭环任务重合。 |

**更正 v0.5.6。** [生成脚本示例](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/README.md#L171-L211)的 Cube 参数 `--eval-budget 50` 记入任务包。正式评估[传入配置预算](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/h_jepa/planning_eval.py#L530-L539)，按[环境循环](https://github.com/kevinghst/H-JEPA/blob/315075f56bd9e12d127967df5f5df8624f44fdfb/stable_worldmodel/world.py#L1188-L1196)执行 30 步。论文将计算预算扫描与最终测试分作两套任务。Cube 和 Push-T 的最终任务取自验证轨迹，不能把它们再计作第三份独立轨迹集。见[任务包复核与各环境结果](BASELINE_REVIEW.md#h-jepa)。

## GeoWorld 原版怎样做

[论文 §4](https://arxiv.org/html/2602.23058v2#S4)和[项目页](https://steve-zeyu-zhang.github.io/GeoWorld/)的任务是 CrossTask、COIN 教学视频步骤规划。[数据说明](https://github.com/steve-zeyu-zhang/GeoWorld/blob/d76f3257609d6e32d6621efbcae62e70e52f1379/docs/DATA.md#L65-L75)要求同一源视频的轨迹在同一侧，按 `video_id` 分组后[在各组内枚举窗口](https://github.com/steve-zeyu-zhang/GeoWorld/blob/d76f3257609d6e32d6621efbcae62e70e52f1379/geoworld/data/dataset.py#L23-L68)。

公开默认划分采用 CrossTask 动作定位的训练与验证标注、COIN 的训练与测试标注。作者说明尚未核实这些默认名单与论文基准完全一致，支持用 `--split-file` 指定名单。[发布权重](https://huggingface.co/SteveZeyuZhang/GeoWorld)本身不能补齐这项证据。

## 对 Hyper-JEPA 复现的影响

- **原版复现继续保留。** ProWorld 公开快照的 Cube Expert [训练入口](https://huggingface.co/datasets/lzhts1/ProWorld/blob/26eef828d49d7319bfc1798d3138773830a49c8a/train_hyperbolic.py#L1447)随机划分窗口，[评估入口](https://huggingface.co/datasets/lzhts1/ProWorld/blob/26eef828d49d7319bfc1798d3138773830a49c8a/eval_hyperbolic.py#L1022)从指定文件重新选起点。快照和论文数据版本的差异见[复现说明](PROWORLD.md)。
- **P04 不能用最后 200 条声称测了未见轨迹。** [P02 重建索引和 P04 记录](EXPERIMENTS.md)显示，按种子 42 的完整划分，全部 10,000 条轨迹在训练和验证两侧都有窗口。P01 的 150 对起点和目标中有 147 对的两帧都出现在这份训练索引里，可能分属不同窗口。这是索引覆盖检查，无法证明作者权重实际看过哪些帧，也无法估算重合带来了多少成功率增益。
- **若追加 H-JEPA 对照，先单独改变切分。** 预先固定最后 200 条里的同一批起点和目标，比较完整数据随机切窗与只用前 9,800 条重训的基线，匹配优化步数、规划预算和种子。前者作为有重合的参照。另用同一个留出轨迹模型评估抓取任务，单列任务筛选和目标间隔引起的差异。比较方法时所有模型共用同一训练名单和任务清单，排查预训练权重是否接触留出轨迹。此处为实验建议，尚无该对照的成绩。
