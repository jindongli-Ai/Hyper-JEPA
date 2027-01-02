# ProWorld 公开材料核验

2027-01-01。目标论文为 [Zihan Liu 等人的 ProWorld，arXiv:2608.01926](https://arxiv.org/abs/2608.01926)。**作者已经公开训练脚本、评估脚本、若干配置和一个 100 轮对象检查点。** 先前只依据摘要和演示页判断发布状态，漏掉了作者的 Hugging Face 数据仓库。D11 是本项目按论文独立实现的单种子开发实验。其 Cube-S 54%、Scene 22% 不能用于判断作者代码能否复现论文表 1。

另见[表 1 各篇基线与 H-JEPA 的数据划分](BASELINE_SPLITS.md)。原作的训练入口、ProWorld 对基线的适配、闭环评估任务来源需要分别核实。

## 可核对的版本

| 来源 | 内容 |
|---|---|
| [GitHub](https://github.com/lzhts1/ProWorld/tree/704671c14a1c2b4b3cede16b9de2fa5cb6e3232b) | 主分支含评估脚本、README 和图片。评估脚本依赖额外模块。 |
| [项目展示页源码](https://github.com/lzhts1/ProWorld-Demo.github.io/blob/21e22f6de782112de148c81169c567a3c05b86a8/index.html#L53) | 仍显示代码待发布。该提示没有涵盖作者已上传的文件。 |
| [Hugging Face 固定版本](https://huggingface.co/datasets/lzhts1/ProWorld/tree/26eef828d49d7319bfc1798d3138773830a49c8a) | 选用 2026-07-03 的仓库快照，早于论文首版提交。归类为 Dataset，包含源代码及权重。 |
| [工程压缩包](https://huggingface.co/datasets/lzhts1/ProWorld/blob/26eef828d49d7319bfc1798d3138773830a49c8a/le-wm-main.zip) | 103 个目录及文件条目，含模型模块、训练、评估和转换工具。压缩包内外的双曲训练与评估脚本、Cube 双曲评估配置、双曲训练配置、对象检查点分别逐字节一致。GitHub 评估脚本与 Hugging Face 版本不同，禁止混用版本。 |

## 复现前需要对齐的差异

| 项目 | 公开快照 | 论文或本地 D11 |
|---|---|---|
| Cube 数据 | [训练数据配置](https://huggingface.co/datasets/lzhts1/ProWorld/blob/26eef828d49d7319bfc1798d3138773830a49c8a/config/train/data/ogb.yaml) 和包内 Cube 评估默认使用 `ogbench/cube_single_expert`。下载脚本指向 [LeWM Cube](https://huggingface.co/datasets/quentinll/lewm-cube)。 | 论文数据附录写的是 `visual-cube-single-play-v0`。D11 按该名称读取 NPZ。实际训练命令是否覆盖了默认值未知。 |
| 训练目标 | [训练入口第 1258–1329 行](https://huggingface.co/datasets/lzhts1/ProWorld/blob/26eef828d49d7319bfc1798d3138773830a49c8a/train_hyperbolic.py#L1258) 对齐多个预测位置，并包含切空间误差和多步预测损失。[默认配置](https://huggingface.co/datasets/lzhts1/ProWorld/blob/26eef828d49d7319bfc1798d3138773830a49c8a/config/train/lewm_hyperbolic.yaml) 两项权重分别为 0.05 和 0.25，展开 3 步。 | [论文式 20](https://arxiv.org/html/2608.01926v1) 只列预测、对比、锥约束和 SIGReg。D11 只预测最后一个位置的后继，未加入前述两个额外损失。 |
| 锥约束 | [训练脚本第 571–597 行](https://huggingface.co/datasets/lzhts1/ProWorld/blob/26eef828d49d7319bfc1798d3138773830a49c8a/train_hyperbolic.py#L571) 比较父子位置相对原点的方向与半径，未传入目标。 | 论文式 15–19 和 D11 在父节点比较指向子节点和目标的方向，并约束目标距离。 |
| 规划代价 | [Cube 默认配置](https://huggingface.co/datasets/lzhts1/ProWorld/blob/26eef828d49d7319bfc1798d3138773830a49c8a/config/eval/hyperbolic_cube.yaml) 另列进度和锥惩罚，[代码第 980–985 行](https://huggingface.co/datasets/lzhts1/ProWorld/blob/26eef828d49d7319bfc1798d3138773830a49c8a/train_hyperbolic.py#L980) 将其计入代价。 | 论文式 23 和 D11 使用终点、最小与平均距离三项。 |
| 样本与种子 | [评估脚本](https://huggingface.co/datasets/lzhts1/ProWorld/blob/26eef828d49d7319bfc1798d3138773830a49c8a/eval_hyperbolic.py) 从所有合法行置乱筛选。训练配置默认种子为 3072，Cube 评估配置默认 42。 | 论文表 1 使用 42、1337、3407。D11 只训练了 42，固定 50 条开发轨迹，每条一个起点。 |

**Scene 仍缺少配置。** [双曲训练入口](https://huggingface.co/datasets/lzhts1/ProWorld/blob/26eef828d49d7319bfc1798d3138773830a49c8a/train_hyperbolic_scene.py) 指定 `config/train/lewm_hyperbolic_scene.yaml`。[Scene 评估入口](https://huggingface.co/datasets/lzhts1/ProWorld/blob/26eef828d49d7319bfc1798d3138773830a49c8a/eval_scene.py) 调用普通 LeWM 的 `eval`，默认配置名为 `scene`。公开文件清单和压缩包均未找到上述训练配置和 `config/eval/scene.yaml`。复原时需单独验证按钮、抽屉、窗户和方块的目标绑定。

## 权重检查与复查命令

- 已核验压缩包 SHA-256 为 `e31be5f41dbece39b8ff09a28c74b1d4483783b629d5d495f6233796be5aa9d6`。
- [对象检查点](https://huggingface.co/datasets/lzhts1/ProWorld/blob/26eef828d49d7319bfc1798d3138773830a49c8a/lewm_hyperbolic_epoch_100_object.ckpt) 为 72,953,519 字节，SHA-256 为 `6a7c67530e2c3b83f411b207181da76cfa0dbd92811fd7a3085db7ab62c707cc`。元数据引用 NPU 张量重建函数，实验机两套现有环境均未安装 `torch_npu`。对象内动作卷积形状为 10 × 25 × 1，仅凭形状无法确定任务或训练种子。
- [只读提取工具](../tools/proworld_weights.py) 只接受这个摘要，静态解析元数据，以 NumPy 读取原始连续数组，不调用模型对象或反序列化函数。已验证 310 个数组包含参数及缓冲区，数值全部有限，保存后逐数组校验名称、形状、类型和字节。工具拒绝摘要不一致的输入。

将上述对象文件存到本地 `downloads/proworld-26eef828/`，在项目根目录运行。输出路径必须尚未存在，省略 `--out` 可只检查输入。

```bash
python tools/proworld_weights.py downloads/proworld-26eef828/lewm_hyperbolic_epoch_100_object.ckpt \
  --out downloads/proworld-26eef828/author_state.npz
```

## P01 · 用作者模型在 CUDA 上评估

**Cube Expert 已完成。** 单个公开权重在三组评估中成功 122/150，初始未达标子集成功 66/93。见[逐组结果与适用范围](EXPERIMENTS.md#p01-最终结果)。公开配置的复核与论文三种子独立训练分开记录。

该 NPZ 只保存数值。使用包内 `train_hyperbolic.py` 的原始构造函数和默认配置重建网络。检查点没有任务名与训练种子，也没有快照新版的两个属性 `tangent_stabilization`、`trm_metric`，沿用公开默认值。不要直接反序列化第三方模型对象。

**前向已验证。** A800 上用 [probe](../tools/proworld_probe.py) 核对 310/310 个键、形状、类型与加载后的张量值。用两张合成输入图与 8 条候选动作验证原模型的 `get_cost`，包含起点的预测双曲表示形状为 `[1, 8, 6, 193]`。相同动作得到相同代价，全部代价有限，范围为 1.3526 至 5.0994。这里只检查模型能否正常计算。

### 可复查的环境和输入

本次使用 Linux、Python 3.12、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128、NumPy 1.26.4、Lightning 2.6.1、Transformers 4.57.6、huggingface-hub 0.36.2、Hydra 1.3.2、scikit-learn 1.7.2、h5py 3.16.0、hdf5plugin 7.1.0、MuJoCo 3.3.0、Gymnasium 1.4.0、OGBench 1.2.2、pygame 2.6.1、pymunk 6.11.1、shapely 2.1.2。使用 [stable-worldmodel 0.0.6](https://pypi.org/project/stable-worldmodel/0.0.6/) 和 [stable-pretraining 0.1.6](https://pypi.org/project/stable-pretraining/0.1.6/)，保留原版求解器接口和 ViT 参数名。这是实测环境，作者未提供完整依赖锁。

1. 固定上文的工程压缩包及摘要。使用其中的 `le-wm-main` 作为源码目录，确保 `train.py`、`convert_visual_npz_to_h5.py`、`module.py`、`config` 等依赖均可见。
2. 获取 [Cube Expert 固定版本](https://huggingface.co/datasets/quentinll/lewm-cube/tree/02a19a67a0dc8c9d6215f89c19e0a597691e152a) 的 `cube_single_expert.tar.zst`，大小 46,184,624,478 字节，SHA-256 为 `3725d6a01abd492164441ef0a27e588f52b94a118fab56b96987b1a34a6c2600`。将包内 101,942,558,720 字节的 `cube_single_expert.h5` 放进 `$STABLEWM_HOME/ogbench/`。
3. 在独立环境中使用以下命令。指定的权重目录与每次评估输出目录必须为新目录。运行前先检查显存和磁盘。预跑也会使用完整的规划预算。

```bash
set -e
export STABLEWM_HOME="$PWD/cache" MUJOCO_GL=egl WANDB_MODE=disabled
src="$PWD/downloads/proworld-26eef828/le-wm-main"
python -m unittest tools.test_proworld_cube
python tools/proworld_probe.py --src "$src" \
  --npz downloads/proworld-26eef828/author_state.npz --out "$STABLEWM_HOME/p01"
python tools/proworld_cube.py --src "$src" --count 2 --seed 42 --out eval/p01/smoke42
for seed in 42 1337 3407
do
  python tools/proworld_cube.py --src "$src" --seed "$seed" --out "eval/p01/eval$seed"
done
```

[评估审计](../tools/proworld_cube.py) 直接调用包内 `eval_hyperbolic.py`，采用 `hyperbolic_cube` 默认值，指定 CUDA、数值权重、种子和输出位置。保留作者 CEM 的批量 1，避免改变随机数分配。读取每步的模拟器状态，检查起始关节位置、速度、目标位置及四元数，核对 4 cm 距离条件与终止信号。保留 `cases.npz`、`audit.json`、`author.txt`，仅在作者脚本返回且核验通过后写入 `DONE`。记录与结果见[实验台账](EXPERIMENTS.md#p01--作者公开版本的-cube-s-复核)。

### 独立检查抽样和回放

[复查工具](../tools/proworld_verify.py) 从 HDF5 的轨迹长度与偏移独立构建候选行，按相同种子重建清单。第一条命令重放每个窗口的 24 步示范，首次到达即停止。第二条需要三组正式评估都已完成，逐行检查抽样和物理状态，从距离轨迹重算首次成功时间、总成功数和初始未达标子集，并与作者日志对照。

```bash
h5="$STABLEWM_HOME/ogbench/cube_single_expert.h5"
python tools/proworld_verify.py --h5 "$h5" --replay
python tools/proworld_verify.py --h5 "$h5" --split
python tools/proworld_verify.py --h5 "$h5" --results eval/p01
```

## P02 和 P03 · 训练通路与预算

沿用上述环境和数据，使用 [训练启动脚本](../tools/proworld_train.py)。单卡短跑实测使用原入口加显式配置路径和相同的训练参数。脚本将这些操作整理成命令，调整了 Hydra 日志目录，为每个进程选择设备，拒绝覆盖旧目录。每次使用新名称。四卡命令在单节点 4 张可用 GPU 上运行。

```bash
python tools/proworld_train.py --src "$src" --name p02_check --steps 3 --workers 2
python -m torch.distributed.run --standalone --nproc_per_node=4 \
  tools/proworld_train.py --src "$src" --name p03_check --steps 6 --workers 1
```

- 设定 Lightning 和作者配置种子 42，保留每卡 128、默认优化器、调度器类型和损失。用单个完整 HDF5 关闭分片解析，读取 6 帧。用 GPU 和 bf16 混合精度，关闭在线日志，单进程显存分配上限默认为设备的 29%。通过参数可以按硬件调整。短跑限制训练步数和验证批数，会影响调度进度，不能拿来评测论文。
- 核对 `lewm_hyperbolic_losses.txt` 的训练、验证记录及全局步数。用 `torch.load(..., weights_only=True, map_location="cpu")` 读取本次生成的 `*_state.ckpt` 的 `state_dict`。其中 `projector.net.1.num_batches_tracked` 每训练批加 1，`pred_proj.net.1.num_batches_tracked` 每批加 4。验证阶段不累加。计数器统计的是前向调用，存在梯度累积或跳过更新时不能直接等同于优化器步数。
- 包内未附公开权重对应的运行配置。按当前假设，四卡每进程 128 的更新预算与检查点计数相符。不同数据量、进程数或批量也可能给出相同计数。只有获取或验证训练设置后才能评价复现的一致程度。

## P04 · 第一次从零重训

这是 [Protocol A 主实验](EXPERIMENTS.md#实验协议)的首个基线。发布版先枚举窗口，再用种子 42 随机分训练与验证。规划从同文件另选任务。第 100 轮评估使用与 P01 种子 42 相同的 50 个起点。Protocol B 另按整条轨迹留出，须使用独立训练的模型。

先核实没有同名作业且 GPU 与存储资源足够。使用与评估一致的依赖版本，在隔离目录完整运行原始训练日程。该命令一次只运行训练种子 42。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=4 \
  tools/proworld_train.py --src "$src" --name p04_seed42 --full --workers 2
```

完整模式不加载作者权重，保留原训练函数、损失、批量和 100 轮调度。启动器添加进度记录回调，检查每轮 3,023 批及剩余磁盘。训练日志位于 `$STABLEWM_HOME/p04_seed42/progress.jsonl`。启动器拒绝覆盖现有目录。默认从零开始，显式续训按[换机步骤](RESUME.md)操作。中断时先保留并核查 `lewm_hyperbolic_weights.ckpt` 的全局步数、轮次、优化器和调度器状态。不要将日志中的早期训练损失解释成最终成功率。

训练正常结束后，使用下面的命令加载本次重训的最后一轮。实验机已安排后续评估，接手时先查进程及完成标记。新入口检查 100 轮、302,300 步、训练配置、310 个张量的有限性和两个计数器。只接受便携状态文件，禁止回落到公开权重、其他轮次或对象检查点。已测试未完成训练时拒绝加载。完整权重的评估尚待训练结束。

```bash
python tools/proworld_cube.py --src "$src" --trained42 --seed 42 --count 50 --out eval/p04/eval42
```

## P05 · 同权重的规划器对照

复用 P01 的环境、公开权重和三组任务。先运行小规模求解器自测，确认相关系数为零时的动作、方差和随机数状态与原版逐位一致。启用 `--ar1` 后，每个候选从标准正态噪声出发，第一个原始时间步保留，后续执行 $u_t=0.8u_{t-1}+0.6\epsilon_t$。25 步跨块连续，5 个动作维度分别运算。随后仍用原 CEM 的均值和方差缩放。仅替换这一求解器实例的随机采样，检查求解器源码摘要和调用次数。关闭参数即运行原版。

```bash
python tools/proworld_ar1.py
for seed in 42 1337 3407; do
  python tools/proworld_cube.py --src "$src" --seed "$seed" --ar1 --out "eval/p05/eval$seed"
done
python tools/proworld_pair.py --base eval/p01 --variant eval/p05
```

配对脚本重建 150 个窗口，检查初始距离、目标坐标、每步 4 cm 判定及首次成功时刻。每组 50 局有两次规划，共 3,000 批候选。区间按源轨迹整组重采样 10,000 次。单窗口 McNemar 检验只作描述，未计入同轨迹相关性。仅在三组全部审计通过后汇总。

## P06、P07 · 距离精度与训练梯度

在上述 P04 的环境下，以独立进程运行。需要 P04 的 `config.yaml` 和前 3 轮便携权重，P06 还需要 P01 公开参数。输出目录需可写且文件名未占用。

```bash
python tools/proworld_precision.py --src "$src" --out p06.json
python tools/proworld_contrast.py --src "$src" --out p07.json
```

P06 在验证模式下重用投影点，FP64 只用来参照距离计算。P07 在训练模式下复用同一次预测，给 [Lorentz 内积的两次矩阵乘法](https://huggingface.co/datasets/lzhts1/ProWorld/blob/26eef828d49d7319bfc1798d3138773830a49c8a/train_hyperbolic.py#L485)局部关闭自动混合精度。即使输入已转成 FP32，自动混合精度仍可能以 BF16 计算矩阵乘法。相近的大数相减后，正负样本的距离差可能消失。该修改只作用在批内对比项。预测、展开和规划里的逐对距离走另一条路径。冻结权重时这项修改不会直接改变规划动作。

## P08 · 两个副本各训练 64 步

使用独立进程和同一个第 3 轮便携权重。两份模型及 AdamW 状态互相独立，每步共享输入、重置随机种子，检查首步七个其他损失完全相同。两组验证均以 FP32 距离计算交叉熵和严格最近邻。错配动作通过把整个动作上下文沿批次平移一个位置构造。输出保存各步和各验证批摘要，不覆盖原断点。

```bash
python tools/proworld_short.py --src "$src" --out p08.json
```

## P09 · 仅用新任务确认

保持 P05 的配置不变，按[台账](EXPERIMENTS.md#p09--新任务独立确认规划收益)确定种子。只运行下列三组，分别保存两种规划器的结果。核验脚本自动重新生成种子清单。

```bash
for seed in 2027 2029 2037; do
  python tools/proworld_cube.py --src "$src" --seed "$seed" --out "eval/p09/base/eval$seed"
  python tools/proworld_cube.py --src "$src" --seed "$seed" --ar1 --out "eval/p09/variant/eval$seed"
done
python tools/proworld_confirm.py --base eval/p09/base --variant eval/p09/variant
```

## P14 至 P21 误差来源

沿用 [P10 至 P12 的命令](ICML.md#六复现与核验)、公开参数和固定源码，所有任务均单进程独立启动。P04 继续按原计划训练。每个输出目录或结果文件应为新路径。设置同一套 HDF5 过滤器和 EGL 设备映射。P14 和 P15 都依赖 P12，P16 和 P17 依赖 P15 已生成的文件。

```bash
export MUJOCO_GL=egl
export P12_DIR=eval/p12/eval50
export P15_DIR=eval/p15
python tools/proworld_domain.py --src "$src" --out domain.npz
python tools/proworld_gap.py --p10 eval/p10/eval50 --p11 p11.json --p12 "$P12_DIR" --domain domain.npz
python tools/proworld_commands.py --src "$src" --out "$P15_DIR" --reference "$P12_DIR"
python tools/proworld_controls.py --src "$src" --out replay.npz
python tools/proworld_pool.py --src "$src" --out eval/p17
python tools/proworld_pool_metrics.py --root eval/p17 --reference "$P12_DIR"
export P14_NPZ=domain.npz P16_NPZ=replay.npz P18_NPZ=prefix.npz
python tools/proworld_prefix.py --src "$src" --out "$P18_NPZ"
python tools/proworld_axes.py --src "$src" --out axes.npz
export P17_DIR=eval/p17
python tools/proworld_means.py --src "$src" --out means.npz
python -B -m unittest tools.test_proworld_gap tools.test_proworld_pool_metrics tools.test_proworld_means
python -B -m unittest tools.test_proworld_proposal
```

- P14 读取同一 HDF5 的 25 条动作和 t 至 t+25 六帧。直接读取原始行可以保留两个 t=172 的起点。仿真目标用 t+24。每次重放前设置 qpos、qvel、目标位置和姿态并更新物理状态。控制器内部状态不能只凭位置和速度保证复现，另测实际偏差。
- P15 在原版求解器的第一次规划完成后记录 25 个执行步，第 25 步后主动退出评估。它不产出完整 50 步任务成功率。候选只保存第 1、15、30 轮。标准化与 CEM 相同，模拟器接收反归一化后的动作。
- P16 只执行一次已选计划的变体，不能等同于在搜索期间约束所有候选。P17 各池有 32 条固定候选，16 个不同起点分别用三轮，统计单位仍是起点。轨迹和动作不得公开。
- P17 先读完 48 个小池并检查顺序。`first` 用原搜索保存的代价，`truth_first` 在事后用真实帧方向按半径 4 重算。`common` 是前 3 名的交集数，分母每轮 48。`score_drift` 为重算预测代价与存档代价的池内最大绝对差再按池平均，包含批大小和数值精度差异。
- P18 使用 P14、P15、P16，P19 另读 P18 检查两个未交换端点。两者均可与 P17 并行。P18 的 `once` 只有四列，从 t+10 开始。`tf` 从 t+5 开始。P19 的 `E2` 表示在专家的前五步中只换入规划器的第 3 维，`C2` 的替换方向相反。
- 公开入口 `proworld_axes.py` 顺序执行 P19 和 P20，合并保存两个结果，并按源轨迹重采样。实验机先跑完 P19，选定两维后单独跑 P20。P21 只读 P12、P15 和 P17，保存当前均值、原评分精英均值和事后评分精英均值三组的 25 步距离以及两种更新方向的余弦。
- 实验机用独立脚本，仓库为分模块的复现入口。汇总值来自实验机，不要求重跑得到逐位相同的浮点结果。尤其需要核对原版首段的实测一致率，不能仅凭相同种子推断后续轨迹一致。

## P22 首块采样复现

沿用 P01 公开权重、P04 的配置与数据环境、P10 物理对照和 P11 离线头。P11 只记录误差。先确认新输出目录，设好 `STABLEWM_HOME`、`MUJOCO_GL` 和设备映射。整套流程在原训练之外运行。一次只启动一组，前一组完成才继续。

```bash
set -e
python tools/proworld_ar1.py
python tools/proworld_p22.py fit --src "$src" --root eval/p22
for trial in identity/2 identity/50 separate/50 joint/50
do
  python tools/proworld_p22.py run --src "$src" --root eval/p22 \
    --mode "${trial%/*}" --count "${trial#*/}" --reference eval/p10 --heads p11.json
done
python tools/proworld_p22_pair.py --base eval/p01/eval42 --p05 eval/p05/eval42 \
  --separate eval/p22/separate/eval50 --joint eval/p22/joint/eval50 --p12 eval/p12/eval50
python -B -m unittest tools.test_proworld_p22 tools.test_proworld_p22_pair tools.test_proworld_proposal
```

训练窗口按每条轨迹 172 个起点编号，原始行按每条轨迹 201 行编号。使用 `1 - cfg.train_split` 和作者的随机划分函数。读取首五个连续动作，排成 z、夹爪交错的十维向量。拟合矩阵见[研究设计](ICML.md#固定回放后的下一项实验)。只对首块标准噪声右乘 Cholesky 因子的转置，不改变随机数消耗。恒等组第一批噪声须逐位不变。每个评估进程的 PyTorch 分配上限为单卡显存的 29%，此上限不含模拟器等外部开销。

各组保留 `planner.json`、`shift.json`、原版审计和独立的 `P22_OK`。恒等组检查每个窗口前 25 步的距离差不超过 1 微米且逐步终止标记相同。全程另报一致数。若恒等组未通过，保留失败目录并先查重跑偏差。评分时以 P01 为预定参照，另报 P05 和分组对照。不得将重复跑的 50 局当作新任务。实验机为独立脚本，公开入口增加了矩阵、训练名单与完成标记核验。
