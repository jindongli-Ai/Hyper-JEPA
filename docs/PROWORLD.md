# ProWorld 公开材料核验

2027-01-01。目标论文为 [Zihan Liu 等人的 ProWorld，arXiv:2608.01926](https://arxiv.org/abs/2608.01926)。**作者已经公开训练脚本、评估脚本、若干配置和一个 100 轮对象检查点。** 先前只依据摘要和演示页判断发布状态，漏掉了作者的 Hugging Face 数据仓库。D11 是本项目按论文独立实现的单种子开发实验。其 Cube-S 54%、Scene 22% 不能用于判断作者代码能否复现论文表 1。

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

**尚未验证模型前向或成功率。** 该 NPZ 只保存数值，不含网络计算图或训练配置。下一步在隔离环境按公开代码构建原模型，严格比对键名、形状及前向输出。先核对权重与任务、数据预处理、目标帧索引和成功判定，再跑闭环。公开默认配置、对齐论文的独立实现、后续方法改动分开记账。上表列出的差异尚不能解释性能差距。
