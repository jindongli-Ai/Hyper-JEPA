# P04 跨实例续训

[交接首页](HANDOFF.md) · [原始配置与数据](PROWORLD.md) · [实验台账](EXPERIMENTS.md)

## 先判断能否接着跑

本页仅适用于 Protocol A 的 Cube Expert、种子 42、单机四卡、每卡 128、每轮 3,023 步。保留 100 轮总日程。**旧实例仍在训练时不派发第二份 P04。** 选择快照前先查旧进程、进度文件、备份日志和最新一轮。预计不到一轮的工作可能需要重算，具体以最后可验证快照与停机时的进度差为准。

- 训练目录内 `lewm_hyperbolic_weights.ckpt` 是 Lightning 完整断点。单轮 `*_state.ckpt` 用来评估，`*_object.ckpt` 也不包含本流程需要的完整训练状态。
- 只使用可信个人存储中的副本。原数据集、作者源码、原运行目录和交接目录保留。输出写入新路径。换机重新挂载同一份数据，核对 HDF5 实际文件为 101,942,558,720 字节。不要复制指向临时目录的失效链接。
- 2027-01-03 实测第 30 轮，零基 `epoch=29`，`global_step=90690`，模型状态 313 项、优化器 303 份参数状态，调度器 `last_epoch=90690`。保存时 epoch 计数器 processed=30、completed=29，最后一批 completed=3023。不同于评估时的 310 项。训练配置声明的调度间隔和实际落盘的计数单位应分别记录。
- CPU 已安全读取真实首份断点并核对复制摘要。没有发现独立的随机数状态字段。即使恢复参数、AdamW 和学习率，数据加载顺序、dropout 和 SIGReg 随机投影仍可能变化。记录中断轮次、代码提交、镜像版本、恢复日志和新输出位置。论文中披露中断，不能称为逐位相同的连续训练。

## 备份正在训练的模型

当前交接目录中已有独立的 CPU 轮询进程。不要重复启动。对后续新运行，可在第二个进程中使用[快照工具](../tools/proworld_snapshot.py)，`run` 是包含断点与日志的训练子目录，`archive` 在持久盘上。省略 `--hours` 只尝试一次。

```bash
python -Bu tools/proworld_snapshot.py --run "$run" --out "$archive" --hours 24
```

只将 `eNNN/ready.json` 视为完成标记。每隔 60 秒检查一次，避开最近 35 秒内的写入，复核完整轮次、训练步数、状态和副本 SHA-256。公开实现通过同盘目录改名发布，日志截至该轮末。现场的独立脚本最后写入完成标记，日志可能包含下一轮心跳，二者共用清单格式。轮询器随旧实例停止，换实例后按需要重新启用。最后一轮已完成时先走[末轮评估](PROWORLD.md)，不要续训到第 101 轮。

## 新实例或训练任务

1. 在[百舸创建训练任务](https://cloud.baidu.com/doc/AIHC/s/Tlib5k9l1)选自定义创建、兼容镜像、PyTorch、1 个 Worker、4 张同型号 A800。原开发机为 48 核、300 GiB。优先复用同档配置并核实实际限额、共享内存、存储和时长。未做多机或八卡等价性验证。控制台默认时长与管理员策略要分别确认。
2. 在[资源队列详情](https://cloud.baidu.com/doc/AIHC/s/lmo174t3x)核实队列允许训练、单节点同时有 4 卡和足够 CPU 及内存。排队中与调度中分开看。可见任务数不等于独立用户数，空闲卡总和不保证排得上。
3. 镜像需匹配[实测依赖](PROWORLD.md#可复查的环境和输入)。现场私有 `runtime.tar` 仅保存补充包，外加已有的环境记录。用 `sha256sum -c runtime.sha256` 复查后解到隔离目录，勿覆盖系统包。需要 Python 3.12、兼容的 CUDA 驱动及基础镜像中的 PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128 等。先核实导入版本、数据可读、输出可写、EGL 可用。公开仓库不分发镜像、环境包、数据、日志和断点。
4. 将私有盘挂入训练容器，包含作者 `src`、数据、`archive` 和可写的输出父目录。使用仓库同一提交下的完整 `tools` 目录。旧节点的进程号、临时环境和等待评估的进程不会自动迁移。

## 选择与校验

在仓库根目录，设 `archive` 为快照目录，`src` 为原作者源码目录，`data` 为 Cube HDF5 的文件路径，`out` 为持久盘上未创建的新路径。只在确认旧作业结束后选定最终快照。下面先列出可用轮次，人工核对最近的 `epoch_end` 和备份日志。若日志领先，再检查原完整断点，避免不必要的回退。

```bash
set -eu
for meta in "$archive"/e[0-9][0-9][0-9]/ready.json
do
  test ! -f "$meta" || cat "$meta"
  echo
done
snapshot="$(python -c 'import pathlib,sys; print(max(pathlib.Path(sys.argv[1]).glob("e[0-9][0-9][0-9]/ready.json")).parent)' "$archive")"
epoch="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["epoch"])' "$snapshot/ready.json")"
python tools/proworld_resume_check.py "$snapshot/lewm_hyperbolic_weights.ckpt" --expected-epoch "$epoch"
```

[检查器](../tools/proworld_resume_check.py)只在 CPU 上用 `weights_only=True` 读取。对照返回的 `sha256` 和清单，确认 `boundary_fields_match=true`。不要跳过失败的最新快照直接改用旧轮次。先排查写入是否完成、路径和恢复时间点。

## 一次启动训练和末轮评估

在[容器入口](https://cloud.baidu.com/doc/AIHC/s/mm346i20k)运行下面的命令一次。平台外层为单节点，脚本内部用一次 `torch.distributed.run --standalone` 拉起四个进程。不要嵌套两层 torchrun。使用环境中的绝对路径，保持所有 Python 依赖在切换工作目录后仍可访问。

```bash
python -Bu tools/proworld_continue.py --snapshot "$snapshot" --src "$src" --data "$data" --out "$out"
```

[入口](../tools/proworld_continue.py)核对清单、大小、摘要、设备数，建立新缓存并链接原数据。若数据已完成 100 轮，入口拒绝继续。[训练启动器](../tools/proworld_train.py)由 rank 0 写入并核验断点，其余进程等待本次运行的完成标记。作者 Manager 使用新目录同名文件传入 `Trainer.fit`。各进程应在第一批更新前打印 `RESUME_VERIFIED`，核对 AdamW 一阶和二阶矩存在、参数步数、调度器步数及学习率。恢复失败时保留现场，禁止删掉参数改为从零开始。

| 检查点 | 以第 30 轮为例 |
|---|---|
| `train.log` | rank 0 至 3 分别提示第 31 轮，步数 90,690 |
| `cache/p04_seed42/progress.jsonl` | `resume` 90,690，下一条训练记录 90,691。计时从新进程开始 |
| 最后一轮 | `epoch_end` 100、302,300 步、每轮 3,023 批、4 进程 |
| `eval.log` 与 `eval42` | 训练成功才执行 `--trained42 --seed 42 --count 50`，核对 `DONE`、`audit.json` 和 `cases.npz`，与 P01 逐局对齐 |

若仅评估失败，设置 `STABLEWM_HOME="$out/cache"` 并按原评估命令在新评估目录重试。不要重跑训练。当前验证覆盖真实断点读取及本地合成测试，跨实例四卡首步与末轮评估尚待实测。
