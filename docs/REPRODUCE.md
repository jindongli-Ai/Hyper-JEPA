# 复现 Hyper-JEPA 操作任务开发集实验

以下是早期 D 系列开发实验的命令。当前优先执行 [Protocol A 主实验](EXPERIMENTS.md#实验协议)，使用[ProWorld 发布版命令](PROWORLD.md)，接手时先核对 [P04 运行状态](HANDOFF.md#当前阶段)。Protocol B 为第二优先级。

以下命令从项目根目录在 Linux Bash 中执行。先完成环境检查与数据校验，再选择整套运行或单任务复现。两种方式共用输出目录，请勿同时运行。

## 1. 准备两个 Python 环境

下表记录本轮实验的实际版本。两个环境均使用 Python 3.12.3 和 PyTorch 2.11.0+cu128。仿真通过 EGL 离屏渲染。

| 环境 | NumPy | SciPy | 其他依赖 |
|---|---|---|---|
| 训练、图标签与统计 | 2.5.5 | 1.18.1 | CUDA 版 PyTorch |
| 仿真与闭环评估 | 1.26.4 | 1.15.3 | ogbench 1.2.2、dm-control 1.0.28、gymnasium 1.4.0、mujoco 3.3.0、同版 PyTorch |

将两个环境的解释器分别记为 `T` 和 `S`。下文假设它们位于项目内的两个虚拟环境中。完整训练需要支持 BF16 的 CUDA 设备。调度器使用 `nvidia-smi` 检查可用显存。

```bash
set -euo pipefail
T="$PWD/.venv-train/bin/python"
S="$PWD/.venv-sim/bin/python"
export HYPER_JEPA_SIM_PYTHON="$S" HYPER_JEPA_CACHE="$PWD/cache"
export MUJOCO_GL=egl
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
mkdir -p data cache run eval logs
```

**最小测试与任务预览**使用合成数据或小型仿真模型。预览命令只列出默认三个种子的 76 项任务，包含审计和标签生成，不会启动训练。

```bash
"$T" engine/test_ogdata.py
"$T" engine/test_vote_graph.py
"$T" engine/test_geometry.py
"$T" engine/compare_dev.py --self-test
"$S" engine/test_env_eval.py
"$S" engine/plan_eval.py --self-test --device cpu
"$T" engine/dispatch.py --dry-run --gpus 0 --seeds 42 1337 3407
```

## 2. 下载并校验训练文件

保留 [OGBench 原始文件](https://rail.eecs.berkeley.edu/datasets/ogbench/) 的文件名和末帧标记。以下 SHA-256 来自本轮使用的训练文件。两项都应显示 `OK`。

```bash
base=https://rail.eecs.berkeley.edu/datasets/ogbench
for file in visual-cube-single-play-v0.npz visual-scene-play-v0.npz; do
  if [[ ! -f data/$file ]]; then
    curl -fL --retry 3 -C - "$base/$file" -o "data/$file.part"
    mv "data/$file.part" "data/$file"
  fi
done
sha256sum -c - <<'SHA256'
8de92b80f0c11d32b8621a98c473006313771a32da11a333b5d473db197d95c0  data/visual-cube-single-play-v0.npz
807238ca875e12d5c3dcad0f453b8d3aa9858041fd2c8141b99555eaa675066d  data/visual-scene-play-v0.npz
SHA256
```

数据加载器以种子 42 按完整轨迹留出约 10% 作开发集。官方 `*-val.npz` 文件保留给独立测试，以上步骤不下载它们。

## 3A. 整套运行

将 `--gpus 0` 改成实际分配的物理卡编号列表。训练启动阈值为每卡空闲 43,000 MiB，工作盘空闲不足 40 GiB 时暂停派发。还需为解压后的 RGB 缓存和检查点预留空间。

```bash
"$T" engine/dispatch.py --gpus 0 --seeds 42 1337 3407 --hours 24
```

24 小时是停止派发新任务的时限。查看 `run/queue_status.json` 的 `failed`、`skipped` 和 `active`，并按任务名查看 `logs/`。在相同配置下重新运行可续接已保存的批次和检查点。更换数据或协议时使用新的工作目录。

同一任务、同一训练种子下的四个主模型共享预热权重与最多 50,000 个训练窗口。图标签覆盖率低于 2% 或正向标签少于 500 个时跳过依赖图的模型。两个消融只安排首个种子。若没有反向标签，还会跳过与图模型相同的过滤消融。

## 3B. 手动复现 Cube 的一个种子

以下示例从空输出目录开始，使用物理卡 0、训练种子 42。默认批量 128、输入尺寸 224、训练 10 轮。先检查初始未达标子集的原动作回放成功率至少为 50%，且平均重置图像绝对误差不超过 15。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0
D=data/visual-cube-single-play-v0.npz
C="$HYPER_JEPA_CACHE"
"$S" engine/env_eval.py "$D" --task cube --cache-dir "$C" --count 50 --output eval/cube_audit.jsonl
"$T" - <<'PY'
import json, statistics
rows = [r for r in map(json.loads, open("eval/cube_audit.jsonl")) if r["policy"] == "replay"]
hard = [r["success"] for r in rows if not r["initial_success"]]
assert len(rows) == 50 and hard and statistics.mean(hard) >= 0.5
assert statistics.mean(r["reset_mae"] for r in rows) <= 15
PY
"$T" engine/train.py --task cube --data "$D" --cache-dir "$C" --seed 42 --arm warm --out run/cube_w42
"$T" engine/make_labels.py --data "$D" --cache-dir "$C" --ckpt run/cube_w42/last.pt \
  --seed 42 --count 50000 --max-nodes 5000 --features run/cube42_features.npz --out run/cube42.npz
```

检查 `labels_written` 中的 `coverage` 和 `forward`。满足上述门槛后执行四组训练及闭环评估。

```bash
for arm in euc_time euc_graph hyp_time hyp_graph; do
  "$T" engine/train.py --task cube --data "$D" --cache-dir "$C" --seed 42 --arm "$arm" \
    --init run/cube_w42/last.pt --labels run/cube42.npz --out "run/cube42_$arm"
done
for name in cube_w42 cube42_euc_time cube42_euc_graph cube42_hyp_time cube42_hyp_graph; do
  cost=trajectory
  if [[ $name == cube_w42 ]]; then cost=l2; fi
  "$S" engine/plan_eval.py --task cube --data "$D" --cache-dir "$C" --ckpt "run/$name/last.pt" \
    --out "eval/$name" --split dev --preset dev --count 50 --env-batch 4 --device cuda --cost "$cost"
done
```

## 4. 汇总与解读

```bash
"$T" engine/full_report.py --verify-checkpoints --out run/full_report.json
"$T" tools/render_results.py --input run/full_report.json --out run/RESULTS.md
```

可在部分完成时汇总。退出码 2 表示存在被拒绝的记录，请检查 JSON 中各任务的 `errors`。已验证结果在 `models`、`per_seed` 和 `pairwise` 中。

每个任务共用种子 20261230 生成的 50 个开发窗口。Cube 与 Scene 的目标偏移分别为 25、50 步，执行预算为 50、100 步。预热模型用终点 L2，其余模型用轨迹代价。原动作回放仅验证状态恢复。

分别报告全部窗口和初始未达标子集。配对差只取共同训练种子，按源轨迹整簇重采样 10,000 次。区间不涵盖重新训练带来的波动。开发集结果不能支持 SOTA 结论。详见[方法与评估流程](PIPELINE.md)及[结果页](RESULTS.md)。

## 5. 复现 D02 多步检索和 D03 固定候选

在完整开发队列结束后运行。沿用前面的环境和数据目录，示例使用一张已分配的物理卡。先确认全部 24 个几何模型都已通过检查。两个诊断无需重新训练。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0
for task in cube scene; do
  D=data/visual-scene-play-v0.npz
  if [[ $task == cube ]]; then D=data/visual-cube-single-play-v0.npz; fi
  ckpts=()
  for seed in 42 1337 3407; do
    for arm in euc_time euc_graph hyp_time hyp_graph; do
      ckpts+=("run/${task}${seed}_${arm}/last.pt")
    done
  done
  "$T" engine/rollout_check.py --ckpt "${ckpts[@]}" --cache-dir "$HYPER_JEPA_CACHE" \
    --count 512 --seed 617 --batch 64 --gallery-size 128 --out "run/diag_${task}_rollout.json"
  "$S" engine/action_probe.py --task "$task" --data "$D" --cache-dir "$HYPER_JEPA_CACHE" \
    --ckpt "${ckpts[@]}" --window-seed 20261230 --donor-seed 17 --out "eval/diag_${task}_d03"
done
```

D02 按任务核对 `rows_sha256`，读取每个 `horizons` 条目的 `metric_rgb_retrieval`。D03 按任务核对 `protocol_sha256`，将模型的 `sha256` 与 D01 的 `checkpoint_sha256` 比对。按 `initially_unsolved.without_recorded` 汇总。带原示范的 `with_recorded` 单列。两项都不计入 D01 的闭环分数。

## 6. 复现规划和动作排序对照

D04 到 D06 的命令和计算预算见[规划实验](PLANNING.md)。D07 依赖 D01 预热权重、标签和已验证的窗口。按实际分配的设备修改卡号。

```bash
"$T" -B engine/test_action_rank.py
"$T" -B engine/action_queue.py --gpus 0 --dry-run
"$T" -Bu engine/action_queue.py --gpus 0 --hours 2
```

调度器固定种子 42，在两个任务上各训练双曲图与欧氏图并按 D01 设置评估，保存到 `run/d07/` 和 `eval/d07/`。它核对预热检查点、清单和标签元数据，首次保存输入摘要，重启时重新核对。原运行使用 `--trainer` 指向与该版本训练代码相同的独立副本以保留旧入口。新克隆默认直接使用 `engine/train.py`。训练和评估采用相同的模型定义。

## 7. 复核同状态动作排序和跨轨迹表现

D07 用 `"$T" -B engine/rank_report.py --out run/d07_summary.json` 汇总。脚本逐一核对权重、预热来源、动作排序权重、训练步数、标签、同一批开发集窗口与每局评估开销。

D08 固定使用 D01 模型，权重不再训练。在 D01 闭环未用过的开发轨迹中抽取新窗口，原 CEM 和平滑 CEM 都在这批新起点上重算。共享锁、显存和磁盘条件同 D05，D07 退出后才能启动 D08 的评估队列。先生成清单和独立审计。

```bash
"$T" -B engine/confirm_dev.py --prepare-only
for task in cube scene; do
  D=data/visual-scene-play-v0.npz
  if [[ $task == cube ]]; then D=data/visual-cube-single-play-v0.npz; fi
  CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 "$S" -Bu engine/env_eval.py "$D" \
    --cache-dir "$HYPER_JEPA_CACHE" --task "$task" --count 50 --window-seed 20261231 \
    --manifest "run/d08/$task.jsonl" --output "eval/d08_${task}_audit.jsonl"
done
```

先按 D01 门槛检查 50 个窗口的回放和随机动作。回放使用原轨迹的动作，属于复位诊断。随机动作执行预算与学习模型一致。主分析保留全部 50 个窗口。

```bash
"$T" -B engine/confirm_dev.py --dry-run --gpus 0
"$T" -Bu engine/confirm_dev.py --gpus 0 --hours 2
"$T" -B engine/confirm_report.py --verify-checkpoints --out run/d08_summary.json
```

将 D07 和 D08 汇总私下复制到本地 `results/planning/`，执行 `python -B tools/render_followup.py` 生成可公开的汇总。该工具要求两个实验都完整且已通过检查。

## 8. 预热控制与动作统计

使用训练环境运行。训练动作统计只载入动作和轨迹边界。D09 复用两批既有清单，第一批的原始预热结果直接读 D01。另跑 18 个评估，每项 50 局。报告需要 D01、D06、D08 的对照文件和对应权重。单卡执行时按实际设备编号修改。

```bash
"$T" -B engine/action_stats.py
"$T" -B engine/warm_control.py --dry-run
"$T" -Bu engine/warm_control.py --gpus 0 --hours 2
"$T" -B engine/warm_control.py --report run/d09_summary.json
```

## 9. ProWorld 基线校准

**D10 已完成。** 依赖 D01 各自的权重和开发窗口。下面的调度命令只用于从头复核，已有结果直接调用报告脚本。D10 仍使用开发数据，`full` 只改变 CEM 搜索预算。

```bash
"$T" -B engine/plan_queue.py --phase d10 --gpus 0 --dry-run
"$T" -Bu engine/plan_queue.py --phase d10 --gpus 0 --hours 3
"$T" -B engine/compare_planners.py --variants full --verify-checkpoints --out run/d10_summary.json
```

**D11 时间监督已完成。** 以下命令用于从头复现，已有结果无需重复提交。在仓库根目录设置上文的 T、S、HYPER_JEPA_CACHE。仿真环境必须能导入 ogbench，若使用本地依赖目录，将它加入 PYTHONPATH。每条命令在指定物理卡上运行一个任务，训练结束后自动在 D01 首批窗口上执行完整搜索。默认参数仍保留 D01 的模型与调度，D11 显式启用卷积和逐轮调度。

```bash
export T S HYPER_JEPA_CACHE
"$T" -B engine/test_protocol.py
bash engine/calibrate.sh cube 0
bash engine/calibrate.sh scene 0
```

训练以 2,500 次更新为间隔保存断点，最后一次更新也保存。用同一条命令恢复时保持代码、目录、参数和数据一致。若更换实验环境，先复核输入与恢复元数据。D12 只读核对使用 `--variants full_smooth`，参考组为 D10。D12 暂停派发，禁止将缺失种子计为失败。
