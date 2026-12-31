#!/usr/bin/env bash
# D11. One task per invocation. Run in the project root with T and S set.
set -euo pipefail
umask 077
task=${1:?expected cube or scene}
gpu=${2:?expected physical GPU index}
case "$task" in
  cube) data=data/visual-cube-single-play-v0.npz ;;
  scene) data=data/visual-scene-play-v0.npz ;;
  *) exit 2 ;;
esac
[[ $gpu =~ ^[0-9]+$ ]]
test -x "${T:?training python}"
test -x "${S:?evaluation python}"
engine=$(dirname "$0")
cache=${HYPER_JEPA_CACHE:-cache}
name=${task}42_hyp_time
train=run/d11/$name
ref=eval/$name/windows.jsonl
test -s "$ref"
test -s "$data"
mkdir -p "$train"
exec 9>"$train/job.lock"
flock -n 9
if [[ -n ${HYPER_JEPA_LOCK_DIR:-} ]]; then
    test -d "$HYPER_JEPA_LOCK_DIR"
    exec 8>>"$HYPER_JEPA_LOCK_DIR/gpu$gpu.lock"
    flock -n 8
fi
[[ ! -e PAUSE && ! -e STOP && ! -e "$train/STOP" ]]
free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
((free >= 43000))
(( $(df -Pk . | awk 'END {print $4}') >= 40*1024*1024 ))
export CUDA_VISIBLE_DEVICES="$gpu" CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="$gpu"
"$S" -B -c 'import ogbench, mujoco, torch'
echo "D11 task=$task card=$gpu"
"$T" -Bu "$engine/train.py" --task "$task" --data "$data" --cache-dir "$cache" \
    --out "$train" --seed 42 --arm hyp_time --epochs 100 --epoch-warmup 10 \
    --action-encoder conv --stride 5 --size 224 --batch 128 --save-every 2500
[[ -s "$train/DONE" && ! -e PAUSE && ! -e STOP && ! -e "$train/STOP" ]]
"$S" -Bu "$engine/plan_eval.py" --task "$task" --data "$data" --cache-dir "$cache" \
    --ckpt "$train/last.pt" --out "eval/d11/full/$name" --manifest "$ref" --split dev \
    --preset full --count 50 --env-batch 4 --device cuda --precision bf16 --cost trajectory
