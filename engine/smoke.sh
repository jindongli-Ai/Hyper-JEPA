#!/usr/bin/env bash
# Low-data diagnostics only. Full runs use different files, checkpoint paths and labels.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")/.."
case "$1" in
 cube) card=1;;
 scene) card=2;;
 *) exit 1;;
esac
t="$1"
exec 9>run/"${t}_smoke.lock"
flock -n 9 || exit 0
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$card MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$card
export OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
p="${HYPER_JEPA_PYTHON:-python}"
s="${HYPER_JEPA_SIM_PYTHON:-$p}"
dir=/dev/shm/hj27
data=$dir/${t}_smoke.npz
warm=${t}_smoke_w42
for i in {1..160};do
   if [[ -e STOP || -e PAUSE ]];then exit 0;fi
   if [[ -s run/$warm/DONE ]];then break;fi
   sleep 10
done
test -s run/$warm/DONE
function score_model {
 local name="$1" cost="$2"
 echo "$(date -Is) $name $cost"
 PYTHONPATH=$PWD/env "$s" -Bu engine/plan_eval.py --ckpt run/$name/last.pt --data "$data" --cache-dir "$dir" --out eval/"$name" --task "$t" --split dev --preset dev --count 20 --env-batch 4 --device cuda --cost "$cost" >logs/${name}_dev.log 2>&1 || { tail -10 logs/${name}_dev.log;return 1; }
 tail -1 logs/${name}_dev.log
}
if [[ ! -e eval/$warm/summary.json ]];then
 score_model "$warm" l2 || echo "Inspect planner error"
fi
if [[ -e STOP || -e PAUSE ]];then exit 0;fi
lab=run/${t}_smoke_labels.npz
if [[ ! -s "$lab" ]];then
 echo "$(date -Is) labels"
 "$p" -Bu engine/make_labels.py --data "$data" --ckpt run/$warm/last.pt --cache-dir "$dir" --features run/${t}_smoke_features.npz --out "$lab" --count 0 --max-nodes 4000 --seed 42 >logs/${t}_smoke_labels.log 2>&1 || { tail -15 logs/${t}_smoke_labels.log;exit 1; }
fi
tail -1 logs/${t}_smoke_labels.log
for arm in hyp_time hyp_graph euc_time euc_graph hyp_drop hyp_filter; do
 if [[ -e STOP || -e PAUSE || -s data/visual-cube-single-play-v0.npz || -s data/visual-scene-play-v0.npz ]];then exit 0;fi
 if [[ "$arm" != *_time ]];then
   "$p" -c 'import numpy as np, sys; y=np.load(sys.argv[1])["labels"];sys.exit(0 if (y>0).sum()>=300 and (y!=0).mean()>=.02 else 1)' "$lab" || { echo "too few labels"; exit 0; }
 fi
 (( $(nvidia-smi -i "$card" --query-gpu=memory.free --format=csv,noheader,nounits)>35000 )) || exit 0
 (( $(df -BG --output=avail .|tail -1|tr -dc '0-9')>40 )) || exit 0
 name=${t}_smoke_${arm}
 if [[ -e eval/$name/summary.json ]] && grep -q '"complete": true' eval/$name/summary.json;then continue;fi
 echo "$(date -Is) $name"
 "$p" -Bu engine/train.py --task "$t" --data "$data" --out run/"$name" --arm "$arm" --init run/$warm/last.pt --size 224 --batch 128 --epochs 4 --save-every 300 --labels "$lab" > logs/"$name".log 2>&1 || { tail -10 logs/"$name".log; exit 1; }
 score_model "$name" trajectory || echo "Inspect planner error"
done
date -Is
