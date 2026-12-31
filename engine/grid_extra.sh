#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
umask 077
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
exec 9>run/grid_extra.lock
flock -n 9 || exit 0
flock -w 3600 run/grid_queue.lock true || exit 1
p="${HYPER_JEPA_PYTHON:-python}"
for arm in hyp_filter hyp_none hyp_time_local hyp_graph_local euc_time_local euc_graph_local; do
 for t in noisy clean; do
   if [[ -f STOP || -f PAUSE || -s data/visual-cube-single-play-v0.npz || -s data/visual-scene-play-v0.npz ]]; then break 2; fi
   if [[ "$t" == clean && "$arm" == hyp_filter ]] || [[ -e run/${t}_${arm}/DONE ]]; then continue;fi
   (( $(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)>20000 )) || break 2
   (( $(df -BG --output=avail .|tail -1|tr -dc '0-9')>40 )) || break 2
   echo "$(date -Is) $arm $t"
   "$p" -Bu engine/train.py --task "$t" --data data/grid/$t.npz --out run/${t}_${arm} --arm "$arm" --init run/${t}_w42/last.pt --size 112 --batch 128 --epochs 10 --save-every 490 --labels run/${t}.npz >logs/${t}_${arm}.log 2>&1 || { tail -15 logs/${t}_${arm}.log; exit 1; }
 done
done
echo "$(date -Is) scoring"
"$p" -Bu engine/grid_score.py --device cuda:0 --out run/grid_scores.json >logs/scores.log 2>&1
"$p" -Bu engine/grid_diagnose.py --device cuda:0 --out run/grid_diagnose.json >logs/diag.log 2>&1
date -Is
