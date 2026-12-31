#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
umask 077
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
exec 9>run/grid_queue.lock
flock -n 9 || exit 0
p="${HYPER_JEPA_PYTHON:-python}"
for t in noisy clean;do
 for n in {1..100}; do [[ -f run/${t}_w42/DONE ]] && break; sleep 6; done
 test -f run/${t}_w42/DONE
 if [[ ! -s run/${t}.npz ]];then
 "$p" -Bu engine/make_labels.py --data data/grid/$t.npz --ckpt run/${t}_w42/last.pt --cache-dir /dev/shm/hj27 --features run/${t}_features.npz --out run/${t}.npz --count 0 --max-nodes 4000 > logs/${t}_labels.log 2>&1 || tail -20 logs/${t}_labels.log
 fi
done
for arm in hyp_time euc_time hyp_graph euc_graph hyp_drop;do
 for t in noisy clean;do
 test ! -f STOP || exit 0
 test ! -e run/${t}_${arm}/DONE || continue
 if [[ -e data/visual-cube-single-play-v0.npz || -e data/visual-scene-play-v0.npz ]];then
   if [[ -f run/noisy_hyp_graph/DONE && -f run/noisy_euc_graph/DONE ]];then exit 0;fi
 fi
 while (( $(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits)<20000 ));do sleep 15; [[ ! -e STOP ]] || exit 0;done
 echo "$(date -Is) $arm $t"
 lab=()
 if [[ -e run/${t}.npz ]];then lab=(--labels run/${t}.npz);elif [[ $arm != *_time ]];then continue;fi
 "$p" -Bu engine/train.py --task "$t" --data data/grid/$t.npz --out run/${t}_${arm} --arm "$arm" --init run/${t}_w42/last.pt --size 112 --batch 128 --epochs 10 --save-every 490 "${lab[@]}" > logs/${t}_${arm}.log 2>&1 || { tail -15 logs/${t}_${arm}.log; exit 1; }
 done
done
date -Is
