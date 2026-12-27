#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source v5.env
mkdir -p "$R5"/{private,logs}
python -c 'import pyarrow' 2>/dev/null || { python -m venv .deps; .deps/bin/python -m pip install --target .deps/lib4 pyarrow==27.0.0; }
exec 9>"$R5/private/queue.lock"
flock -n 9
python -m decision_v5.check
CUDA_VISIBLE_DEVICES=0 python -m decision_v5.study enshi 17 smoke >>"$R5/logs/smoke2" 2>&1
worker(){
 local i=0
 for site in enshi jingzhou shiyan wuda xiangyang;do
  for seed in 17 29 43;do
   if ((i%2==$1));then
    for attempt in 1 2;do
     CUDA_VISIBLE_DEVICES=$1 python -u -m decision_v5.study "$site" "$seed" >>"$R5/logs/${site}_$seed" 2>&1 && break
    done
   fi
   i=$((i+1))
  done
 done
}
worker 0 & left=$!
worker 1 & right=$!
while kill -0 "$left" 2>/dev/null || kill -0 "$right" 2>/dev/null; do
 { date; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; find "$R5/private" -name DONE |wc -l; } >>"$R5/logs/resources"
 sleep 10
done
wait "$left"; wait "$right"
bash scripts/report_v5.sh
