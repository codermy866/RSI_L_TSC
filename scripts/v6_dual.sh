#!/usr/bin/env bash
set -eo pipefail
source v6.env
worker(){
 for retry in 1 2;do
  CUDA_VISIBLE_DEVICES=$2 python -u -m decision_v6."$1" "$2" >>"$R6/logs/$1$2" 2>&1 && return 0
 done
 return 1
}
worker "$1" 0 & a=$!
worker "$1" 1 & b=$!
while kill -0 $a 2>/dev/null || kill -0 $b 2>/dev/null;do
 { date; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv; df -h . |tail -1; } >>"$R6/logs/resources"
 sleep 10
done
rc=0; wait "$a" || rc=1; wait "$b" || rc=1; exit $rc
