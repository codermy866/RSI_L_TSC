#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source v7.env
mkdir -p "$R7"/{logs,private} figures/v7
exec >>"$R7/logs/run" 2>&1
trap 'echo "failure line $LINENO" >>"$R7/logs/failures"' ERR
sha256sum -c configs/v7/freeze.sha256
python -m rsi_tsc.benchmark --data "$DATA" --check-only >"$R7/logs/check"
python -m decision_v7.audit
worker(){
 for attempt in 1 2;do
  CUDA_VISIBLE_DEVICES=$1 python -m decision_v7.bank "$1" >>"$R7/logs/gpu$1" 2>&1 && return 0
  echo "$1 $attempt" >>"$R7/logs/failures"
 done
 return 1
}
worker 0 & a=$!
worker 1 & b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
test "$rc" = 0
python -m decision_v7.study
python -m unittest discover -s tests/v7
python -m decision_v7.finish
