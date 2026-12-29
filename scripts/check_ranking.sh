#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")/.."
source v8.env
export R8="$PWD/../RSI_L_TSC_v8/results/v8"
l=results/v8_followup/logs/rank-$(date +%Y%m%d-%H%M%S)
mkdir -p "$l"
sha256sum -c configs/v8_followup/replication.sha256
CUDA_VISIBLE_DEVICES=0 nice -n 15 python -m decision_followup.replication smoke >"$l/smoke" 2>&1
for gpu in 0 1;do
 CUDA_VISIBLE_DEVICES=$gpu nice -n 15 python -m decision_followup.replication "$gpu" >"$l/gpu$gpu" 2>&1 &
 ids[$gpu]=$!
done
rc=0
for id in "${ids[@]}";do wait "$id" || rc=1;done
test "$rc" = 0
python -m decision_followup.replication summary | tee "$l/stats"
