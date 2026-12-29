#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source v8.env
mkdir -p "$R8"/{logs,private} figures/v8
sha256sum -c configs/v8/freeze.sha256
sha256sum -c configs/v7/freeze.sha256
python -m decision_v8.verify inputs
python -m rsi_tsc.benchmark --data "$DATA" --check-only >"$R8/logs/benchmark" 2>&1
python -m unittest discover -s tests/v8 >"$R8/logs/tests" 2>&1
python -m decision_v7.audit >>"$R8/logs/audit" 2>&1
test -s "$R8/scan.json" || python -m decision_v8.scan >>"$R8/logs/scan" 2>&1
for gpu in 0 1;do
 CUDA_VISIBLE_DEVICES=$gpu python -m decision_v8.probe "$gpu" >>"$R8/logs/gpu$gpu" 2>&1 &
 ids[$gpu]=$!
done
rc=0
for id in "${ids[@]}";do wait "$id" || rc=1;done
test "$rc" = 0
CUDA_VISIBLE_DEVICES=0 python -m decision_v8.quality >"$R8/logs/quality" 2>&1
python -m decision_v8.stats | tee "$R8/logs/stats"
python -m decision_v8.plots
python -m decision_v8.verify verify
