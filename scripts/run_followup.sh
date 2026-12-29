#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")/.."
source v8.env
export R8="$PWD/../RSI_L_TSC_v8/results/v8"
d=results/v8_followup
mkdir -p "$d"/{logs,private} figures/v8_followup
l="$d/logs/$(date +%Y%m%d-%H%M%S)"
mkdir "$l"
sha256sum -c configs/v8_followup/freeze.sha256
sha256sum -c configs/v8/freeze.sha256
python - <<'PY'
from pathlib import Path
import os,decision_v8.verify as v
v.P=Path(os.environ['R8'])/'private'
assert (v.P/'source.sha256').exists()
assert (v.P.parent/'decision').read_text().strip()=='INCONCLUSIVE'
v.inputs()
PY
python -m rsi_tsc.benchmark --data "$DATA" --check-only >"$l/benchmark" 2>&1
python -m unittest discover -s tests/v8 >"$l/visibility" 2>&1
python -m unittest discover -s tests/v8_followup >"$l/unittest" 2>&1
CUDA_VISIBLE_DEVICES=0 python -m decision_followup.replay smoke >"$l/smoke" 2>&1
for gpu in 0 1;do
 CUDA_VISIBLE_DEVICES=$gpu nice -n 15 python -m decision_followup.replay "$gpu" >"$l/gpu$gpu" 2>&1 &
 ids[$gpu]=$!
done
rc=0
for id in "${ids[@]}";do wait "$id" || rc=1;done
test "$rc" = 0
python -m decision_followup.stats | tee "$l/stats"
bash scripts/check_ranking.sh
python -m decision_followup.validate | tee "$l/verify"
python -m decision_followup.export | tee "$l/export"
