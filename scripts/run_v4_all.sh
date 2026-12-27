#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source v4.env
mkdir -p "$D"/{logs,private} figures/v4 reports paper/v4
if ! python -c 'import pyarrow' 2>/dev/null; then
 python -m venv .deps
 .deps/bin/python -m pip install --target .deps/lib4 pyarrow==27.0.0
fi
dual() {
 CUDA_VISIBLE_DEVICES=0 python -m "decision_v4.$1" 0 >>"$D/logs/$1-0" 2>&1 & local a=$!
 CUDA_VISIBLE_DEVICES=1 python -m "decision_v4.$1" 1 >>"$D/logs/$1-1" 2>&1 & local b=$!
 wait "$a"; wait "$b"
}
python -m unittest discover -s tests
python -m unittest decision_v2.test_readers decision_v3.test_decision_math decision_v3.test_pipeline
python -m unittest discover -s tests/v4
python -m decision_v4.audit
dual pairs
if [ ! -f "$D/private/smoke_enshi_17_4/DONE" ]; then
 CUDA_VISIBLE_DEVICES=0 python -m decision_v4.job enshi 17 4 smoke
fi
git rev-parse HEAD >"$D/runner_version"
dual scan & scans=$!
python -m decision_v4.queue
dual controls
dual horizon
dual supplement
dual negative
wait "$scans"
python -m decision_v4.queue
bash scripts/run_v4_statistics.sh
