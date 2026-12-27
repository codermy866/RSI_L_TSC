#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source v5.env
python -m decision_v5.stats
CUDA_VISIBLE_DEVICES=0 python -m decision_v5.exact
CUDA_VISIBLE_DEVICES=1 python -m decision_v5.diagnostics
python -m decision_v5.probe_stats
python -m decision_v5.report
