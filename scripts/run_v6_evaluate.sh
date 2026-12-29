#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source v6.env
sha256sum -c "$R6/freeze.sha256"
test "$(find "$R6/private" -name '*.lock'|wc -l)" -eq 112
CUDA_VISIBLE_DEVICES=0 python -m decision_v6.evaluate smoke
bash scripts/v6_dual.sh evaluate
