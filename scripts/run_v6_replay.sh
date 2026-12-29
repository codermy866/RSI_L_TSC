#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source v6.env
mkdir -p "$R6"/{private,logs} figures/v6
if test -f "$R6/freeze.sha256";then sha256sum -c "$R6/freeze.sha256";fi
python -m decision_v6.replay smoke
CUDA_VISIBLE_DEVICES=0 python -m decision_v6.train smoke
if ! test -f "$R6/freeze.sha256"; then
 sha256sum configs/v6/protocol.json decision_v6/{replay,train,model,exchange_math}.py >"$R6/freeze.sha256"
fi
bash scripts/v6_dual.sh replay
