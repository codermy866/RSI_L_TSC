#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source v6.env
mkdir -p "$R6"/{private,logs} figures/v6
sha256sum -c "$R6/freeze.sha256"
python -m decision_v6.statistics
python -m decision_v6.initial
if ! test -s "$R6/latency.csv";then CUDA_VISIBLE_DEVICES=0 python -m decision_v6.latency;fi
python -m decision_v6.finish
