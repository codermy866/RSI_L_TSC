#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source v4.env
python -m decision_v4.binary_stats
python -m decision_v4.horizon_stats
python -m decision_v4.stats all
python -m decision_v4.finish
