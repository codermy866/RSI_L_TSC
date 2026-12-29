#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source v6.env
mkdir -p "$R6"/{private,logs} figures/v6
python -m decision_v6.audit >>"$R6/logs/audit" 2>&1
