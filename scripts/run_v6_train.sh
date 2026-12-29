#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source v6.env
test "$(find "$R6/private" -name REPLAY |wc -l)" -eq 16
test -f "$R6/private/smoke/D4.lock"
sha256sum -c "$R6/freeze.sha256"
bash scripts/v6_dual.sh train
