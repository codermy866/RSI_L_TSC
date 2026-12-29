#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source v6.env
mkdir -p "$R6"/{private,logs} figures/v6
for phase in audit replay mechanism train evaluate report;do
 bash scripts/run_v6_"$phase".sh 2>&1 | tee -a "$R6/logs/$phase.log"
done
