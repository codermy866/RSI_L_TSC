#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source v6.env
mkdir -p "$R6"/{private,logs} figures/v6
{
 python -m unittest discover -s tests
 python -m unittest decision_v2.test_readers decision_v3.test_decision_math decision_v3.test_pipeline decision_v5.tests
 python -m unittest discover -s tests/v4
 python -m unittest discover -s tests/v6
 CUDA_VISIBLE_DEVICES=0 python -m decision_v6.mechanism
} >"$R6/logs/tests6" 2>&1
