#!/usr/bin/env bash
# Start from repository root. No raw patient data leave this machine.
set -euo pipefail
: "${DATA:?Set DATA to the absolute path of the six-view JSONL}"
ROOT="${ROOT:-runs/world_v1}"
STEPS="${STEPS:-2048}"
EPOCHS="${EPOCHS:-30}"
ROUNDS="${ROUNDS:-2}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=(python -m rsi_tsc.world_grid --data "$DATA" --devices 0 1 --steps "$STEPS" --epochs "$EPOCHS")
case "${1:-}" in
    check)
        python -m unittest discover -s tests
        python -c 'import torch; print(torch.__version__,torch.version.cuda); assert torch.cuda.device_count()>=2; print([torch.cuda.get_device_name(i) for i in (0,1)])'
        "${base[@]}" --check-only --out "$ROOT/check" ;;
    pilot)
        : "${CENTER:?Choose a development fold with CENTER}"
        "${base[@]}" --centers "$CENTER" --seeds 17 29 --dev-only --out "$ROOT/pilot" ;;
    solver)
        "${base[@]}" --shift --out "$ROOT/solver" ;;
    budget)
        for b in 2 6; do
            "${base[@]}" --budget "$b" --out "$ROOT/budget$b"
        done ;;
    rsi)
        "${base[@]}" --rounds "$ROUNDS" --out "$ROOT/rsi$ROUNDS" ;;
    *) echo 'Expected check | pilot | solver | budget | rsi' >&2; exit 2 ;;
esac
