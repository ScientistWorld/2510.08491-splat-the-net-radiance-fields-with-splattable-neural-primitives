#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

DATA_PATH="${DATA_PATH:-data/generated/synthetic_views.pt}"
EXPERIMENT="${EXPERIMENT:-synthetic_low_memory}"
OUT="${OUT:-checkpoints/neural_primitives}"
STEPS="${STEPS:-1800}"
BATCH_RAYS="${BATCH_RAYS:-4096}"
NEURAL_PRIMITIVES="${NEURAL_PRIMITIVES:-16}"
HIDDEN="${HIDDEN:-8}"
OMEGA0="${OMEGA0:-30}"
METHOD_NAME="${METHOD_NAME:-neural_primitives}"

python -m method.train \
  --data "$DATA_PATH" \
  --out "$OUT" \
  --experiment "$EXPERIMENT" \
  --steps "$STEPS" \
  --batch-rays "$BATCH_RAYS" \
  --primitives "$NEURAL_PRIMITIVES" \
  --hidden "$HIDDEN" \
  --omega0 "$OMEGA0" \
  --method-name "$METHOD_NAME"

bash scripts/evaluate.sh "$OUT/predictions.pt"
