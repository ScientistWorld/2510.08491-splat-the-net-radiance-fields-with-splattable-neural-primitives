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

python -m method.train \
  --data "$DATA_PATH" \
  --out "$OUT" \
  --experiment "$EXPERIMENT" \
  --steps "$STEPS" \
  --batch-rays "$BATCH_RAYS" \
  --primitives "$NEURAL_PRIMITIVES" \
  --hidden 8

bash scripts/evaluate.sh "$OUT/predictions.pt"
