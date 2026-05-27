#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

DATA_PATH="${DATA_PATH:-data/generated/synthetic_views.pt}"
EXPERIMENT="${EXPERIMENT:-synthetic_low_memory}"
OUT="${OUT:-checkpoints/gaussian_primitives}"
STEPS="${STEPS:-1800}"
BATCH_RAYS="${BATCH_RAYS:-4096}"
GAUSSIAN_PRIMITIVES="${GAUSSIAN_PRIMITIVES:-30}"

python -m baseline.train_gaussian \
  --data "$DATA_PATH" \
  --out "$OUT" \
  --experiment "$EXPERIMENT" \
  --steps "$STEPS" \
  --batch-rays "$BATCH_RAYS" \
  --primitives "$GAUSSIAN_PRIMITIVES"

bash scripts/evaluate.sh "$OUT/predictions.pt"
