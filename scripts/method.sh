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
IMAGE_SIZE="${IMAGE_SIZE:-40}"
VIEWS="${VIEWS:-10}"
RIPPLE_SCALE="${RIPPLE_SCALE:-1.0}"
EXPERIMENT="${EXPERIMENT:-synthetic_low_memory}"
OUT="${OUT:-checkpoints/neural_primitives}"
STEPS="${STEPS:-1800}"
BATCH_RAYS="${BATCH_RAYS:-4096}"
NEURAL_PRIMITIVES="${NEURAL_PRIMITIVES:-16}"
HIDDEN="${HIDDEN:-8}"
OMEGA0="${OMEGA0:-30}"
METHOD_NAME="${METHOD_NAME:-neural_primitives}"
LR="${LR:-1e-3}"

if [ ! -e "$DATA_PATH" ]; then
  python -m data.synthetic_scene --out "$DATA_PATH" --image-size "$IMAGE_SIZE" --views "$VIEWS" --test-views 2 --ripple-scale "$RIPPLE_SCALE"
fi

python -m method.train \
  --data "$DATA_PATH" \
  --out "$OUT" \
  --experiment "$EXPERIMENT" \
  --steps "$STEPS" \
  --batch-rays "$BATCH_RAYS" \
  --primitives "$NEURAL_PRIMITIVES" \
  --hidden "$HIDDEN" \
  --omega0 "$OMEGA0" \
  --method-name "$METHOD_NAME" \
  --lr "$LR"

bash scripts/evaluate.sh "$OUT/predictions.pt"
