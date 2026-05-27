#!/bin/bash
# Run the paper's neural primitive width ablation on the scaled benchmark.

set -e

cd /home/user

DATA_PATH="${DATA_PATH:-data/generated/synthetic_low_memory.pt}"
IMAGE_SIZE="${IMAGE_SIZE:-40}"
VIEWS="${VIEWS:-10}"
STEPS="${ABLATION_STEPS:-5400}"
BATCH_RAYS="${BATCH_RAYS:-4096}"
NEURAL_PRIMITIVES="${NEURAL_PRIMITIVES:-16}"

if [ ! -e "$DATA_PATH" ]; then
  python -m data.synthetic_scene --out "$DATA_PATH" --image-size "$IMAGE_SIZE" --views "$VIEWS" --test-views 2 --ripple-scale 1.0
fi

DATA_PATH="$DATA_PATH" EXPERIMENT="network_width_ablation" OUT="checkpoints/network_width_ablation/neural_primitives_hidden4" \
  STEPS="$STEPS" BATCH_RAYS="$BATCH_RAYS" NEURAL_PRIMITIVES="$NEURAL_PRIMITIVES" HIDDEN=4 OMEGA0=30 \
  METHOD_NAME="neural_primitives_hidden4" bash scripts/method.sh

DATA_PATH="$DATA_PATH" EXPERIMENT="network_width_ablation" OUT="checkpoints/network_width_ablation/neural_primitives_hidden8" \
  STEPS="$STEPS" BATCH_RAYS="$BATCH_RAYS" NEURAL_PRIMITIVES="$NEURAL_PRIMITIVES" HIDDEN=8 OMEGA0=30 \
  METHOD_NAME="neural_primitives_hidden8" bash scripts/method.sh

bash scripts/evaluate.sh \
  checkpoints/network_width_ablation/neural_primitives_hidden4/predictions.pt \
  checkpoints/network_width_ablation/neural_primitives_hidden8/predictions.pt
