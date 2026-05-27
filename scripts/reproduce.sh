#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

IMAGE_SIZE="${IMAGE_SIZE:-40}"
VIEWS="${VIEWS:-10}"
BASELINE_STEPS="${BASELINE_STEPS:-${STEPS:-1800}}"
# The paper trains neural primitives longer than 3DGS because optimizing many
# tiny density networks converges more slowly. This keeps that protocol at a
# scaled 3x ratio instead of giving both representations identical steps.
NEURAL_STEPS="${NEURAL_STEPS:-${STEPS:-5400}}"
BATCH_RAYS="${BATCH_RAYS:-4096}"
GAUSSIAN_PRIMITIVES="${GAUSSIAN_PRIMITIVES:-30}"
NEURAL_PRIMITIVES="${NEURAL_PRIMITIVES:-16}"

run_experiment() {
  local experiment="$1"
  local data_path="$2"
  local ripple_scale="$3"
  local gaussian_primitives="$4"
  local neural_primitives="$5"

  python -m data.synthetic_scene \
    --out "$data_path" \
    --image-size "$IMAGE_SIZE" \
    --views "$VIEWS" \
    --test-views 2 \
    --ripple-scale "$ripple_scale"

  DATA_PATH="$data_path" EXPERIMENT="$experiment" OUT="checkpoints/$experiment/gaussian_primitives" \
    STEPS="$BASELINE_STEPS" BATCH_RAYS="$BATCH_RAYS" GAUSSIAN_PRIMITIVES="$gaussian_primitives" \
    bash scripts/baseline.sh

  DATA_PATH="$data_path" EXPERIMENT="$experiment" OUT="checkpoints/$experiment/neural_primitives" \
    STEPS="$NEURAL_STEPS" BATCH_RAYS="$BATCH_RAYS" NEURAL_PRIMITIVES="$neural_primitives" \
    bash scripts/method.sh
}

run_experiment synthetic_low_memory data/generated/synthetic_low_memory.pt 1.0 "$GAUSSIAN_PRIMITIVES" "$NEURAL_PRIMITIVES"
run_experiment synthetic_high_frequency data/generated/synthetic_high_frequency.pt 1.8 36 18
bash scripts/ablation.sh

bash scripts/evaluate.sh \
  checkpoints/synthetic_low_memory/gaussian_primitives/predictions.pt \
  checkpoints/synthetic_low_memory/neural_primitives/predictions.pt \
  checkpoints/synthetic_high_frequency/gaussian_primitives/predictions.pt \
  checkpoints/synthetic_high_frequency/neural_primitives/predictions.pt \
  checkpoints/network_width_ablation/neural_primitives_hidden4/predictions.pt \
  checkpoints/network_width_ablation/neural_primitives_hidden8/predictions.pt
