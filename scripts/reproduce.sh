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

DATA_PATH="${DATA_PATH:-data/generated/synthetic_views.pt}"
IMAGE_SIZE="${IMAGE_SIZE:-40}"
VIEWS="${VIEWS:-10}"

python -m data.synthetic_scene --out "$DATA_PATH" --image-size "$IMAGE_SIZE" --views "$VIEWS" --test-views 2
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate.sh checkpoints/gaussian_primitives/predictions.pt checkpoints/neural_primitives/predictions.pt
