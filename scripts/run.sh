#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export STEPS="${STEPS:-3000}"
export BATCH_RAYS="${BATCH_RAYS:-4096}"
export IMAGE_SIZE="${IMAGE_SIZE:-40}"
export VIEWS="${VIEWS:-10}"
export GAUSSIAN_PRIMITIVES="${GAUSSIAN_PRIMITIVES:-30}"
export NEURAL_PRIMITIVES="${NEURAL_PRIMITIVES:-16}"

bash scripts/reproduce.sh
python validate.py --compare
