#!/bin/bash
# Train the paper's method (splattable neural primitives) on all 8 Blender scenes
# of one experiment and write checkpoints/<experiment>/<entry>/predictions.pt.
#
# Usage: EXPERIMENT=blender_low_memory bash scripts/method.sh [extra method.train args]
#   blender_low_memory -> 200 primitives (paper Table 1, 0.1 MB column)
#   blender_mid_memory -> 1000 primitives (paper Table 1, 0.4 MB column)

set -e

cd "$(dirname "$0")/.."

EXPERIMENT="${EXPERIMENT:-blender_low_memory}"
case "$EXPERIMENT" in
  blender_low_memory) DEFAULT_PRIMS=200 ;;
  blender_mid_memory) DEFAULT_PRIMS=1000 ;;
  *) echo "unknown experiment $EXPERIMENT" >&2; exit 1 ;;
esac

python -m method.train \
  --experiment "$EXPERIMENT" \
  --entry "${ENTRY:-neural_primitives}" \
  --primitives "${NEURAL_PRIMITIVES:-$DEFAULT_PRIMS}" \
  --steps "${STEPS:-15000}" \
  --seed "${SEED:-0}" \
  --out-root "${OUT_ROOT:-checkpoints}" \
  "$@"
