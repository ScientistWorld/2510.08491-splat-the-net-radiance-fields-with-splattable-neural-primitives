#!/bin/bash
# Train the 3D Gaussian primitive (3DGS) baseline on all 8 Blender scenes of one
# experiment. Baseline artifacts go to checkpoints/baselines/<experiment>/<entry>/
# so they are reported (scripts/evaluate.sh) but not ranked.
#
# Usage: EXPERIMENT=blender_low_memory CONFIG=paper|equal_memory bash scripts/baseline.sh
#   paper:        the paper's 3DGS primitive count (500 / 2000; more memory than the budget)
#   equal_memory: as many Gaussians as fit the neural reference's memory (335 / 1677)

set -e

cd "$(dirname "$0")/.."

EXPERIMENT="${EXPERIMENT:-blender_low_memory}"
CONFIG="${CONFIG:-paper}"
case "$EXPERIMENT/$CONFIG" in
  blender_low_memory/paper) PRIMS=500; ENTRY=gaussian_primitives ;;
  blender_low_memory/equal_memory) PRIMS=335; ENTRY=gaussian_primitives_equal_memory ;;
  blender_mid_memory/paper) PRIMS=2000; ENTRY=gaussian_primitives ;;
  blender_mid_memory/equal_memory) PRIMS=1677; ENTRY=gaussian_primitives_equal_memory ;;
  *) echo "unknown experiment/config $EXPERIMENT/$CONFIG" >&2; exit 1 ;;
esac

python -m baseline.train_gaussian \
  --experiment "$EXPERIMENT" \
  --entry "${ENTRY_OVERRIDE:-$ENTRY}" \
  --primitives "${GAUSSIAN_PRIMITIVES:-$PRIMS}" \
  --steps "${STEPS:-4500}" \
  --seed "${SEED:-0}" \
  --out-root "${OUT_ROOT:-checkpoints/baselines}" \
  "$@"
