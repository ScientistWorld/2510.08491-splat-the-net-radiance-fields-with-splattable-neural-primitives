#!/bin/bash
# Density-network width ablation (paper Table 3 trend, N_sigma in {4, 8, 16} at
# omega0 = 30) at the low-memory primitive count. Unscored: widths 4/16 change
# the memory footprint, so these go to checkpoints/ablations/ and are reported
# with `bash scripts/evaluate.sh --no-budget`.

set -e

cd "$(dirname "$0")/.."

for H in ${WIDTHS:-4 16}; do
  python -m method.train --experiment blender_low_memory --entry "neural_primitives_hidden${H}" \
    --primitives 200 --hidden "$H" --steps "${STEPS:-15000}" --seed "${SEED:-0}" \
    --out-root checkpoints/ablations "$@"
done
