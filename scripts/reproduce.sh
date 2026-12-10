#!/bin/bash
# Reproduce the paper's fixed-memory comparison end to end (paper Table 1,
# 0.1 MB and 0.4 MB columns) on the 8 NeRF Synthetic scenes at 100x100.
#
# Assumes scripts/download.sh has fetched the dataset. Produces:
#   checkpoints/<experiment>/neural_primitives/predictions.pt          (the reference, ranked)
#   checkpoints/baselines/<experiment>/gaussian_primitives*/predictions.pt (3DGS baselines, reported)
#   scoring/scores.json (validation-view report incl. baselines)

set -e

cd "$(dirname "$0")/.."

python -m data.prepare_blender
if [ ! -f eval/test/gt_blender100.npz ]; then
  python -I eval/test/build_gt.py
fi

for EXP in blender_low_memory blender_mid_memory; do
  EXPERIMENT="$EXP" bash scripts/method.sh
  EXPERIMENT="$EXP" CONFIG=paper bash scripts/baseline.sh
  EXPERIMENT="$EXP" CONFIG=equal_memory bash scripts/baseline.sh
done

bash scripts/evaluate.sh --no-budget \
  checkpoints/blender_low_memory/neural_primitives/predictions.pt \
  checkpoints/baselines/blender_low_memory/gaussian_primitives/predictions.pt \
  checkpoints/baselines/blender_low_memory/gaussian_primitives_equal_memory/predictions.pt \
  checkpoints/blender_mid_memory/neural_primitives/predictions.pt \
  checkpoints/baselines/blender_mid_memory/gaussian_primitives/predictions.pt \
  checkpoints/baselines/blender_mid_memory/gaussian_primitives_equal_memory/predictions.pt
