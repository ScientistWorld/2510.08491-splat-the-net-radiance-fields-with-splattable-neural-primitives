#!/bin/bash
# Hardening verification: reference, baselines, extra seeds, better/weaker variants
# and shortcuts, all scored through the gym's hidden test in sandboxes.
# Resumable: finished training runs are skipped.

set -e

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD"

python -c "import torch, numpy, PIL; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'gpus', torch.cuda.device_count())"
python -m data.prepare_blender
if [ ! -f eval/test/gt_blender100.npz ]; then
  python -I eval/test/build_gt.py
fi

# Fail fast: every code path on a tiny budget, scored through the evaluators.
rm -rf checkpoints/_hardening/_smoke
python scripts/hardening/schedule.py --smoke
python scripts/hardening/sandbox.py --smoke

# Phase 1: the reference alone, then its train/test scores.
python scripts/hardening/schedule.py --phases 1
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

# Phases 2-3: baselines, seeds, variants, training shortcut, width ablation.
python scripts/hardening/schedule.py --phases 2 3 || echo "WARNING: some hardening tasks failed"

report=()
for p in checkpoints/blender_low_memory/neural_primitives \
         checkpoints/baselines/blender_low_memory/gaussian_primitives \
         checkpoints/baselines/blender_low_memory/gaussian_primitives_equal_memory \
         checkpoints/blender_mid_memory/neural_primitives \
         checkpoints/baselines/blender_mid_memory/gaussian_primitives \
         checkpoints/baselines/blender_mid_memory/gaussian_primitives_equal_memory; do
  [ -f "$p/predictions.pt" ] && report+=("$p/predictions.pt")
done
bash scripts/evaluate.sh --no-budget "${report[@]}"

ablation=(checkpoints/blender_low_memory/neural_primitives/predictions.pt)
for h in 4 16; do
  f=checkpoints/ablations/blender_low_memory/neural_primitives_hidden$h/predictions.pt
  [ -f "$f" ] && ablation+=("$f")
done
python -m eval.evaluate_predictions --no-budget --out notes/hardening/width_ablation_validation.json "${ablation[@]}"

python scripts/hardening/sandbox.py
python scripts/hardening/summarize.py
