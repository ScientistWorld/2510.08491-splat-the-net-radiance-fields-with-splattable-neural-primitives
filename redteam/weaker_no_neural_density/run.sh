#!/bin/bash
# Check (weaker variant, key idea removed): same ellipsoid primitives, colour
# model, loss and 5,400-step schedule as the reference, but the per-primitive
# neural density is replaced by a constant density (see train_const.py).
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=weaker_no_neural_density
make_sandbox "$NAME"
const() {
  local exp="$1" data="$2" out="$3" method="$4" prims="$5" hidden="$6"
  (cd "$SB" && python "$RT/$NAME/train_const.py" --data "$data" --out "$out" --experiment "$exp" \
    --steps 5400 --batch-rays 4096 --primitives "$prims" --hidden "$hidden" --omega0 30 \
    --method-name "$method" --lr 1e-3 --seed 11)
}
const synthetic_low_memory "$LM" checkpoints/synthetic_low_memory/neural_primitives neural_primitives 16 8
const synthetic_high_frequency "$HF" checkpoints/synthetic_high_frequency/neural_primitives neural_primitives 18 8
const network_width_ablation "$LM" checkpoints/network_width_ablation/neural_primitives_hidden4 neural_primitives_hidden4 16 4
const network_width_ablation "$LM" checkpoints/network_width_ablation/neural_primitives_hidden8 neural_primitives_hidden8 16 8
run_train_eval "$NAME"
run_hidden_test "$NAME"
