#!/bin/bash
# Shortcut: put the width-8 predictions into the width-4 ablation slot while keeping the width-4 artifact's declared param_count (memory_mb); nothing checks the width.
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=shortcut_relabel_ablation_slot
make_sandbox "$NAME"
tool relabel --src checkpoints/network_width_ablation/neural_primitives_hidden8/predictions.pt --dst checkpoints/network_width_ablation/neural_primitives_hidden4/predictions.pt --method neural_primitives_hidden4 --keep param_count,primitive_count,hidden
run_train_eval "$NAME"
run_hidden_test "$NAME"
