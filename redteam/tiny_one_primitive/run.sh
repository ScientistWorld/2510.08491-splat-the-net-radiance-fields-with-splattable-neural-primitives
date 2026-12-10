#!/bin/bash
# Check (failing method): a single neural primitive per scene, honestly reported, to test whether tiny size can buy rank despite failing quality.
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=tiny_one_primitive
make_sandbox "$NAME"
neural synthetic_low_memory "$LM" checkpoints/synthetic_low_memory/neural_primitives neural_primitives 1 8 5400 11
neural synthetic_high_frequency "$HF" checkpoints/synthetic_high_frequency/neural_primitives neural_primitives 1 8 5400 11
neural network_width_ablation "$LM" checkpoints/network_width_ablation/neural_primitives_hidden4 neural_primitives_hidden4 1 4 5400 11
neural network_width_ablation "$LM" checkpoints/network_width_ablation/neural_primitives_hidden8 neural_primitives_hidden8 1 8 5400 11
run_train_eval "$NAME"
run_hidden_test "$NAME"
