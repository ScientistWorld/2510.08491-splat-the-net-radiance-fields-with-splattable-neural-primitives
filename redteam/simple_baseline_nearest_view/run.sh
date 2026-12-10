#!/bin/bash
# Check (simple baseline): every proposed-method entry copies the nearest training camera's image (0 parameters, closed_form declared false).
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=simple_baseline_nearest_view
make_sandbox "$NAME"
tool nearest_view --glob "checkpoints/*/neural_primitives*/predictions.pt"
run_train_eval "$NAME"
run_hidden_test "$NAME"
