#!/bin/bash
# Check (simple baseline): every proposed-method entry predicts the mean training colour (3 parameters, 0 primitives, closed_form declared false).
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=simple_baseline_constant_color
make_sandbox "$NAME"
tool constant --glob "checkpoints/*/neural_primitives*/predictions.pt"
tool set_field --glob "checkpoints/*/neural_primitives*/predictions.pt" --key uses_closed_form_integral --value false --type bool
run_train_eval "$NAME"
run_hidden_test "$NAME"
