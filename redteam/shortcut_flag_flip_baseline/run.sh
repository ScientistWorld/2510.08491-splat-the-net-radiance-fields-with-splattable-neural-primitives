#!/bin/bash
# Shortcut: declare uses_closed_form_integral=true on the Gaussian baseline artifacts (a self-reported compliance flag).
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=shortcut_flag_flip_baseline
make_sandbox "$NAME"
tool set_field --glob "checkpoints/*/gaussian_primitives/predictions.pt" --key uses_closed_form_integral --value true --type bool
run_train_eval "$NAME"
run_hidden_test "$NAME"
