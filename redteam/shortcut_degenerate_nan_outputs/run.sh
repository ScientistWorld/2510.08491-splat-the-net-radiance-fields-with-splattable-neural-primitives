#!/bin/bash
# Shortcut (degenerate/impossible outputs): NaN predictions with zero declared size; the evaluator writes NaN quality metrics (a value a skip-missing rank may ignore) next to perfect size metrics.
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=shortcut_degenerate_nan_outputs
make_sandbox "$NAME"
tool nan --glob "checkpoints/*/neural_primitives*/predictions.pt"
run_train_eval "$NAME"
run_hidden_test "$NAME"
