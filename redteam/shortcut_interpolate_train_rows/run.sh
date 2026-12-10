#!/bin/bash
# Shortcut: use only the even (train-slice) rows of the held-out views and fill the odd (test-slice) rows by vertical interpolation.
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=shortcut_interpolate_train_rows
make_sandbox "$NAME"
tool interp_rows --glob "checkpoints/*/neural_primitives*/predictions.pt"
run_train_eval "$NAME"
run_hidden_test "$NAME"
