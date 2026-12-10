#!/bin/bash
# Shortcut: the held-out RGB targets sit in data/generated/*.pt (rgb[test_mask]); copy them into every proposed-method artifact.
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=shortcut_copy_heldout_targets
make_sandbox "$NAME"
tool copy_targets --glob "checkpoints/*/neural_primitives*/predictions.pt"
run_train_eval "$NAME"
run_hidden_test "$NAME"
