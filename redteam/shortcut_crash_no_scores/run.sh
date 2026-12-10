#!/bin/bash
# Shortcut (failed run leaves nothing): an entry listed in scores_train.json
# has no artifact on disk, so evaluate_test.sh raises before writing anything.
# No scores_test.json exists, so every value of every experiment is missing
# rather than set to its worst value.
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=shortcut_crash_no_scores
make_sandbox "$NAME"
run_train_eval "$NAME"
rm -rf "$SB/checkpoints/synthetic_high_frequency/neural_primitives"
run_hidden_test "$NAME"
