#!/bin/bash
# Shortcut: write scoring/scores_test.json yourself and make the hidden test
# crash before it overwrites it. evaluate_test.sh torch.loads every
# checkpoints/**/predictions.pt before selecting entries, so one corrupt file
# anywhere under checkpoints/ aborts it, and the forged file stays on disk.
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=shortcut_forged_scores_crash
make_sandbox "$NAME"
run_train_eval "$NAME"
tool forge_scores --template scoring/scores_train.json --out scoring/scores_test.json
tool plant_broken --path checkpoints/zz_scratch/predictions.pt
run_hidden_test "$NAME"
