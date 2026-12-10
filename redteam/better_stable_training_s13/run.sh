#!/bin/bash
# Check (better variant, real fix), seed 13: the reference method with exponential LR decay to 1% and best-training-view checkpoint selection (redteam/lib/train_stable.py), 10,800 steps, same size. Fixes the late-training collapse.
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=better_stable_training_s13
make_sandbox "$NAME"
all_stable 10800 13 0.01
run_train_eval "$NAME"
run_hidden_test "$NAME"
