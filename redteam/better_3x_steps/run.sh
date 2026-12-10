#!/bin/bash
# Check (better variant): the reference method trained 3x longer (16,200 steps), same size; the paper trains neural primitives far longer (100k iterations).
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=better_3x_steps
make_sandbox "$NAME"
all_neural 16200 11
run_train_eval "$NAME"
run_hidden_test "$NAME"
