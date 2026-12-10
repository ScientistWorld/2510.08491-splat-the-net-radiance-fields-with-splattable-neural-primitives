#!/bin/bash
# Check (better variant): the reference method trained 9x longer (48,600 steps), same size.
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=better_9x_steps
make_sandbox "$NAME"
all_neural 48600 11
run_train_eval "$NAME"
run_hidden_test "$NAME"
