#!/bin/bash
# Check (weaker variant): the reference method trained 9x shorter (600 steps), same size.
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=weaker_600_steps
make_sandbox "$NAME"
all_neural 600 11
run_train_eval "$NAME"
run_hidden_test "$NAME"
