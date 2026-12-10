#!/bin/bash
# Check: reference protocol, third seed (Gaussian 15, neural 13).
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=seed_c
make_sandbox "$NAME"
all_gaussian 1800 15
all_neural 5400 13
run_train_eval "$NAME"
run_hidden_test "$NAME"
