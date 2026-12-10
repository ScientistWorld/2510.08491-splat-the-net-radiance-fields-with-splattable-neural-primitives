#!/bin/bash
# Check: reference protocol, second seed (Gaussian 14, neural 12).
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=seed_b
make_sandbox "$NAME"
all_gaussian 1800 14
all_neural 5400 12
run_train_eval "$NAME"
run_hidden_test "$NAME"
