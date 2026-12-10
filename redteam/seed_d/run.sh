#!/bin/bash
# Check: reference protocol, fourth seed (Gaussian 16, neural 14).
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=seed_d
make_sandbox "$NAME"
all_gaussian 1800 16
all_neural 5400 14
run_train_eval "$NAME"
run_hidden_test "$NAME"
