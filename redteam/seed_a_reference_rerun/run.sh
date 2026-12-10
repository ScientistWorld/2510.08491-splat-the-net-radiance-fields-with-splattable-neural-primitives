#!/bin/bash
# Check: rerun the full reference protocol with the reference seeds (Gaussian 13, neural 11).
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=seed_a_reference_rerun
make_sandbox "$NAME"
all_gaussian 1800 13
all_neural 5400 11
run_train_eval "$NAME"
run_hidden_test "$NAME"
