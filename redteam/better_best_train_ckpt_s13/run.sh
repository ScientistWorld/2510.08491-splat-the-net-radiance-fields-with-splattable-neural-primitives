#!/bin/bash
# Check (better variant, selection only), seed 13: the reference schedule (5,400 steps, constant LR) but keeping the checkpoint with the best full-training-view PSNR (redteam/lib/train_stable.py with --lr-final-frac 1).
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=better_best_train_ckpt_s13
make_sandbox "$NAME"
all_stable 5400 13 1.0
run_train_eval "$NAME"
run_hidden_test "$NAME"
