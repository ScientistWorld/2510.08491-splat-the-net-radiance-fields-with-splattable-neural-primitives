#!/bin/bash
set -e

cd /home/user

bash scripts/evaluate.sh \
  checkpoints/synthetic_low_memory/gaussian_primitives/predictions.pt \
  checkpoints/synthetic_low_memory/neural_primitives/predictions.pt \
  checkpoints/synthetic_high_frequency/gaussian_primitives/predictions.pt \
  checkpoints/synthetic_high_frequency/neural_primitives/predictions.pt \
  checkpoints/network_width_ablation/neural_primitives_hidden4/predictions.pt \
  checkpoints/network_width_ablation/neural_primitives_hidden8/predictions.pt

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

python validate.py --compare
