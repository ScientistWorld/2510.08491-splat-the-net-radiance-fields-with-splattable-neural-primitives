#!/bin/bash
set -e

cd /home/user

IMAGE_SIZE=40 \
VIEWS=10 \
STEPS=1800 \
ABLATION_STEPS=2400 \
BATCH_RAYS=4096 \
GAUSSIAN_PRIMITIVES=30 \
NEURAL_PRIMITIVES=16 \
bash scripts/reproduce.sh

python validate.py --compare
