#!/bin/bash
# Train-side evaluation (validation views, whose images are public). Run with no arguments.
#
# Same interface and rules as scripts/evaluate_test.sh: scores every entry
# checkpoints/<experiment>/<entry>/predictions.pt (required entry
# `neural_primitives`) and writes scoring/scores_train.json (deleted first).

set -e

cd "$(dirname "$0")/.."

mkdir -p scoring
python -I eval/train/evaluate_slice.py --root . --out scoring/scores_train.json
