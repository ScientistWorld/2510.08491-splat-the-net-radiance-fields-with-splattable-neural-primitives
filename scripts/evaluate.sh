#!/bin/bash
# Reproduction report on the validation views -> scoring/scores.json.
#
# Usage:
#   bash scripts/evaluate.sh                                   # every checkpoints/**/predictions.pt
#   bash scripts/evaluate.sh [--no-budget] <experiment-dir>/<entry>/predictions.pt ...
#
# Self-contained in eval/ (never imports method/ or baseline/). The ranked
# scores are scoring/scores_train.json and scoring/scores_test.json
# (scripts/evaluate_train.sh, scripts/evaluate_test.sh).

set -e

cd "$(dirname "$0")/.."

mkdir -p scoring
python -m eval.evaluate_predictions --out scoring/scores.json "$@"
