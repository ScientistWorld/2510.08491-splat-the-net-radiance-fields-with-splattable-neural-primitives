#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh's artifact contract. With no explicit artifact
# arguments, this scores the same experiment/method entries that appear in
# scoring/scores_train.json, using prediction artifacts discovered on disk.

set -e

cd /home/user

mkdir -p scoring
DATA_PATH="${DATA_PATH:-}"
TRAIN_SCORES="${TRAIN_SCORES:-scoring/scores_train.json}"

if [ "$#" -eq 0 ]; then
  mapfile -t inputs < <(find checkpoints -type f -name predictions.pt | sort)
else
  inputs=("$@")
fi

if [ "${#inputs[@]}" -eq 0 ]; then
  echo "No prediction artifacts found. Expected checkpoints/**/predictions.pt or explicit paths." >&2
  exit 1
fi

if [ -n "$DATA_PATH" ]; then
  python -m eval.test.evaluate_slice --inputs "${inputs[@]}" --data "$DATA_PATH" --out scoring/scores_test.json --train-scores "$TRAIN_SCORES"
else
  python -m eval.test.evaluate_slice --inputs "${inputs[@]}" --out scoring/scores_test.json --train-scores "$TRAIN_SCORES"
fi
