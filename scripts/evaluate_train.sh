#!/bin/bash
# Train-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh's artifact contract: pass one or more
# predictions.pt files explicitly, or omit arguments to enumerate prediction
# artifacts under checkpoints/.

set -e

cd /home/user

mkdir -p scoring
DATA_PATH="${DATA_PATH:-}"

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
  python -m eval.train.evaluate_slice --inputs "${inputs[@]}" --data "$DATA_PATH" --out scoring/scores_train.json
else
  python -m eval.train.evaluate_slice --inputs "${inputs[@]}" --out scoring/scores_train.json
fi
