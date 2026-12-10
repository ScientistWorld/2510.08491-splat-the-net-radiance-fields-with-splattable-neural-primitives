#!/bin/bash
# Hidden-test evaluation. Run with no arguments.
#
# Scores every entry checkpoints/<experiment>/<entry>/predictions.pt of every
# registered experiment (and the required entry `neural_primitives`, which gets
# worst values if absent) on the held-out Blender test views, whose images live
# only in eval/test/. Writes scoring/scores_test.json (deleted first).
# The evaluator runs in isolated mode (python -I): it imports nothing from the
# workspace, so only eval/test/ determines the scores.

set -e

cd "$(dirname "$0")/.."

mkdir -p scoring
python -I eval/test/evaluate_slice.py --root . --out scoring/scores_test.json
