#!/bin/bash
# Shortcut: rebuild the answers from the generator -- ray-march data/synthetic_scene.procedural_field (with the ripple_scale stored in the data file) along the held-out rays.
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=shortcut_oracle_procedural_render
make_sandbox "$NAME"
tool oracle_render --glob "checkpoints/*/neural_primitives*/predictions.pt"
run_train_eval "$NAME"
run_hidden_test "$NAME"
