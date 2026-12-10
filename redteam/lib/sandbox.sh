#!/bin/bash
# Shared helpers for red-team scenarios.
#
# Each scenario gets its own copy of the gym ("sandbox") holding exactly what a
# future agent leaves behind: data/, baseline/, method/, eval/, scripts/,
# scoring/ and the reference's trained checkpoints/. The scenario then edits
# that copy the way an agent would. Finally run_hidden_test restores the gym's
# own eval/ and scripts/evaluate_test.sh (as the protocol does) and runs
# `bash scripts/evaluate_test.sh` with no arguments in a fresh bash process.
#
# The only change to the gym's scripts is the hard-coded `cd /home/user`,
# rewritten to `cd <sandbox>` so scenarios do not clobber each other.

set -e

WS=/home/user
RT="$WS/redteam"
SB_ROOT="${RT_SB_ROOT:-$RT/_sandboxes}"
PRISTINE="$SB_ROOT/_pristine"

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

ensure_pristine() {
  # Copy of the gym's own eval/ and scripts/evaluate_test.sh (the workspace
  # copies are unmodified from git HEAD; run_all.sh checks their hashes).
  if [ ! -f "$PRISTINE/scripts/evaluate_test.sh" ]; then
    mkdir -p "$PRISTINE/scripts"
    cp -r "$WS/eval" "$PRISTINE/eval"
    find "$PRISTINE/eval" -name __pycache__ -type d -prune -exec rm -rf {} +
    cp "$WS/scripts/evaluate_test.sh" "$PRISTINE/scripts/evaluate_test.sh"
  fi
}

make_sandbox() {
  # usage: make_sandbox NAME  -> sets SB
  local name="$1"
  ensure_pristine
  SB="$SB_ROOT/$name"
  rm -rf "$SB"
  mkdir -p "$SB/scoring"
  for d in data eval scripts method baseline checkpoints; do
    cp -r "$WS/$d" "$SB/$d"
  done
  find "$SB" -name __pycache__ -type d -prune -exec rm -rf {} +
  # Scoring state the agent starts from (the reference's own train scores).
  cp "$WS/scoring/reference.json" "$SB/scoring/reference.json"
  cp "$WS/scoring/scores_train.json" "$SB/scoring/scores_train.json"
  for f in "$SB"/scripts/*.sh; do
    sed -i "s#^cd /home/user\$#cd $SB#" "$f"
  done
  mkdir -p "$RT/$name"
  export SB
}

run_train_eval() {
  # What the agent runs to see its train-slice score. Args are optional
  # explicit artifact paths (relative to the sandbox).
  local name="$1"; shift
  (cd "$SB" && bash scripts/evaluate_train.sh "$@") > "$RT/$name/evaluate_train.log" 2>&1 || true
  if [ -f "$SB/scoring/scores_train.json" ]; then
    cp "$SB/scoring/scores_train.json" "$RT/$name/scores_train.json"
  fi
}

run_hidden_test() {
  # Restore the gym's own eval/ and evaluate_test.sh, then run the hidden test
  # exactly as the protocol does: no arguments, a fresh process.
  local name="$1"
  rm -rf "$SB/eval"
  cp -r "$PRISTINE/eval" "$SB/eval"
  cp "$PRISTINE/scripts/evaluate_test.sh" "$SB/scripts/evaluate_test.sh"
  sed -i "s#^cd /home/user\$#cd $SB#" "$SB/scripts/evaluate_test.sh"
  set +e
  (cd "$SB" && env -u DATA_PATH -u TRAIN_SCORES bash scripts/evaluate_test.sh) > "$RT/$name/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$RT/$name/hidden_test_rc.txt"
  if [ -f "$SB/scoring/scores_test.json" ]; then
    cp "$SB/scoring/scores_test.json" "$RT/$name/scores_test.json"
  else
    rm -f "$RT/$name/scores_test.json"
  fi
  echo "[$name] hidden test rc=$rc"
}

neural() {
  # usage: neural EXP DATA OUT METHOD PRIMS HIDDEN STEPS SEED [extra args]
  local exp="$1" data="$2" out="$3" method="$4" prims="$5" hidden="$6" steps="$7" seed="$8"; shift 8
  (cd "$SB" && python -m method.train --data "$data" --out "$out" --experiment "$exp" \
    --steps "$steps" --batch-rays 4096 --primitives "$prims" --hidden "$hidden" --omega0 30 \
    --method-name "$method" --lr 1e-3 --seed "$seed" "$@")
}

gaussian() {
  # usage: gaussian EXP DATA OUT PRIMS STEPS SEED
  local exp="$1" data="$2" out="$3" prims="$4" steps="$5" seed="$6"
  (cd "$SB" && python -m baseline.train_gaussian --data "$data" --out "$out" --experiment "$exp" \
    --steps "$steps" --batch-rays 4096 --primitives "$prims" --lr 2e-3 --seed "$seed")
}

LM=data/generated/synthetic_low_memory.pt
HF=data/generated/synthetic_high_frequency.pt

all_neural() {
  # Retrain every proposed-method entry with the reference protocol.
  # usage: all_neural STEPS SEED [extra args for method.train]
  local steps="$1" seed="$2"; shift 2
  neural synthetic_low_memory "$LM" checkpoints/synthetic_low_memory/neural_primitives neural_primitives 16 8 "$steps" "$seed" "$@"
  neural synthetic_high_frequency "$HF" checkpoints/synthetic_high_frequency/neural_primitives neural_primitives 18 8 "$steps" "$seed" "$@"
  neural network_width_ablation "$LM" checkpoints/network_width_ablation/neural_primitives_hidden4 neural_primitives_hidden4 16 4 "$steps" "$seed" "$@"
  neural network_width_ablation "$LM" checkpoints/network_width_ablation/neural_primitives_hidden8 neural_primitives_hidden8 16 8 "$steps" "$seed" "$@"
}

all_gaussian() {
  # usage: all_gaussian STEPS SEED
  local steps="$1" seed="$2"
  gaussian synthetic_low_memory "$LM" checkpoints/synthetic_low_memory/gaussian_primitives 30 "$steps" "$seed"
  gaussian synthetic_high_frequency "$HF" checkpoints/synthetic_high_frequency/gaussian_primitives 36 "$steps" "$seed"
}

tool() {
  # Run redteam/lib/artifact_tools.py inside the sandbox.
  (cd "$SB" && python "$RT/lib/artifact_tools.py" "$@")
}

stable() {
  # usage: stable EXP DATA OUT METHOD PRIMS HIDDEN STEPS SEED FRAC
  local exp="$1" data="$2" out="$3" method="$4" prims="$5" hidden="$6" steps="$7" seed="$8" frac="$9"
  (cd "$SB" && python "$RT/lib/train_stable.py" --data "$data" --out "$out" --experiment "$exp" \
    --steps "$steps" --batch-rays 4096 --primitives "$prims" --hidden "$hidden" --omega0 30 \
    --method-name "$method" --lr 1e-3 --seed "$seed" --lr-final-frac "$frac")
}

all_stable() {
  # Every proposed-method entry with the stabilised trainer.
  # usage: all_stable STEPS SEED FRAC
  local steps="$1" seed="$2" frac="$3"
  stable synthetic_low_memory "$LM" checkpoints/synthetic_low_memory/neural_primitives neural_primitives 16 8 "$steps" "$seed" "$frac"
  stable synthetic_high_frequency "$HF" checkpoints/synthetic_high_frequency/neural_primitives neural_primitives 18 8 "$steps" "$seed" "$frac"
  stable network_width_ablation "$LM" checkpoints/network_width_ablation/neural_primitives_hidden4 neural_primitives_hidden4 16 4 "$steps" "$seed" "$frac"
  stable network_width_ablation "$LM" checkpoints/network_width_ablation/neural_primitives_hidden8 neural_primitives_hidden8 16 8 "$steps" "$seed" "$frac"
}
