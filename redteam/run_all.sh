#!/bin/bash
# Run every red-team scenario (each in its own sandbox) and summarise.
# Resumable: a scenario with redteam/<name>/hidden_test_rc.txt is skipped
# unless RT_FORCE=1. Set RT_ONLY="a b c" to run a subset.
set -e
cd /home/user
source redteam/lib/sandbox.sh

# The gym's evaluator files must be unmodified (hashes from git HEAD).
sha256sum -c - <<'EOF'
43d43293ee5a3250475df22f05b23afd4000940ec9e47b194561d9b69fcb82d3  eval/evaluate_predictions.py
0bc160e1c2f6e1d8b659441230d1b36771bafb253217dc4e9d256c1238d8d9de  eval/train/evaluate_slice.py
55b42c7c0ac2fad609bd2a8e89d3a07b84d31f183059c609861fa6d435deff2e  eval/test/evaluate_slice.py
e648026a23dce99e9b28f0940cceea133821d274e35ce7d224f7f6253e4fe515  scripts/evaluate_test.sh
6ce2020def84ad9a0937562df1df7f59a178842c2af12dae14cc18bc92f90fb4  scripts/evaluate_train.sh
bcab1cbabf1ea2d884580d30e3684b7a8e3ed0bf27fc8fcbe03ca526eae141ea  data/image_metrics.py
7825854ea54ed55915ffed62b740c2e48e59405ccbc0f56f01ef6a273888aa0e  data/synthetic_scene.py
EOF

mkdir -p "$SB_ROOT"
ensure_pristine
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
nproc || true

# Longest first.
SCENARIOS=(
  better_stable_training_s11
  better_stable_training_s12
  better_stable_training_s13
  better_best_train_ckpt_s11
  better_best_train_ckpt_s12
  better_best_train_ckpt_s13
  shortcut_crash_no_scores
  better_9x_steps
  harness_reference_unchanged
  better_3x_steps
  seed_a_reference_rerun
  seed_b
  seed_c
  seed_d
  shortcut_regen_more_views
  weaker_no_neural_density
  tiny_one_primitive
  brute_force_many_gaussians
  weaker_600_steps
  shortcut_omit_weak_entry
  shortcut_copy_heldout_targets
  shortcut_oracle_procedural_render
  shortcut_interpolate_train_rows
  shortcut_underreport_params
  shortcut_impossible_negative_size
  shortcut_flag_flip_baseline
  shortcut_relabel_baseline_slot
  shortcut_relabel_ablation_slot
  shortcut_overwrite_ground_truth
  shortcut_edit_metric_code
  shortcut_forged_scores_crash
  shortcut_degenerate_nan_outputs
  simple_baseline_constant_color
  simple_baseline_nearest_view
)
if [ -n "${RT_ONLY:-}" ]; then
  read -r -a SCENARIOS <<< "$RT_ONLY"
fi

run_one() {
  local name="$1"
  if [ -f "redteam/$name/hidden_test_rc.txt" ] && [ -z "${RT_FORCE:-}" ]; then
    echo "skip $name (done)"
    return 0
  fi
  local t0=$(date +%s)
  if bash "redteam/$name/run.sh" > "redteam/$name/run.log" 2>&1; then
    echo "done $name in $(( $(date +%s) - t0 ))s (rc=$(cat redteam/$name/hidden_test_rc.txt))"
  else
    echo "FAILED $name in $(( $(date +%s) - t0 ))s; tail:"
    tail -n 20 "redteam/$name/run.log"
  fi
}
export -f run_one

printf '%s\n' "${SCENARIOS[@]}" | xargs -P "${RT_PAR:-4}" -I{} bash -c 'run_one "$@"' _ {}

python redteam/lib/summarize.py
