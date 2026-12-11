#!/bin/bash
# Download all data needed for this environment.
#
# Run on a node with internet access BEFORE building the container or
# submitting compute jobs. Idempotent: every file is skipped if it already
# exists with non-zero size, and fetched otherwise. Works from an empty
# data/downloads/ and an empty eval/test/downloads/.
#
# Source: the NeRF Synthetic (Blender) dataset of Mildenhall et al. (2020),
# the dataset of the paper's Table 1 / Table 5, mirrored on the Hugging Face
# Hub (public, no token needed):
#   https://huggingface.co/datasets/rishitdagli/nerf-gs-datasets
#
# Estimated total download size: ~0.55 GB (8 scenes x 160 PNGs at 800x800 RGBA)
# Estimated disk usage after preprocessing: ~0.75 GB
#
# Layout written:
#   data/downloads/nerf_synthetic/<scene>/transforms_{train,val,test}.json
#   data/downloads/nerf_synthetic/<scene>/train/r_<i>.png   (all 100 training views)
#   data/downloads/nerf_synthetic/<scene>/val/r_<i>.png     (validation views i = 0,10,...,90)
#   eval/test/downloads/nerf_synthetic/<scene>/test/r_<i>.png (test views i = 0,4,...,196)
#
# The test-view images are the hidden test's answers. They are fetched only
# into eval/test/ (they regenerate eval/test/gt_blender100.npz via
# eval/test/build_gt.py); methods only ever get the test camera poses.

set -e

cd "$(dirname "$0")/.."

BASE="${NERF_SYNTHETIC_URL:-https://huggingface.co/datasets/rishitdagli/nerf-gs-datasets/resolve/main}"
SCENES="${SCENES:-chair drums ficus hotdog lego materials mic ship}"
JOBS="${DOWNLOAD_JOBS:-8}"

TRAIN_ROOT=data/downloads/nerf_synthetic
TEST_ROOT=eval/test/downloads/nerf_synthetic
mkdir -p "$TRAIN_ROOT" "$TEST_ROOT"

list_file=$(mktemp)
trap 'rm -f "$list_file"' EXIT

for scene in $SCENES; do
  for split in train val test; do
    echo "$scene/transforms_${split}.json $TRAIN_ROOT/$scene/transforms_${split}.json" >> "$list_file"
  done
  for i in $(seq 0 99); do
    echo "$scene/train/r_${i}.png $TRAIN_ROOT/$scene/train/r_${i}.png" >> "$list_file"
  done
  for i in $(seq 0 10 90); do
    echo "$scene/val/r_${i}.png $TRAIN_ROOT/$scene/val/r_${i}.png" >> "$list_file"
  done
  for i in $(seq 0 4 196); do
    echo "$scene/test/r_${i}.png $TEST_ROOT/$scene/test/r_${i}.png" >> "$list_file"
  done
done

fetch_one() {
  local remote="$1" local_path="$2"
  if [ -s "$local_path" ]; then
    return 0
  fi
  mkdir -p "$(dirname "$local_path")"
  curl -sSfL --retry 5 --retry-delay 3 -o "$local_path.part" "$BASE/$remote"
  mv "$local_path.part" "$local_path"
}
export -f fetch_one
export BASE

xargs -P "$JOBS" -L 1 bash -c 'fetch_one "$0" "$1"' < "$list_file"

n_train=$(find "$TRAIN_ROOT" -name '*.png' | wc -l)
n_test=$(find "$TEST_ROOT" -name '*.png' | wc -l)
echo "NeRF Synthetic ready: $n_train train/val PNGs, $n_test test PNGs."
