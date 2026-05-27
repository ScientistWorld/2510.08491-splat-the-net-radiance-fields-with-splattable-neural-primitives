# Train/Test Evaluation Design Notes

## What I Checked

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` for copy-paste errors. The train script invokes `eval.train.evaluate_slice` and writes `scoring/scores_train.json`; the test script invokes `eval.test.evaluate_slice` and writes `scoring/scores_test.json`.
- Checked that both scripts enumerate `checkpoints/**/predictions.pt` or accept explicit artifact paths, rather than hardcoding a method name.
- Grepped for train/test cross-imports. The slice modules are independent copies and do not import from each other.
- Checked `scoring/reference.json` for paper-agreement metric names and formulas. The active metrics measure reconstruction quality, representation constraints, and closed-form integration, not closeness to published values.
- Confirmed that `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran static validation only: `bash -n` on both split scripts and JSON parsing for `scoring/reference.json`.

## What I Changed

- Replaced the previous random half split with a deterministic row-stratified split over the held-out rendered views:
  - `eval/train/` scores even image rows.
  - `eval/test/` scores odd image rows.
- Added `row_gradient_mse` to both split evaluators. It measures horizontal color-gradient error on the same row parity as the slice, so agents must preserve local detail instead of only optimizing aggregate color PSNR/MSE.
- Added `row_gradient_mse` to every existing experiment in `scoring/reference.json`.
- Added the required `description` field to every active metric entry in `scoring/reference.json`.

## Problems Fixed

- Fixed weak anti-shortcut coverage from a pure random split. A method that memorizes or specializes to the visible train rows should now show a clearer train/test gap.
- Fixed missing metric metadata in `scoring/reference.json`; active metrics now include `higher_is_better`, `coefficient`, and `description`.
- Strengthened metric triangulation by adding a detail-preservation error alongside PSNR/MSE and compactness constraints.

## Runtime Concerns For The Next Iteration

- `row_gradient_mse` assumes each prediction artifact contains the full held-out view set in the same flattened order as `data["rgb"][test_mask]`. That matches the current method and baseline writers, but the runner should verify it against any future alternative method artifact.
- The train/test split is still within the paper reproduction's held-out views, not a new scene or time-shifted distribution. It detects row-level metric gaming but may not catch a method overfit to the synthetic scene family.
- `scripts/evaluate.sh` is the legacy full-score entry point and was left untouched by this design-only pass. The split validation should use `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`.
- The new detail metric may be correlated with MSE on very smooth scenes. It should be most useful on `synthetic_high_frequency`; the runner should watch for saturation or near-zero train/test gaps there.

## Real-Run Validation

- Ran `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` in job `1583ad5c-6e1` with `gpus: 0`; both exited successfully.
- The final score files contain all three reference experiments, six experiment/method entries per split, and 34 non-null metric values per split.
- Train and test source metadata now match exactly after canonicalizing duplicate checkpoint artifacts in the train evaluator.
- PSNR train/test gaps are modest, with the largest absolute gap about 0.45 dB on the network-width ablation. The row-gradient metric changes by roughly 0.91x to 1.11x across slices, so it is not byte-identical or saturated.
- The proposed neural-primitives entries remain ahead on PSNR in the two synthetic scene comparisons while preserving the representation-size and closed-form-integration constraint metrics.
