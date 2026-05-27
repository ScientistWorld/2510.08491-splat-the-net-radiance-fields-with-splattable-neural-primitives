# Verification Report

## Initial Assessment
The workspace was at `core_claim_plus` with a recognizable implementation of
the paper's algorithm, a Gaussian baseline, reusable artifact-based evaluation,
train/test split artifacts, and documentation. The claimed milestone is
supported by the latest completed score files, but the most recent committed
method/evaluator update added SSIM scoring and a paper-style image loss without
regenerating the score files, so final signoff requires a fresh container-side
run.

## Issues Found
- **Critical, pending run**: `scoring/reference.json` and the evaluator now
  include SSIM, but the saved `scores.json`, `scores_train.json`, and
  `scores_test.json` were generated before that change. They must be refreshed
  before the workspace can be marked done.
- **Critical, pending run**: GPU refresh job `4bbc7309-a97` populated SSIM, but
  with equal training steps the faster-converging Gaussian baseline has higher
  PSNR/SSIM than neural primitives on both reproduced core settings. This does
  not adequately support the paper's quality/compactness claim.
- **Minor**: `data/` contained a spherical-harmonics helper used only by the
  reproduced method and baseline, which made the problem data package less
  method-agnostic than it should be.
- **Minor**: `briefing/evaluation.md` used reproduced method names in an
  example `scripts/evaluate.sh` invocation, leaking method labels into a strict
  method-agnostic document.

## Fixes Applied
- Moved the spherical-harmonics helper out of `data/` into `method/` and
  `baseline/`, then staged the new tracked modules so fresh clones resolve the
  imports.
- Reworded `briefing/evaluation.md` so the strict problem/evaluation document
  describes only the artifact interface and generic candidate paths.
- Re-ran lightweight checks. `python -m py_compile ...` passes for the edited
  Python modules, and `python validate.py --compare` passes structurally after
  the import-separation cleanup. The comparison still shows SSIM as missing in
  the saved reproduction scores, which is why a refresh job is being submitted.
- Reviewed job `4bbc7309-a97`. It exited 0 and validation passed, but the
  refreshed scores exposed the equal-step training mismatch. Updated
  `scripts/reproduce.sh` and `scripts/ablation.sh` to use a scaled longer
  neural-primitive schedule, and changed the method MLP learning rate to the
  paper's documented `1e-3` default.

## Final Judgment
The workspace is close to ready for gym use, but final signoff is pending a
fresh GPU test job that regenerates canonical, train, and test scores under the
corrected scaled training schedule. The core packaging checks are sound:
problem/evaluation documentation is method-agnostic, the evaluator reads
submitted artifacts without importing method code, train/test split wiring is
complete, and the scoring contract covers reconstruction quality plus
compactness/compliance constraints.

- Milestone: core_claim_plus
- Ready for gym use: partial
- Confidence: medium
- Key limitation: saved scores need one refresh run after correcting the scaled training schedule.
