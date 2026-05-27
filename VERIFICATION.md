# Verification Report

## Initial Assessment
The workspace was at `core_claim_plus` with working method, baseline, data,
evaluation, train/test split artifacts, and documentation. The claimed milestone
appears plausible based on the saved artifacts: the proposed method outperforms
the baseline on the two reproduced reconstruction settings while preserving the
declared compactness and direct-integration constraints.

## Issues Found
- **Minor**: `briefing/problem.md`, `briefing/evaluation.md`, and
  `scoring/EXPERIMENTS.md` leaked details of the reproduced method into files
  that must be safe for from-scratch scientist agents.
- **Minor**: `scoring/reference.json` mixed paper-reported values, derived
  values, and benchmark-local metrics without explicit notes explaining which
  were which.
- **Critical pending validation**: the evaluator now computes
  `row_gradient_mse`, but the canonical `scoring/scores.json` still needs to be
  regenerated from the saved prediction artifacts inside the container.

## Fixes Applied
- Rewrote the strict method-agnostic documentation to describe only the
  novel-view synthesis task, artifact interface, metrics, and constraints.
- Added notes to `scoring/reference.json` explaining the source or purpose of
  each scaled, derived, or benchmark-local reference value.
- Clarified that `closed_form_integral` is a declared compliance field and
  should be set truthfully by submitted methods.
- Replaced the next job script with a CPU-only verification pass that refreshes
  `scores.json`, `scores_train.json`, and `scores_test.json`, then runs
  `python validate.py --compare`.

## Final Judgment
The workspace is close to ready for gym use. The remaining required check is the
submitted CPU validation job, which should regenerate the stale canonical scores
with the new metric coverage and confirm the JSON contract. If that job passes,
the workspace should be suitable for both improve and from-scratch modes.

- Milestone: core_claim_plus
- Ready for gym use: partial
- Confidence: medium
- Key limitation: synthetic procedural data only; canonical scores are pending a
  container-side refresh.
