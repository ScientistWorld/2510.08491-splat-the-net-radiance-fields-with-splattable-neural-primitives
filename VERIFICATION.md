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
- **Resolved critical**: the evaluator now computes `row_gradient_mse`; the
  canonical `scoring/scores.json` needed a container-side refresh so this metric
  was present in the actual scored outputs.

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
- Ran the CPU verification job `ba1a312b-614` successfully. The refreshed
  canonical, train, and test score files all include `row_gradient_mse`, and
  `python validate.py --compare` reports all checks passed.

## Final Judgment
The workspace is ready for gym use at `core_claim_plus`. The problem/evaluation
documentation is now method-agnostic, the evaluator reads submitted artifacts
without importing method code, train/test split artifacts are complete and
rewired correctly, and the scoring contract covers both reconstruction quality
and compactness/compliance constraints.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: synthetic procedural data only.
