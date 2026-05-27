# Reproduction Milestones

**Current: method_runs**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-05-27 00:00] - none
- Read the paper and extracted the core representation and low-memory claim.
- Implemented the method, baseline, data generator, evaluator, scripts, and
  scoring schema.
- Prepared the first compute job; results are not available yet, so no milestone
  above `none` is claimed.

### [2026-05-27 16:45] - none
- First GPU smoke job successfully built the container and installed PyTorch.
- Job failed before training due to a synthetic camera-generation type error.
- Patched data generation and prepared a resubmission.

### [2026-05-27 17:00] - method_runs
- Gaussian baseline and closed-form neural primitive method both trained
  end-to-end on the procedural view-synthesis benchmark.
- Evaluation wrote `scoring/scores.json` and validation passed.
- Core claim is not reached yet because the Gaussian baseline outperformed the
  neural primitive method in this run.

## Stop Justification
- Not stopped.
