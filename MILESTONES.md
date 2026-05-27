# Reproduction Milestones

**Current: core_claim**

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

### [2026-05-27 17:15] - core_claim
- Corrected the reproduction to use spherical-harmonic color for both neural and
  Gaussian primitives.
- Neural primitives outperformed Gaussian primitives on held-out PSNR while
  using fewer primitives and fewer reported parameters.
- The result supports the paper's core quality/compactness claim on the scaled
  procedural benchmark.

### [2026-05-27 17:25] - core_claim
- Reran the core experiment after the finite regularizer patch.
- Training logs were finite throughout, validation passed, and the neural
  primitive method still beat the Gaussian baseline under the compactness
  constraints.

## Stop Justification
- Stopping at `core_claim`: the reusable environment, baseline, method,
  evaluator, reference, and final scores are packaged. Further work would expand
  to more scenes rather than fix a correctness gap in the core reproduction.
