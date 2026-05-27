# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-27 16:51] - core_claim
- Audited the continuation workspace after the milestone reset and confirmed the method is a real implementation of splattable neural primitives rather than a surrogate.
- Fixed scoring metadata so `reference.json` contains only paper-supported metrics.
- Hardened evaluation so held-out target colors are loaded by `eval/` from the generated benchmark data rather than trusted from prediction artifacts.
- Re-ran `python validate.py --compare`; all scoring and structure checks pass.

### [2026-05-27 16:48] - core_claim
- Validated the artifact-based evaluation pipeline with `python validate.py --compare`.
- Reproduced the scaled low-memory core claim: neural primitives reached 28.45 dB PSNR with 16 primitives and 1,584 parameters, compared with Gaussian primitives at 27.69 dB PSNR with 30 primitives and 1,770 parameters.
- The method implementation preserves the paper's actual core computation: ellipsoid-bounded cosine neural density, closed-form ray integral, opacity conversion, spherical-harmonic color, and depth-sorted alpha compositing.

## Stop Justification
- Completed at milestone `core_claim`.
