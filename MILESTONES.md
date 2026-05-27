# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-27 16:48] - core_claim
- Validated the artifact-based evaluation pipeline with `python validate.py --compare`.
- Reproduced the scaled low-memory core claim: neural primitives reached 28.45 dB PSNR with 16 primitives and 1,584 parameters, compared with Gaussian primitives at 27.69 dB PSNR with 30 primitives and 1,770 parameters.
- The method implementation preserves the paper's actual core computation: ellipsoid-bounded cosine neural density, closed-form ray integral, opacity conversion, spherical-harmonic color, and depth-sorted alpha compositing.

## Stop Justification
- Completed at milestone `core_claim`.
