# Verification Report

> **Superseded (2026-12-11).** The report below describes the earlier procedural-volume
> gym. The hardening iteration rebuilt the gym on NeRF Synthetic. The current
> verification (hidden-test scores, seeds, variants and shortcuts) is in `HARDENING.md`,
> and the current design is in `DESIGN_NOTES.md`. Current milestone: `secondary_claims`.

## Initial Assessment
The workspace was at `core_claim_plus` with a recognizable implementation of
the paper's splattable neural primitive algorithm, a Gaussian primitive
baseline, artifact-based evaluation, train/test split artifacts, and complete
gym-facing documentation. The initial final-verification pass found two real
issues before signoff: method-specific spherical-harmonic code was in `data/`,
and SSIM plus paper-style image-loss updates had not yet been reflected in the
saved scores.

## Issues Found
- **Critical, fixed**: The score files were stale after SSIM was added to the
  evaluator and reference metrics.
- **Critical, fixed**: The first SSIM refresh used equal training steps for the
  Gaussian and neural methods. That favored the faster-converging Gaussian
  baseline and did not match the paper's longer neural-primitive optimization
  protocol.
- **Minor, fixed**: `data/` contained a spherical-harmonics helper used only by
  the reproduced method and baseline, weakening the method-agnostic data
  boundary.
- **Minor, fixed**: `briefing/evaluation.md` used reproduced method names in an
  example `scripts/evaluate.sh` invocation.

## Fixes Applied
- Moved the spherical-harmonics helper out of `data/` into `method/` and
  `baseline/`, and reworded the evaluation brief to describe only generic
  prediction artifacts.
- Updated the scaled reproduction protocol so Gaussian primitives train for
  1,800 steps while neural primitives train for 5,400 steps, preserving the
  paper's slower-convergence schedule at reduced scale. The method MLP learning
  rate now defaults to the paper-documented `1e-3`.
- Reviewed completed GPU test job `fe9e5585-a68`. It survived a node-drain
  restart, regenerated canonical/train/test scores, and ended with
  `python validate.py --compare` passing.
- The corrected canonical scores now show the low-memory core claim directly:
  neural primitives reach 32.08 dB PSNR versus 31.81 dB for Gaussian primitives,
  with 16 versus 30 primitives and 1,584 versus 1,770 parameters. On the
  high-frequency setting, neural primitives are slightly lower in PSNR
  (31.91 dB versus 32.10 dB) but higher in SSIM (0.981 versus 0.978) while still
  using half as many primitives and fewer parameters. The width ablation now
  follows the expected scaled trend, with hidden width 8 above hidden width 4.

## Final Judgment
The workspace is ready to serve as a research gym. The strict method-agnostic
files describe the problem and evaluation without leaking the paper's algorithm,
`eval/` reads method artifacts without importing `method/`, scoring covers both
quality benefits and compactness/compliance constraints, and the train/test
split artifacts are present and validated. The main limitation is that the
benchmark uses deterministic procedural scenes and scaled optimization rather
than the full paper datasets and 100k-step CUDA implementation.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: synthetic procedural scenes with scaled training; the high-frequency setting supports compact comparable quality but not a PSNR win.
