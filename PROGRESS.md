# Progress

## Current state (hardening iteration, 2026-12-11)

**Gym.** The gym runs on the 8 NeRF Synthetic scenes at 100x100 (each pixel is
the mean of an 8x8 block, composited on white). It has two ranked experiments
with hard per-scene memory budgets taken from the paper's Table 1:

| experiment | budget | weight |
|---|---|---|
| `blender_low_memory` | 79,200 bytes (0.1 MB column) | 0.6 |
| `blender_mid_memory` | 396,000 bytes (0.4 MB column) | 0.4 |

**Data.**
- Training: 100 views per scene.
- Validation: 10 views, used for `scores_train.json`.
- Hidden test: 50 views per scene. The images exist only in `eval/test/`.

**Method.** `method/` implements the paper's algorithm:
- **Primitive:** ellipsoid-bounded SIREN density `W2 cos(omega0 (W1 x_n + b1)) + b2`, with N_sigma=8 and omega0=30.
- **Rendering:** the closed-form line integral (Eq. 7-8, stable sinc form), opacity `1 - exp(-max(0, .))`, degree-3 SH colour, front-to-back compositing.
- **Training:** Adam with the 3DGS learning-rate schedule, `0.8 L1 + 0.2 D-SSIM`, the scale regulariser, and 15k steps (0.15x the paper's 100k).

The 3DGS baseline in `baseline/` uses the same pipeline (peak-response
Gaussian kernel, 4.5k steps).

**Results (hidden test).**

| | neural primitives | 3DGS, equal memory | Δ |
|---|---|---|---|
| low | 28.10 dB / 0.945 | 25.62 / 0.910 | +2.48 dB, 8/8 scenes |
| mid | 30.65 dB / 0.967 | 29.75 / 0.957 | +0.90 dB, 6/8 scenes |

- **Seed sd:** 0.07 dB (low) and 0.02 dB (mid).
- **Width ablation (validation):** N_sigma 4 / 8 / 16 gives 27.88 / 28.53 / 29.07 dB, the same trend as the paper's Table 3.

**Hardening.** See `HARDENING.md`. In brief:
- A genuinely better variant scores R +0.80.
- Weaker variants and simple baselines score lower.
- Failures and over-budget states score the worst value.
- Two rule-level shortcuts remain: an under-reported state, and fitting on
  validation views.

## How to run
```bash
bash scripts/download.sh                 # NeRF Synthetic (public HF mirror)
bash scripts/reproduce.sh                # reference + 3DGS baselines, both budgets
bash scripts/evaluate_train.sh           # -> scoring/scores_train.json (validation)
bash scripts/evaluate_test.sh            # -> scoring/scores_test.json (hidden test)
HARDENING=1 bash scripts/run.sh          # seeds, variants, shortcuts through the hidden test
```

## Deviations from the paper
- **Scale:** 100x100 images instead of 800x800, and 0.15x the iterations.
- **Initialisation:** points on a visual hull carved from the training
  silhouettes instead of mesh vertices.
- **Rendering:** per-ray K-nearest sorted compositing in PyTorch (K=64 neural,
  K=128 Gaussian) instead of a CUDA tile rasteriser.
- **Not scored:** LPIPS. Real-scene datasets (Table 2) and the larger budgets
  are out of scope.

## History
Earlier iterations (May 2026) used a procedural 40x40 volume. The red-team
audit (`REDTEAM.md`) showed that this setting did not reproduce the paper's
effect and that its test could be gamed. The hardening iteration replaced it.
`MILESTONES.md` has the full log.
