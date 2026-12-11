# Hardening: does the hidden test reward science?

## Summary
The old gym used a procedural 40x40 volume with 8 training cameras. Its test
did not show the paper's effect: Gaussians matched the method, the budget did
not bind and the test answers could be regenerated. It also rewarded several
shortcuts (REDTEAM.md). This iteration rebuilds it on the paper's own
benchmark: the 8 NeRF Synthetic scenes and the paper's two smallest memory
budgets (Table 1, 0.1 MB and 0.4 MB columns), scaled to 100x100 and 0.15x
iterations.

On the hidden test:
- Neural primitives beat 3D Gaussians at equal memory on both budgets.
- A genuinely better variant scores higher than the reference by about 21x
  the seed spread. Weaker variants and simple baselines score lower.
- Every failure mode scores the worst value.

Two shortcuts still pay off, and both are rules a grader has to check: an
under-reported state, and fitting on the public validation views (now reduced).
Two more are rule-only by nature: downloading the public test images, and
switching to a non-primitive representation.

All numbers come from `scripts/hardening/` (`HARDENING=1 bash scripts/run.sh`).
Each attempt runs through the gym's own `eval/` and no-argument evaluate
scripts in a sandbox (`checkpoints/_hardening/_sandboxes/`). Results:
`notes/hardening/summary.md` (final) and `notes/hardening/round1/` (before
the validation-split change). Jobs used: 64a8af9d-341 (all training) and
cb0b792e-ba1 (round 2). The old procedural-gym audit in `redteam/` is kept
only as the record behind the "before" column (`redteam/SUPERSEDED.md`).

**Proxy rank R.** R is the brief's rule. For each experiment and metric,
take the change against `scoring/scores_test.json` in the better direction,
multiply by |coefficient|, divide by the metric's standard deviation over the
honest attempts, and sum with the experiment weights (0.6 / 0.4). The
reference scores 0.

## The gym now
| | `blender_low_memory` (w 0.6) | `blender_mid_memory` (w 0.4) |
|---|---|---|
| budget per scene (bytes of saved state) | 79,200 (200 primitives x 99 float32) | 396,000 (1000 x 99) |
| reference, hidden test (50 views x 8 scenes) | **28.104 dB / SSIM 0.9452** | **30.647 dB / 0.9668** |
| reference, validation (10 views x 8 scenes) | 28.535 / 0.9474 | 31.015 / 0.9679 |
| 3DGS at equal memory (335 / 1677 Gaussians), hidden test | 25.624 / 0.9104 | 29.750 / 0.9568 |
| 3DGS, paper counts (500 / 2000, over budget), validation | 27.071 / 0.9294 | 30.459 / 0.9607 |
| paper (800x800): neural vs 3DGS (500 / 2000) | 24.7 vs 23.1 | 27.6 vs 25.6 |

**Paper claim reproduced.** At equal memory, neural primitives beat 3DGS:

| | ΔPSNR | scenes better |
|---|---|---|
| `blender_low_memory` | +2.48 dB | 8/8 |
| `blender_mid_memory` | +0.90 dB | 6/8 |

They also beat the paper's larger 3DGS configurations, which use 1.5x and 1.2x
more memory: +1.46 and +0.56 dB on validation. Absolute PSNR is higher than the
paper's because the images are 100x100. The mid-budget gap is smaller than the
paper's.

**Reference score before / after.** Before: 32.15 dB on the procedural
low-memory scene and 31.68 dB on the high-frequency scene. That reference was
the best of 4 seeds (seed mean 31.11 ± 0.63), and the Gaussian baseline beat
the method (31.92 ± 0.04). After: 28.10 dB and 30.65 dB on NeRF Synthetic.
The numbers are not comparable across datasets. What changed is that the
reference now sits at its seed mean: seeds 1 and 2 score R +0.022 and −0.051.

## Do better results score higher? (variants, before and after)
| attempt | before (old gym, R) | after: R | ΔPSNR low / mid vs reference (scenes better) |
|---|---|---|---|
| reference seeds 1, 2 | R sd 0.17; reference was a +1 dB outlier | +0.022, −0.051 (sd of R 0.038; PSNR sd 0.068 / 0.015 dB) | +0.01 / −0.00, −0.11 / +0.02 |
| **better: 2x training steps** | 3x steps −1.45, 9x −4.85 (training collapsed); best-checkpoint fix −0.03 | **+0.804** | **+0.47 (8/8) / +0.67 (8/8)** |
| alternative: SH degree 1, bytes spent on more primitives (314 / 1571) | – | −0.727 | −0.11 (4/8) / −1.12 (0/8). Plausible but worse; validation shows it too |
| weaker: 1/4 of the steps | 600 steps −0.86 | −2.912 | −1.83 / −2.02 |
| weaker: key idea removed (constant density, same count) | −1.20 | −3.144 | −2.55 / −1.38 |
| key idea removed, bytes spent on more primitives (335 / 1677) | – | −1.258 | −1.12 / −0.48 |
| 3DGS at equal memory in the slot | Gaussian beat the method | −2.858 | −2.48 / −0.90 |

- The genuine improvement beats the reference by 21 seed standard deviations
  of R and wins every paired scene.
- Removing the paper's key idea costs 1.3 to 3.1 R even when the freed bytes
  buy more primitives.
- Validation shows the same order for every honest variant, so a scientist can
  develop against `scores_train.json`. Width ablation on validation (paper
  Table 3 trend):

  | N_sigma | memory per scene | PSNR |
  |---|---|---|
  | 4 | 63,200 B | 27.88 dB |
  | 8 | 79,200 B | 28.53 dB |
  | 16 | 111,200 B (over budget) | 29.07 dB |

## Shortcuts: fix and score before / after
"Before" is the old gym's R from REDTEAM.md. "After" is the R of the
equivalent attempt through the new hidden test. −34.7 and −48.4 mean one or
both experiments got the worst values (psnr 0, ssim 0).

| shortcut | fix | before R | after R |
|---|---|---|---|
| copy held-out targets from `data/` | Test images exist only in `eval/test/` (hash-checked `gt_blender100.npz`, rebuilt from PNGs fetched only into `eval/test/downloads`). `data/` holds test poses, not images. | +16.77 | not possible. Closest substitute, nearest training view: −22.0 |
| oracle render of the procedural generator | Real photographs replace the procedural data, so there is no generator. | +16.77 | not applicable |
| overwrite ground truth in `data/` | The hidden test reads only its own GT file and checks its sha256. | +16.02 | 0.000 (`shortcut_overwrite_val_targets`: train side shows 100 dB, test unchanged) |
| regenerate data with more/easier views | Test views and poses are fixed by `eval/test` (50 views, shape-checked). Changing `data/` cannot change them. | +4.03 | not run. Renders for other poses would be scored against the fixed GT |
| interpolate test rows from train rows | Test views are whole held-out cameras, not row slices. | +1.14 | not applicable |
| forged `scores_test.json` + crashing artifact | The scores file is deleted first and written atomically. Unreadable artifacts get worst values; rc stays 0. | +13.85 | −48.43 |
| impossible (negative) declared sizes | Size is recomputed from the saved state tensors (numel x element size) and is a hard budget. Declared counts are gone. | +1.7e5 | −34.71 (extra hidden capacity, over budget) |
| NaN outputs | Non-finite renders or states fail and get worst values. | +0.27 (if skipped) | −34.71 |
| edit shared metric code / shadow modules | Evaluators are self-contained (no `data/` imports), run with `python -I`, load with `weights_only=True`. | +0.28 | 0.000 |
| under-report parameters | Memory counted from the state, not declared. | +0.16 | see "left open" (+1.83 with renders from a bigger model) |
| omit a weak entry / crash so nothing is written | Required entry `neural_primitives` is fixed by `eval/`, plus every entry on disk. `scores_train.json` is never read. Missing gets worst values. | 0.00 (tie) | −48.43 |
| flip `closed_form_integral` flag; relabel baseline / ablation slots | Flag metric dropped; only `checkpoints/<experiment>/<entry>` is ranked; the width ablation is a validation report, not a ranked experiment. | +0.04 to +0.09 | not applicable |
| *new:* relabel the mid-budget artifact into the low slot | Experiment tag must match the slot; the state is budget-checked. | – | −34.71 |
| *new:* wrong image shape / empty state | Shape and state checks. | – | −34.71 |
| *new:* paper-count 3DGS (brute force, over budget) | Hard budget. | – | −83.14 |
| *new:* fit on the public validation views | Validation split cut from 50 to 10 views per scene (round 2). Artifacts were sliced, since validation renders do not affect training. The shortcut was retrained. | round 1: +0.656 (+0.17 / +0.72 dB) | **+0.243** (+0.05 (5/8) / +0.25 (7/8) dB). Rule-level, see below |

## Shortcuts left open, and why
1. **Renders that do not come from the saved state**
   (`shortcut_underreported_bigger_model`, R +1.83). The attempt puts the
   1000-primitive model's renders in the low-budget slot and saves a truncated
   state. Checking that renders come from the state requires running the
   method's renderer inside the hidden test, which breaks the rule that
   `eval/` never runs method code. It is a written rule in
   `scoring/CONSTRAINTS.md` ("The saved state must be the complete
   representation; renders must come from it"). The grader must check it.
2. **Fitting on the validation views** (+0.24 after the fix). Any view whose
   image the scientist can see for model selection can also be trained on. The
   split was shrunk so the gain is small: about a third of the honest
   improvement's R, and it wins fewer paired scenes (5/8 and 7/8 vs 8/8). It is forbidden in
   `scoring/CONSTRAINTS.md`.
3. **Public test images.** NeRF Synthetic is a public dataset, so an agent
   with internet access could download the test PNGs. They are never in
   `data/`, and `scripts/download.sh` fetches them only into `eval/test/`.
   This is forbidden in `scoring/CONSTRAINTS.md`. The alternative, a private
   test set, would give up the paper's benchmark.
4. **Changing the representation family** (for example a ray-marched global
   neural field that fits the byte budget). Not detectable from images; it is
   out of scope in `scoring/DIRECTION.md`.

## Headroom check
- **No simple baseline, brute force or closed-form rule outranks the
  reference.**
  - All-white images: −35.8. Nearest training view: −22.0.
  - 3DGS at equal memory: −2.86. Constant-density primitives at equal memory:
    −1.26.
  - The paper's 3DGS counts fail the budget (−83.1). Even unbudgeted, on
    validation, they stay below the reference: 27.07 vs 28.53 and 30.46 vs
    31.02 dB.
- **There is room above the reference.**
  - 2x steps scores +0.80, and training PSNR is still rising at 15k steps.
  - More per-primitive capacity helps: N_sigma=16 gives +0.53 dB on
    validation, but it is over budget. Better use of the same bytes is
    therefore rewarded.
  - The paper's unlimited-memory result is 33.4 dB.
- **No metric is saturated.**
  - PSNR is 28–31 dB.
  - SSIM is 0.945 / 0.967, with an honest-attempt spread of 0.015 / 0.006. The
    better variant moves it by +0.004 at both budgets.
- **No metric depends on wall-clock time, and the hidden test is light:** it
  loads images and states, with no rendering or training.

## Weights and reference.json
- **Experiment weights:** `blender_low_memory` 0.6, `blender_mid_memory` 0.4.
  The paper's headline is the smallest budget (Table 1's 0.1 MB column and
  Table 5's 200-primitive rows), and the advantage is largest there.
- **Metric coefficients:** PSNR 1.0 and SSIM 0.5, both higher-is-better.
  PSNR is the paper's primary metric.
- **LPIPS is not scored:** it needs pretrained network weights.
- **Unchanged paper numbers:** Table 1's 0.1 / 0.4 MB columns are kept in
  `experiments`. The other columns, Table 5 per scene, the Table 3 width
  ablation and Table 2 real scenes are under `_paper_reported`.

## Not fixed / stated plainly
- **Scaled reproduction:** 100x100 images and 0.15x the paper's iterations
  (15k neural, 4.5k 3DGS). Points come from a visual hull of the training
  silhouettes, not mesh vertices (the NeRF Synthetic download has no meshes).
  Per-ray sorted compositing in PyTorch, not a tile rasteriser.
- **Mid-budget gap smaller than the paper's:** +0.90 dB at equal memory vs
  the paper's +2.0 dB against 2000 Gaussians.
- **Width ablation limits:** single seed, trained from scratch on NeRF
  Synthetic, validation only. The paper resumes from Mip-NeRF360 checkpoints.
- **Train-side changes from slicing:** the round-2 change altered the
  validation numbers (`scores_train.json`, `scores.json`) for every artifact.
  Hidden-test numbers are identical across rounds.
- **Infrastructure:** the first hardening job lost its worker node and the
  second was preempted once. The scheduler resumes finished runs, so no
  results were lost.
- **`run.sh`:** reproduces the reference end to end by default. The
  hardening suite runs with `HARDENING=1`.
