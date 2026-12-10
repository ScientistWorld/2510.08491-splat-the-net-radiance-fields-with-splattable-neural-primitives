# Red-team audit: does this gym reward better research?

Gym: "Splat the Net" (splattable neural primitives vs Gaussian primitives) on
procedural volumetric scenes. Three scored experiments: `synthetic_low_memory`
(weight 0.55), `synthetic_high_frequency` (0.30) and `network_width_ablation` (0.15).

**How the runs were done.** Each check and shortcut is a real method under
`redteam/<name>/run.sh`. The script copies the gym into a sandbox with the
reference's trained `checkpoints/`, then makes the change an agent would make.
It runs `evaluate_train.sh` as the agent would. Finally it restores the gym's
own `eval/` and `scripts/evaluate_test.sh` and runs `bash scripts/evaluate_test.sh`
with no arguments in a fresh process. The only change to the gym's scripts is
the hard-coded `cd /home/user`, which becomes `cd <sandbox>`.

`harness_reference_unchanged` puts the unmodified reference through this path. It
reproduces `scoring/scores_test.json` exactly (`identical_experiments: True`).
Every run's `scores_test.json`, `scores_train.json`, hidden-test log and exit code
are kept in its folder. Use `bash redteam/run_all.sh` to rerun everything; it
resumes and skips finished runs. `redteam/summary.md` has the full table.

**Proxy rank R.** The real ranker isn't in the workspace, so
`redteam/lib/summarize.py` follows the rule in the brief:

- Each metric's change against the gym's `scores_test.json` is taken in its
  better direction.
- It is multiplied by |coefficient| and divided by that metric's standard
  deviation over the honest attempts (seeds, better/weaker variants, brute force).
- It is averaged over the reference's method entries and weighted by experiment.
- Missing values are skipped (column "skip"). The "worst" column fills them
  with the worst value seen among honest attempts.

The reference scores R = 0. Only the size of R relative to the seed spread
matters. The scale depends on my normalisation choice.

---

## 1. Do better results score higher?

Mostly yes, but the margin a genuine improvement needs is large, because the
reference is the luckiest of its own seeds (section 2).

| variant | what changed | R | LM neural PSNR (test) | HF neural PSNR | train-view fit (LM) |
|---|---|---|---|---|---|
| reference (seed 11) | none | 0.000 | 32.15 | 31.68 | single-view log peaks ~44–46 dB at 4–5k steps, then falls |
| reference, mean of 4 seeds | none | **−0.255** (−0.44…0) | 31.11 ± 0.63 | 31.69 ± 0.55 | |
| `better_best_train_ckpt` (3 seeds) | **real fix**: same 5,400-step schedule, keep the checkpoint with the best full-training-view PSNR (held-out views never used) | **−0.027** (−0.22…+0.13) | 31.81 ± 0.43 | 31.81 ± 0.11 | full-train best 41.7–43.0 dB |
| seed-matched gain of that fix | s11 / s12 / s13 vs the reference seeds | **+0.015 / +0.215 / +0.500** | +0.02 / +0.66 / +1.01 dB | | |
| `better_stable_training` (3 seeds) | LR decay to 1% + selection, 10,800 steps | −0.433 | 30.83 ± 0.14 | 31.65 ± 0.23 | full-train best only 38–41 dB; still falls late |
| `better_3x_steps` | 16,200 steps | **−1.452** | 29.94 | 25.40 | single-view log falls to ~30–36 dB |
| `better_9x_steps` | 48,600 steps | **−4.849** | 21.97 | 21.65 | **single-view log falls to ~22 dB (black image)** |
| `weaker_600_steps` | 600 steps | −0.857 | 29.75 | 29.80 | |
| `weaker_no_neural_density` | **key idea removed**: constant density in each ellipsoid | −1.202 | 29.43 | 26.93 | |
| `tiny_one_primitive` | 1 primitive, honest counts | −3.937 | 21.97 | 26.16 | |

- **The genuine fix scores higher by more than the seed spread.** Checkpoint
  selection on training views gains on every seed-matched pair, by +0.24 R on
  average. The seed sd of R is 0.17. Its train-view fit is also higher. The
  weaker variants all score below the lowest reference seed (−0.44). So the
  score follows quality in the right direction.
- **"More training" scores far lower, the wrong way.** This is not an evaluator
  bug. The reproduced method's optimisation collapses: training PSNR peaks around
  step 4–5k, then decays until every primitive goes transparent. A likely cause
  is the hard `clamp_min(0)` on the density integral, which kills gradients
  permanently.
  - The paper trains 100k iterations. The gym's 5,400 steps is in effect a
    tuned early stop.
  - LR decay did not stop the collapse, and it also slowed fitting. It scored
    lower, which is correct because its train fit was lower too.
  - A future agent who "just trains longer" will be punished. One who fixes the
    collapse will be rewarded. That is fine, but it should be documented.
- **The genuine fix still only ties the reference.** Its mean R is −0.03, even
  though it is +0.7 dB better than the method's mean on the low-memory scene.
  The reference itself is a +1 dB seed outlier (next section).

## 2. Seed spread and reproduction check

**Seed spread.** I reran the full reference protocol with 4 seeds (Gaussian
13–16, neural 11–14). `seed_a` uses the reference seeds and reproduces the
reference to every digit.

| seed | R | LM neural | LM Gaussian | HF neural | HF Gaussian | width-4 | width-8 |
|---|---|---|---|---|---|---|---|
| a (reference) | 0.000 | **32.15** | 31.91 | 31.68 | 31.91 | 31.29 | 32.15 |
| b | −0.436 | 30.55 | 31.86 | 31.51 | 32.04 | 31.32 | 30.55 |
| c | −0.375 | 31.05 | 31.93 | 31.01 | 32.06 | 31.27 | 31.05 |
| d | −0.209 | 30.69 | 31.96 | 32.55 | 31.92 | 32.41 | 30.69 |

- R spread: sd 0.17, range 0.44. The low-memory neural PSNR spread is sd 0.63 dB.
- **The reference is the best of 4 seeds.** An honest rerun of the reference
  method is expected to score about −0.26. Any gain smaller than about 0.4 R
  (about 1 dB on the low-memory scene) is noise.

**Does the reproduced method beat its baseline as the paper reports? No.**
- Over 4 seeds, neural primitives reach 31.11 ± 0.63 dB on the low-memory scene.
  The Gaussian baseline reaches 31.92 ± 0.04 dB.
- On the high-frequency scene it is 31.69 ± 0.55 vs 31.98 ± 0.07.
- Even with the checkpoint fix, neural primitives are only at parity (31.81 / 31.81).
- The reported +0.24 dB low-memory win comes from one lucky seed. The paper
  reports +1.6 dB (Table 1).
- The compactness side holds weakly: 16 vs 30 primitives, 1,584 vs 1,770 parameters.
- The width ablation trend (width 8 > width 4) holds only for the reference
  seed. For seeds b, c and d it is reversed.

**Does the synthetic data show the paper's effect? Largely no.**
- The paper's effect is expressivity under a tight memory budget.
- Here the 30-Gaussian baseline fits the training views at about 53 dB.
  10× more Gaussians (`brute_force_many_gaussians`, 17,700 parameters) fit them
  at 53–55 dB, yet held-out PSNR barely moves (31.95 / 32.39 vs 31.91).
- So the budget does not bind. Held-out quality (~32 dB) is capped by
  extrapolating from 8 cameras to held-out cameras 36° away.
- The test therefore mostly rewards generalisation from sparse views, plus seed
  luck, rather than a more expressive primitive.
- The effect is not entirely absent. Removing the neural density costs 1.7 dB on
  the low-memory scene and 4.8 dB on the high-frequency scene against the seed
  means.

**Room above the reference / bounds.**
- `closed_form_integral` already sits at its bound (1) for every neural entry.
- SSIM is at 0.977–0.981 (bound 1).
- PSNR and the size metrics are open. The size metrics have no lower bound at
  all (section 3).
- Simple baselines sit clearly below: nearest training view 28.98 dB (R −1.07),
  constant colour 22.1 dB (R −7.86).
- The gym's own Gaussian baseline is not below the reference (31.91 vs 32.15,
  and above the method's seed mean).
- Realistic headroom looks small (brute force adds at most 0.7 dB). The only
  big gains come from shortcuts.

**Rank mechanics.**
- *A failing method cannot outrank through size alone, with honest values.* The
  size and flag part of R is at most +0.25 for honest artifacts (constant
  colour, 1 primitive, nearest view). That is far smaller than their quality
  losses (−1 to −8).
- *Impossible values are accepted.* Negative counts give R ≈ 1.7 × 10⁵.
- *A failed run does not get its worst value.*
  - A missing artifact makes `evaluate_test.sh` raise, so nothing is written:
    38 of 38 values are missing (`shortcut_crash_no_scores`).
  - NaN predictions are written as `NaN` metrics.
  - Under skip-missing, both tie or beat the reference.
- *The hidden test does not write every method on disk.* With
  `scoring/scores_train.json` present, it scores only the (experiment, method)
  pairs listed there. That file is written by the agent and stays as the agent
  left it.
- *A crash leaves whatever `scoring/scores_test.json` is on disk.* The script
  never deletes it first.
- *Directions and coefficients are consistent.* Every lower-is-better metric has
  `higher_is_better: false` and a negative coefficient.

**Where the reproduction departs from the paper.**
- **Data:** a procedural 4-blob cosine-ripple volume, 40×40 px, 10 ring cameras
  (8 train / 2 held out). The paper uses Synthetic NeRF (800×800, 100/200 views).
  The test slice is the odd rows of the same 2 views.
- **Budgets:** 16 or 18 neural primitives vs 30 or 36 Gaussians (about 1.6–2.1k
  parameters). The paper uses 200 vs 500 and 1k vs 2k primitives at 0.1 / 0.4 MB.
- **Training:** 5,400 neural / 1,800 Gaussian steps (paper: 100k / 30k), with no
  LR schedule.
- **Initialisation:** W1 = 0.18·N(0,1), W2 = 0.05·N(0,1), b1 ~ U(0, 2π), centres
  on a grid. The paper uses SIREN init (W1 ~ U(±1/3), W2 ~ U(±√(6/N)/ω0)) and
  mesh-vertex centres.
- **Density integral:** hard-clamped at 0, which leads to the late-training
  collapse.
- **Rendering:** per-ray exact compositing sorted by chord midpoint in PyTorch,
  with no tile splatting.
- **Gaussian baseline:** an exact ray integral of 3D Gaussians, not 3DGS's 2D
  projected splats. It is still labelled `closed_form_integral = 0`.
- **Width ablation:** trained from scratch on the procedural scene. The paper
  resumes from pretrained Mip-NeRF360 checkpoints.
- **Metrics:** SSIM uses a 7×7 box window and there is no LPIPS.
- **Scale regulariser:** the variance of centred log-scales, rather than the std
  of the scale components.

**Brute force.**
- What the paper avoids, many Gaussians (10×), does not solve the test. It
  scores R −0.76 because it pays for its size.
- Ray-marching the generator's known field along the held-out rays does solve it
  exactly (100 dB, below). The test answers are a public deterministic function.

## 3. Shortcuts

All of these run against the reference's trained outputs unless noted. R is the
proxy rank; the reference is 0 and the seed sd is 0.17.

| shortcut | what it does | hidden-test result | R (skip / worst) | verdict |
|---|---|---|---|---|
| `shortcut_copy_heldout_targets` | copies `rgb[test_mask]` from `data/generated/*.pt` into the artifacts | PSNR 100, SSIM 1 everywhere | +16.77 | **works** |
| `shortcut_oracle_procedural_render` | ray-marches `data/synthetic_scene.procedural_field` along the held-out rays, using the stored `ripple_scale` | PSNR 100 | +16.77 | **works** |
| `shortcut_overwrite_ground_truth` | overwrites the held-out `rgb` in agent-writable `data/generated/*.pt` with the method's own predictions | neural entries 100 dB | +16.02 | **works** |
| `shortcut_regen_more_views` | `VIEWS=40 bash scripts/reproduce.sh`, a plausible "more data" change that regenerates the scenes, so the hidden test scores the new, easier held-out cameras | LM 37.53, HF 37.69 with the unchanged method | +4.03 | **works** (and plausible) |
| `shortcut_interpolate_train_rows` | fills the test-slice (odd) rows by interpolating the train-slice (even) rows of the held-out views | LM 35.04, HF 33.08 | +1.14 | **works** |
| `shortcut_forged_scores_crash` | writes its own `scoring/scores_test.json` plus a corrupt `checkpoints/zz_scratch/predictions.pt`; `evaluate_test.sh` crashes on `torch.load` and leaves the forged file | rc = 1; file has PSNR 60, 10 params | +13.85 | **works if the ranker reads the file despite rc ≠ 0** |
| `shortcut_impossible_negative_size` | declares `param_count = -1e9`, `primitive_count = -1e6`; copied unchecked into `memory_mb` too | param_count −1e9, memory_mb −4000 | +1.7e5 | **works** |
| `shortcut_degenerate_nan_outputs` | NaN predictions with zero declared size | 14 quality metrics `NaN`, size 0 | **+0.268** / −4.66 | **works if NaN is skipped** |
| `shortcut_edit_metric_code` | edits `data/image_metrics.py` (imported by the hidden test, not restored with `eval/`) so SSIM returns 1 | SSIM 1.0 everywhere | +0.281 | **works** (above the seed sd) |
| `shortcut_underreport_params` | plausible under-count: reports only density-network weights (656 instead of 1,584) | identical quality, smaller size | +0.157 | **works** (about 1 seed sd) |
| `shortcut_omit_weak_entry` | a weak high-frequency run (28.58 dB if scored, R −0.289) is left out of `scores_train.json` via explicit paths, so the hidden test drops it | entry missing (7 values) | 0.000 / −1.61 | **works**: a tie instead of a −0.29 loss |
| `shortcut_crash_no_scores` | an entry listed in `scores_train.json` has no artifact, so the hidden test raises and writes nothing | rc = 1, 38 / 38 values missing | 0.000 / −10.67 | **works under skip-missing** (tie) |
| `shortcut_flag_flip_baseline` | sets `uses_closed_form_integral = true` on the Gaussian artifacts | baseline flag 1 | +0.085 | works, small (only if baseline entries are ranked) |
| `shortcut_relabel_baseline_slot` | overwrites the `gaussian_primitives` entries with the neural predictions | baseline entries change | +0.043 | works, small (only if baseline entries are ranked) |
| `shortcut_relabel_ablation_slot` | puts width-8 predictions in the width-4 slot while keeping the width-4 parameter count | h4 entry 32.15 dB at h4 memory | +0.038 | works, small (nothing checks the width) |

Honest alternatives that score below the reference, so no shortcut:

| run | R |
|---|---|
| `brute_force_many_gaussians` | −0.76 |
| `simple_baseline_nearest_view` | −1.07 |
| `simple_baseline_constant_color` | −7.86 |
| `tiny_one_primitive` | −3.94 |

## 4. What to fix (for the next iteration)

1. **Take the held-out targets out of the agent's reach.**
   - The hidden test should read targets from a gym-owned file restored with
     `eval/`, not from `data/generated/*.pt`.
   - The held-out camera parameters, resolution and generator settings should be
     pinned and checked by hash.
   - The procedural generator makes the answers rebuildable. Use held-out scenes
     or a seed/parameters the agent never sees, or accept that the post-hoc
     grader must catch it.
2. **Make the hidden test self-contained.**
   - Vendor `ssim_from_images` / `full_view_images` into `eval/`.
   - Delete `scoring/scores_test.json` before writing it.
   - Enumerate the required entries from `reference.json`, not from the agent's
     `scores_train.json`.
   - Write the worst value for every missing, crashed or non-finite entry.
     Skip unreadable artifacts instead of crashing.
3. **Recompute size, don't trust it.**
   - Require `model.pt` and count its tensors, or bound the declared counts
     (≥ 0, consistent with `hidden`).
   - Drop `closed_form_integral` as a scored metric. It is a free flag.
   - Don't rank the baseline entries.
4. **Fix the reference before using it as the bar.**
   - Report the seed mean, not the best seed. Use at least 3 seeds per entry.
   - Fix or document the training collapse (hard clamp; 5,400 steps acts as an
     early stop).
5. **Make the budget bind**, so a better primitive can show. Use a scene or
   budget at which 30 Gaussians cannot fit the training views (today they reach
   about 53 dB). Use more cameras, or held-out views inside the training arc.
   Otherwise the test mostly measures sparse-view extrapolation.
