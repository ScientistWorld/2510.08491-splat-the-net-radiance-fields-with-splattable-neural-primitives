# Train/Test Evaluation Design Notes

This file describes the current design (hardening iteration, 2026-12-11). The
earlier procedural-volume design with row-stratified slices is superseded; see
`REDTEAM.md` for why.

## Splits
| split | views per scene | images available to the method | evaluator | output |
|---|---|---|---|---|
| train | 100 (original `train` split) | yes, for fitting | – | – |
| validation | 10 (original `val` views 0, 10, ..., 90) | yes, for model selection only | `eval/train/evaluate_slice.py` | `scoring/scores_train.json` and `scoring/scores.json` (report) |
| hidden test | 50 (original `test` views 0, 4, ..., 196) | poses only | `eval/test/evaluate_slice.py` | `scoring/scores_test.json` |

- **Hidden-test ground truth:** stored in `eval/test/gt_blender100.npz`,
  checked against the sha256 in `eval/test/gt_sha256.txt`. It is built by
  `eval/test/build_gt.py` from PNGs that `scripts/download.sh` fetches only
  into `eval/test/downloads/`.
- **Validation ground truth:** read from `data/downloads/blender100/<scene>.pt`.
  An agent can edit this file, which is why only the test side is trusted.

## Evaluator rules (both splits)
- **Self-contained:** no imports from `data/` or `method/`; run as
  `python -I`; artifacts loaded with `torch.load(weights_only=True)`.
- **Entries:** the required `neural_primitives` entry plus every
  `checkpoints/<experiment>/<entry>/predictions.pt` on disk. `scores_train.json`
  is never consulted.
- **Checks:** the experiment tag must match the slot; all 8 scenes must be
  present; images must have the right shape and finite values; the state must
  be non-empty and finite.
- **Memory:** the sum of `numel x element_size` over the state must be within
  the budget for every scene.
- **Failures:** any failure gives the worst value in every metric (psnr 0,
  ssim 0), with the reason in `_metadata.entries`.
- **Output:** the old scores file is deleted before scoring and the new one is
  written atomically.
- **Metrics:** per-image PSNR and SSIM (11x11 Gaussian window), averaged over
  views and then over scenes.

## Why the validation split is small
In round 1, fitting on the 50 public validation views gained R +0.66 on the
hidden test. With 10 views it gains +0.24, against +0.80 for a genuine
improvement. Ten views per scene (80 images) is still enough for paired model
selection: every honest variant ranks in the same order on validation and on
the hidden test (`notes/hardening/summary.md`).

## Validation
`python validate.py --compare` passes (jobs 64a8af9d-341 and cb0b792e-ba1).
The hardening harness (`scripts/hardening/`) runs 24 scenarios through the
evaluators in sandboxes. Its results are summarised in `HARDENING.md`.
