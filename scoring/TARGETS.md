# Evaluation Targets

Every target below is scored for every entry in `scoring/scores_train.json`
(validation views, `bash scripts/evaluate_train.sh`), `scoring/scores.json`
(validation report, `bash scripts/evaluate.sh`) and, for ranking, on the
hidden test views.

## Primary: blender_low_memory (weight 0.6)
Novel-view quality on the 8 NeRF Synthetic scenes when each scene's
representation is limited to 79,200 bytes (the paper's 0.1 MB setting).
- **Metric**: `psnr` (higher is better, coefficient 1.0)
- **Supporting metric**: `ssim` (higher is better, coefficient 0.5)
- **Paper**: neural primitives 24.7 dB / 0.879 vs 3DGS 23.1 dB / 0.843
  (Table 1, 800x800); the gym's scaled values are in `scoring/reference.json`.

## Constraint: blender_low_memory
The paper's claim is "better quality *at the same memory*".
- **Metric**: bytes of each scene's saved `state` must be <= 79,200. An artifact
  over the budget scores psnr 0 / ssim 0. The report `scoring/scores.json`
  records `max_memory_bytes`, `budget_bytes` and `within_budget` per entry.
- **Baseline at the constraint**: `gaussian_primitives_equal_memory`
  (335 Gaussians, 79,060 bytes).

## Primary: blender_mid_memory (weight 0.4)
The same task with 396,000 bytes per scene (the paper's 0.4 MB setting).
- **Metric**: `psnr` (higher is better, coefficient 1.0)
- **Supporting metric**: `ssim` (higher is better, coefficient 0.5)
- **Paper**: neural primitives 27.6 dB / 0.916 vs 3DGS 25.6 dB / 0.882.

## Constraint: blender_mid_memory
- **Metric**: bytes of each scene's `state` <= 396,000; over budget scores as failed.
- **Baseline at the constraint**: `gaussian_primitives_equal_memory`
  (1677 Gaussians, 395,772 bytes).
