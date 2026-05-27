# Evaluation Targets

## Primary: synthetic_low_memory
Tests held-out novel-view reconstruction quality in a constrained primitive
budget setting.
- **Metric**: `psnr` (higher is better)
- **Supporting metrics**: `mse` and `row_gradient_mse` (lower is better)
- **Run**: `bash scripts/evaluate.sh <prediction artifacts>`

## Constraint: synthetic_low_memory
Tests whether quality is obtained compactly rather than by increasing the
representation size.
- **Metrics**: `primitive_count` and `param_count` (lower is better)
- **Run**: `bash scripts/evaluate.sh <prediction artifacts>`

## Constraint: synthetic_low_memory
Tests whether the evaluated method preserves the closed-form integration
property central to the paper's rendering claim.
- **Metric**: `closed_form_integral` (higher is better)
- **Run**: `bash scripts/evaluate.sh <prediction artifacts>`

## Primary: synthetic_high_frequency
Tests held-out novel-view reconstruction on a more oscillatory procedural
volume, preserving the paper's constrained-memory comparison while adding a
second difficulty setting.
- **Metric**: `psnr` (higher is better)
- **Supporting metrics**: `mse` and `row_gradient_mse` (lower is better)
- **Run**: `bash scripts/evaluate.sh <prediction artifacts>`

## Constraint: synthetic_high_frequency
Tests the same compactness and closed-form integration constraints as the
low-memory target.
- **Metrics**: `primitive_count`, `param_count`, and `closed_form_integral`
- **Run**: `bash scripts/evaluate.sh <prediction artifacts>`

## Secondary: network_width_ablation
Tests the paper's claim that increasing the neural density hidden width improves
expressivity, balanced against memory.
- **Metric**: `psnr` (higher is better)
- **Supporting metric**: `row_gradient_mse` (lower is better)
- **Constraint metrics**: `memory_mb` and `closed_form_integral`
- **Run**: `bash scripts/ablation.sh`
