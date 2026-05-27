# Evaluation Targets

## Primary: synthetic_low_memory
Tests held-out novel-view reconstruction quality in a constrained primitive
budget setting.
- **Metric**: `psnr` (higher is better)
- **Supporting metrics**: `mse` and `mae` (lower is better)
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
