# Evaluation

Evaluation reads saved prediction artifacts and never imports solution code.
Each artifact must provide held-out RGB predictions, a method identifier, and
the resource/compliance fields required by the scoring contract. Held-out target
colors are loaded by `eval/` from the generated benchmark data rather than
trusted from submitted artifacts.

The primary metric is PSNR on held-out rays. SSIM is included as the paper's
structural image-quality metric, and MSE is included because it is equivalent
to PSNR for normalized RGB values. `row_gradient_mse` measures horizontal
detail preservation and helps detect overly smooth predictions.
Representation size is scored through the artifact's declared count or memory
fields, depending on the experiment. `closed_form_integral` is a declared
compliance field for submissions that claim direct analytic line integration; it
is not independently inferred from source code by the evaluator.

Run:

```bash
bash scripts/evaluate.sh \
  checkpoints/synthetic_low_memory/gaussian_primitives/predictions.pt \
  checkpoints/synthetic_low_memory/neural_primitives/predictions.pt
```

The script writes `scoring/scores.json`.
