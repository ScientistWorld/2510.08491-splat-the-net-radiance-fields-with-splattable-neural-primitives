# Evaluation

Evaluation reads saved prediction artifacts and never imports solution code.
Each artifact must provide held-out RGB predictions, a method identifier, and
the resource/compliance fields required by the scoring contract. Held-out target
colors are loaded by `eval/` from the generated benchmark data rather than
trusted from submitted artifacts.

The primary metric is PSNR on held-out rays. SSIM measures structural
image similarity, and MSE is included because it is equivalent to PSNR for
normalized RGB values. `row_gradient_mse` measures horizontal detail
preservation and helps detect overly smooth predictions.
Representation size is scored through the artifact's declared count or memory
fields, depending on the experiment. Compliance fields are read from the
artifact and checked against the scoring contract, but they are not inferred
from source code by the evaluator.

Run:

```bash
bash scripts/evaluate.sh \
  checkpoints/synthetic_low_memory/baseline_candidate/predictions.pt \
  checkpoints/synthetic_low_memory/improved_candidate/predictions.pt
```

The script writes `scoring/scores.json`.
