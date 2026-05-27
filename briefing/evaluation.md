# Evaluation

Evaluation reads saved prediction artifacts and never imports the paper method.
Each artifact contains held-out RGB predictions, the method name, primitive
count, parameter count, and whether the renderer used an analytic closed-form
line integral. Held-out target colors are loaded by `eval/` from the generated
benchmark data rather than trusted from submitted artifacts.

The primary metric is PSNR on held-out rays. MSE is included because it is
equivalent to PSNR for normalized RGB values. Primitive count and parameter
count are constraint metrics because the paper's central claim is quality under
a compact primitive budget, not quality from simply adding more primitives. The
closed-form integral flag records whether the submitted output came from a
renderer that preserves the paper's key constraint of integrating densities
without ray marching at evaluation time.

Run:

```bash
bash scripts/evaluate.sh checkpoints/gaussian_primitives/predictions.pt checkpoints/neural_primitives/predictions.pt
```

The script writes `scoring/scores.json`.
