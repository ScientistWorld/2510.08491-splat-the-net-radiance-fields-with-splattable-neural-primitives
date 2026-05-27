# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
# Evaluation

Evaluation reads saved prediction artifacts and never imports the paper method.
Each artifact contains held-out RGB predictions, held-out RGB targets, the method
name, primitive count, parameter count, and whether the renderer used an analytic
closed-form line integral.

The primary metric is PSNR on held-out rays. MSE and MAE are supporting image
error metrics. Primitive count and parameter count are constraint metrics because
the paper's central claim is quality under a compact primitive budget, not
quality from simply adding more primitives. The closed-form integral flag records
whether the submitted output came from a renderer that preserves the paper's key
constraint of integrating densities without ray marching at evaluation time.

Run:

```bash
bash scripts/evaluate.sh checkpoints/gaussian_primitives/predictions.pt checkpoints/neural_primitives/predictions.pt
```

The script writes `scoring/scores.json`.
