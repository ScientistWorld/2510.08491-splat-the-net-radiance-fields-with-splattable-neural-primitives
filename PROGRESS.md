# Progress

## What Works

Implemented a scaled reproduction environment for the paper's central primitive
representation. The method code performs ellipsoid ray intersection,
closed-form cosine-network density integration, opacity conversion, and
front-to-back compositing. A Gaussian primitive baseline and artifact-only
evaluator are also implemented.

## Results

The first successful GPU run reached `method_runs`: both baseline and neural
primitive training completed and wrote `scoring/scores.json`. The result did not
support the core claim because the Gaussian baseline had higher held-out PSNR.
That run also exposed a mismatch with the paper setup: color was RGB-only and
the Gaussian baseline did not carry the paper-style SH/geometry parameter count.
The next job uses SH color for both methods and a lower-memory primitive ratio
closer to the paper's Table 1 comparison.

## Remaining

Run the corrected SH-color GPU job. If the neural primitive method beats the
Gaussian baseline on held-out PSNR while using fewer primitives and comparable
or lower reported parameters, update the milestone to `core_claim`. If not,
continue tuning the scene difficulty, initialization, and primitive budget while
preserving the paper's computation.

## Issues

The original CUDA rasterizer and full datasets are not available from the paper
markdown. This pass uses a PyTorch implementation of the same computational
steps rather than a custom CUDA splatter.

First GPU smoke job built the CUDA container and installed PyTorch successfully,
but failed during synthetic data generation because `torch.cos` was called on a
Python float camera angle. This is fixed in `data/synthetic_scene.py`.

The first successful training run logged `NaN` for the neural loss due to the
anisotropy regularizer. The image MSE stayed finite, but the regularizer has
been replaced with a finite log-scale variance penalty.

## Deviations from Paper

- The paper evaluates on Blender Synthetic, Mip-NeRF360, Tanks & Temples, and
  Deep Blending. This first benchmark uses a deterministic procedural volumetric
  scene to keep the minimum reproduction self-contained and quick to iterate.
- The paper uses a CUDA differentiable splatting implementation and 100k
  training iterations. This reproduction uses PyTorch tensor operations and a
  scaled number of iterations/primitives while preserving the paper's primitive
  computation: ellipsoid bounds, cosine density network, analytic antiderivative,
  opacity kernel, and front-to-back compositing.
