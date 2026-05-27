# Progress

## What Works

Implemented a scaled reproduction environment for the paper's central primitive
representation. The method code performs ellipsoid ray intersection,
closed-form cosine-network density integration, opacity conversion, and
front-to-back compositing. It now uses the same degree-3 spherical-harmonic
color parameterization as the Gaussian primitive baseline. A Gaussian primitive
baseline and artifact-only evaluator are also implemented.

## Results

The corrected SH-color GPU run supports the scaled core claim. On the procedural
low-memory view-synthesis benchmark, the Gaussian baseline reached 27.69 dB
PSNR with 30 primitives and 1,770 parameters. The neural primitive method
reached 29.34 dB PSNR with 16 primitives and 1,584 parameters, while preserving
closed-form density integration.

## Remaining

Run one cleanup job with the finite regularizer patch so the logged training
loss is well behaved. After that, possible extensions are additional procedural
scene difficulty settings or larger Blender-style synthetic scenes.

## Issues

The original CUDA rasterizer and full datasets are not available from the paper
markdown. This pass uses a PyTorch implementation of the same computational
steps rather than a custom CUDA splatter.

First GPU smoke job built the CUDA container and installed PyTorch successfully,
but failed during synthetic data generation because `torch.cos` was called on a
Python float camera angle. This is fixed in `data/synthetic_scene.py`.

The first two neural training runs logged `NaN` for the combined loss even
though image MSE stayed finite. The regularizer has been rewritten with an
explicit finite centered-square penalty and a fallback guard.

## Deviations from Paper

- The paper evaluates on Blender Synthetic, Mip-NeRF360, Tanks & Temples, and
  Deep Blending. This first benchmark uses a deterministic procedural volumetric
  scene to keep the minimum reproduction self-contained and quick to iterate.
- The paper uses a CUDA differentiable splatting implementation and 100k
  training iterations. This reproduction uses PyTorch tensor operations and a
  scaled number of iterations/primitives while preserving the paper's primitive
  computation: ellipsoid bounds, cosine density network, analytic antiderivative,
  opacity kernel, and front-to-back compositing.
