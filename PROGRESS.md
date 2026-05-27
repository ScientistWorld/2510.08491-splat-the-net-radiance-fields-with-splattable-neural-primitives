# Progress

## What Works

Implemented a scaled reproduction environment for the paper's central primitive
representation. The method code performs ellipsoid ray intersection,
closed-form cosine-network density integration, opacity conversion, and
front-to-back compositing. It now uses the same degree-3 spherical-harmonic
color parameterization as the Gaussian primitive baseline. A Gaussian primitive
baseline and artifact-only evaluator are also implemented. A continuation audit
confirmed the method code is recognizable as the paper's splattable neural
primitive algorithm and not a surrogate.

## Results

The final SH-color GPU run supports the scaled core claim. On the procedural
low-memory view-synthesis benchmark, the Gaussian baseline reached 27.69 dB
PSNR with 30 primitives and 1,770 parameters. The neural primitive method
reached 28.45 dB PSNR with 16 primitives and 1,584 parameters, while preserving
closed-form density integration.

During continuation, `reference.json` was corrected to remove non-paper MAE
reference values. Evaluation was hardened to load held-out targets from
`data/generated/synthetic_views.pt` instead of trusting target tensors bundled
inside prediction artifacts. `python validate.py --compare` passes after these
changes.

## Remaining

The minimum reusable environment is complete at `core_claim`. Possible
extensions are additional procedural scene difficulty settings or larger
Blender-style synthetic scenes.

## Issues

The original CUDA rasterizer and full datasets are not available from the paper
markdown. This pass uses a PyTorch implementation of the same computational
steps rather than a custom CUDA splatter.

First GPU smoke job built the CUDA container and installed PyTorch successfully,
but failed during synthetic data generation because `torch.cos` was called on a
Python float camera angle. This is fixed in `data/synthetic_scene.py`.

The first two neural training runs logged `NaN` for the combined loss even
though image MSE stayed finite. The regularizer was rewritten with an explicit
finite centered-square penalty and a fallback guard; the final run logged finite
loss values throughout.

## Deviations from Paper

- The paper evaluates on Blender Synthetic, Mip-NeRF360, Tanks & Temples, and
  Deep Blending. This first benchmark uses a deterministic procedural volumetric
  scene to keep the minimum reproduction self-contained and quick to iterate.
- The paper uses a CUDA differentiable splatting implementation and 100k
  training iterations. This reproduction uses PyTorch tensor operations and a
  scaled number of iterations/primitives while preserving the paper's primitive
  computation: ellipsoid bounds, cosine density network, analytic antiderivative,
  opacity kernel, and front-to-back compositing.
