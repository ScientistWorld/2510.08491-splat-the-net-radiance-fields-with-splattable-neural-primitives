# Method (reference implementation)

Each primitive is an ellipsoid with a centre `x_B`, scales `s` and a rotation
quaternion. Inside it, density is a one-hidden-layer SIREN-style network on the
normalised position `x_n = (x - x_B) / ||s||_inf`:

```text
f(x_n) = W2 cos(omega0 (W1 x_n + b1)) + b2,     N_sigma = 8 hidden units, omega0 = 30
```

On a ray, `x_n(u) = x_n0 + u d` with `u` the normalised arc length. The
integral of `f` between the ellipsoid entry and exit has a closed form:

```text
∫ f du = du * [ sum_h W2_h cos(omega0 (W1_h · x_mid + b1_h)) sinc(omega0 (W1_h · d) du / 2) + b2 ]
```

Here `x_mid` is the chord midpoint and `du` the chord length. This is the
paper's Eq. 7-8, written as a product so that it stays stable when
`W1 · d -> 0`. Opacity is `1 - exp(-max(0, integral))`, clamped to 0.99.
Colour comes from degree-3 spherical harmonics with the 3DGS convention.
Primitives are composited front to back by chord-midpoint depth over a white
background.

Each primitive has 99 parameters: 3 centre, 3 scale, 4 rotation, 24 + 8 + 8 + 1
network weights and 48 SH. A 3D Gaussian has 59.

Training (`method/train.py`):

- **Scenes**: all 8 scenes in one process, one random training view per scene
  per step, independent parameters.
- **Optimiser and loss**: Adam (eps 1e-15) with the 3DGS-style learning
  rates. The position learning rate decays exponentially from 1.6e-4 to
  1.6e-6 times the scene extent. The loss is `0.8 L1 + 0.2 (1 - SSIM)` plus
  the paper's scale regulariser, 0.01 × mean std of each primitive's scales.
  The SH degree is raised every 1000 steps.
- **Rendering**: each ray composites its 64 nearest intersected primitives.
- **Initialisation**: the paper starts from mesh vertices. NeRF Synthetic
  ships no mesh, so the reproduction uses points sampled on the visual hull
  carved from the training silhouettes. Ellipsoid radius starts at the
  3-nearest-neighbour spacing. The density network uses SIREN init with
  `b2 = 0.1`.
- **Scaling**: 15k steps (the paper's 100k × 0.15) at 100x100. The 3DGS
  baseline gets 4.5k steps (30k × 0.15) and composites 128 Gaussians per ray.

Commands:

```bash
bash scripts/method.sh                                  # blender_low_memory, 200 primitives
EXPERIMENT=blender_mid_memory bash scripts/method.sh    # 1000 primitives
CONFIG=equal_memory bash scripts/baseline.sh            # 3DGS at the same memory
bash scripts/ablation.sh                                # N_sigma = 4 / 16 (validation only)
```
