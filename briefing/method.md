# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->
# Method

The paper represents a radiance field as a mixture of spatially bounded neural
primitives. Each primitive is bounded by an ellipsoid with a center, scale vector,
and quaternion rotation. Inside that ellipsoid, density is defined by a shallow
one-hidden-layer cosine network:

```text
f_sigma(x) = W2 cos(omega0 * (W1 x + b1)) + b2
```

For a camera ray, rendering first computes analytic entry and exit distances for
each intersected ellipsoid. The density integral through the primitive is then
computed with the closed-form antiderivative of the cosine network evaluated at
the exit and entry depths. The resulting opacity is
`1 - exp(-max(0, integral))`. Pixel color is computed with depth-sorted
front-to-back alpha compositing.

The reproduction in `method/` implements this computation in PyTorch: ellipsoid
intersection, normalized local primitive coordinates, the cosine-network
antiderivative, opacity conversion, spherical-harmonic color, and front-to-back
compositing. It trains the primitive geometry, density-network parameters, and
color parameters using Adam. The baseline in `baseline/` implements analytic
Gaussian primitives with the same spherical-harmonic color basis and artifact
format.

Default paper settings captured in the implementation are `N_sigma=8`,
`omega0=30`, separate learning rates for geometry/color/MLP parameters, and a
geometry regularizer discouraging extremely anisotropic ellipsoids.
