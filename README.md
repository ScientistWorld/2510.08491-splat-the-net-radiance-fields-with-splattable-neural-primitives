# Overview

- **Paper ID:** <!-- e.g. 1706.03762 -->
- **Title:** <!-- e.g. Attention Is All You Need -->
- **Domain:** <!-- e.g. Computer Vision / Object Detection -->
- **TL;DR:** <!-- One sentence: what this paper does and why it matters -->

## Short Summary

<!-- 3-5 sentences covering the problem, approach, and main findings -->

## Key Results

<!-- 2-3 bullet points: main findings or numbers in bullet points -->
# Overview

“Splat the Net” proposes splattable neural primitives for radiance fields. The
key idea is to make each primitive a small ellipsoid-bounded neural density
field whose line integral has a closed-form solution, allowing splatting-style
rendering without ray marching.

This workspace packages a scaled reproduction: a deterministic volumetric
view-synthesis benchmark, a Gaussian primitive baseline, the paper's neural
primitive renderer/trainer, artifact-based evaluation, and scoring documents for
future agents. The first target is the paper's core low-memory claim: neural
primitives should achieve better held-out rendering quality than analytic
Gaussian primitives while using fewer primitives and a compact parameter budget.

---

# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->
# Problem Definition

The task is novel-view synthesis from posed RGB views of a bounded volumetric
scene. A submitted system receives camera rays and training colors, optimizes a
compact primitive-based radiance-field representation, and renders held-out
camera views.

The evaluation focuses on low-memory reconstruction quality. A successful
system should render held-out views accurately while using few primitives and a
small parameter budget. The problem definition is method-agnostic: any approach
may produce predictions in the expected artifact format, as long as it uses the
provided training split and does not train on held-out target colors.

This reproduction uses a deterministic procedural volumetric scene as the
minimum benchmark. The original paper evaluates on Blender Synthetic,
Mip-NeRF360, Tanks & Temples, and Deep Blending; those datasets remain natural
extensions for later, larger reproductions.

---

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

---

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 13m | **GPU**: 0.1h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 00:00] - none
- Read the paper and extracted the core representation and low-memory claim.
- Implemented the method, baseline, data generator, evaluator, scripts, and
  scoring schema.
- Prepared the first compute job; results are not available yet, so no milestone
  above `none` is claimed.

### [2026-05-27 16:45] - none
- First GPU smoke job successfully built the container and installed PyTorch.
- Job failed before training due to a synthetic camera-generation type error.
- Patched data generation and prepared a resubmission.

### [2026-05-27 17:00] - method_runs
- Gaussian baseline and closed-form neural primitive method both trained
  end-to-end on the procedural view-synthesis benchmark.
- Evaluation wrote `scoring/scores.json` and validation passed.
- Core claim is not reached yet because the Gaussian baseline outperformed the
  neural primitive method in this run.

### [2026-05-27 17:15] - core_claim
- Corrected the reproduction to use spherical-harmonic color for both neural and
  Gaussian primitives.
- Neural primitives outperformed Gaussian primitives on held-out PSNR while
  using fewer primitives and fewer reported parameters.
- The result supports the paper's core quality/compactness claim on the scaled
  procedural benchmark.

### [2026-05-27 17:25] - core_claim
- Reran the core experiment after the finite regularizer patch.
- Training logs were finite throughout, validation passed, and the neural
  primitive method still beat the Gaussian baseline under the compactness
  constraints.

</details>


---

# Reproduction Milestones

**Current: method_runs**

## Stop Justification
- Completed at milestone `method_runs`.
