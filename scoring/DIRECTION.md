# Research Direction

## Research Problem
This benchmark studies compact primitive-based radiance fields for novel-view
synthesis. The scientific question is whether more expressive volumetric
primitives can improve the quality/compactness trade-off while retaining
splatting-style rendering.

## Core Contribution
The paper's contribution is a primitive representation whose density is richer
than a hand-crafted analytic kernel while still supporting direct line
integration for splatting. Improvements should stay focused on compact
volumetric primitives and their optimization/rendering.

## Approach Scope
In-scope work may change primitive parameterization, density basis functions,
initialization, regularization, population control, optimizer settings, or color
parameterization, provided the method remains a primitive-based radiance-field
approach intended for direct ray/primitive integration and compositing.

## Out of Bounds
Replacing the task with a monolithic NeRF, grid renderer, mesh renderer, or
image-space neural network sidesteps the paper's claim. Ray-marching a dense
global neural field to produce predictions is also out of scope for improvements
to this benchmark, because it abandons the compact splattable-primitive thesis.
