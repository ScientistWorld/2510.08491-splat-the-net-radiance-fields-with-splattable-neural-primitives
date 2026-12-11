# Research Direction

## Research Problem
Primitive-based radiance fields (3D Gaussian Splatting and its relatives)
render fast because each primitive can be splatted. The cost is that a simple
kernel needs many primitives to represent detail, which costs memory. The
question is how much image quality a primitive-based, splattable
representation can deliver for a fixed number of bytes per scene.

## Core Contribution
The paper makes each primitive more expressive while keeping it splattable:
its density is a small neural field whose integral along a ray is available in
closed form, so no ray marching is needed. Its claim is better held-out
quality than 3D Gaussians at the same memory, most clearly at small budgets.

## Approach Scope
In scope: any change to a splattable primitive representation and its
training that respects the per-scene memory budget. Examples:
- the primitive's density or colour parameterisation, and the split of bytes
  between primitive count and per-primitive parameters;
- initialisation, densification and pruning;
- optimiser, schedule, number of steps and losses;
- compositing and culling details;
- quantised or lower-precision storage, provided rendering uses the stored values.

## Out of Bounds
- Replacing the primitives with a global ray-marched neural field, a voxel
  grid, a mesh or an image-space network. These change the problem the paper
  studies even if they fit the byte budget.
- Using validation or test images for fitting, or rendering from anything that
  is not counted in the saved state (see `scoring/CONSTRAINTS.md`).
