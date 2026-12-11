# Overview

"Splat the Net: Radiance Fields with Splattable Neural Primitives"
(arXiv 2510.08491) replaces the Gaussian kernel of 3D Gaussian Splatting with
a small neural density field bounded by an ellipsoid. The line integral of
that field along a ray has a closed form, so each primitive can be splatted
without ray marching. The paper's main claim (Table 1, Table 5) is about
memory efficiency: at the same memory budget, neural primitives render
held-out views better than 3D Gaussians.

This workspace is a scaled reproduction of that claim on the eight NeRF
Synthetic scenes:

- `data/`: download and 100x100 preparation of the scenes, visual-hull
  point initialisation, training image losses;
- `method/`: the paper's neural primitives (renderer and trainer);
- `baseline/`: 3D Gaussian primitives with the same pipeline;
- `eval/`: method-agnostic scoring on the validation views (`eval/train`) and
  the hidden test views (`eval/test`);
- `scoring/`: reference scores, targets, constraints and research direction;
- `scripts/`: `download.sh`, `reproduce.sh`, `method.sh`, `baseline.sh`,
  `ablation.sh`, `evaluate*.sh`, `run.sh`.

The two experiments use the paper's two smallest budgets (Table 1, 0.1 MB and
0.4 MB columns): 200 and 1000 neural primitives per scene. The gym fixes each
budget to the reference's own memory (79,200 and 396,000 bytes per scene).
Gaussians at that memory (335 and 1677 per scene) are the equal-memory
baseline. The paper's own Gaussian counts (500 and 2000) are over budget and
only appear in the report.
