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
