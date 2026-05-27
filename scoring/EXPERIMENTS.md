# Experiment Overview

## synthetic_low_memory
Tests whether a compact primitive-based radiance-field system can reconstruct
held-out views of a bounded volumetric scene under a limited representation
budget. The experiment measures both image quality and representation size so
that better scores require improving the quality/compactness trade-off rather
than only increasing capacity.

## synthetic_high_frequency
Repeats the compact novel-view synthesis test on a procedural scene with
higher-frequency density variation. This gives future agents a second setting
where improvements must hold beyond the easiest scaled benchmark while still
respecting representation-size constraints.

## network_width_ablation
Checks whether the compact neural primitive benefits from a wider internal
density field on the same held-out view-synthesis task. The experiment is meant
to expose the quality/memory trade-off of the primitive's neural component,
rather than reward larger scenes or more primitives.
