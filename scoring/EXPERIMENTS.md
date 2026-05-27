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
