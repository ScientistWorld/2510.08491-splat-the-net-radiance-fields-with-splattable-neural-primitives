# Experiment Overview

## synthetic_low_memory
Tests whether a compact novel-view synthesis system can reconstruct held-out
views of a bounded volumetric scene under a limited representation budget. The
experiment measures image quality, structural similarity, and representation
size so that better scores require improving the quality/compactness trade-off
rather than only increasing capacity.

## synthetic_high_frequency
Repeats the compact novel-view synthesis test on a procedural scene with
higher-frequency density variation. This gives future agents a second setting
where improvements must hold beyond the easiest scaled benchmark while still
respecting representation-size constraints and structural similarity.

## network_width_ablation
Checks a controlled quality/memory trade-off between two submitted variants at
different representation capacities on the same held-out view-synthesis task.
The experiment is meant to reveal whether additional model capacity translates
to useful reconstruction quality rather than merely increasing memory use.
