# Problem Definition

The task is novel-view synthesis from posed RGB observations of a bounded
volumetric scene. A submitted system receives camera rays and RGB targets for
the training views, then writes held-out RGB predictions for the provided test
views in the standard artifact format.

The benchmark emphasizes reconstruction quality under a compact representation
budget. A successful submission improves held-out image fidelity while reporting
the actual size of the representation it used. It must respect the saved
train/test masks and must not use held-out target colors for training, model
selection, or early stopping.

This reproduction uses deterministic procedurally generated volumetric scenes as
the minimum benchmark. Larger future extensions can replace these with standard
novel-view synthesis datasets while preserving the same artifact-based
evaluation interface.
