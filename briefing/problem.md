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
