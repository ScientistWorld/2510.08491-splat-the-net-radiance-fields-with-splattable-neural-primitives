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
