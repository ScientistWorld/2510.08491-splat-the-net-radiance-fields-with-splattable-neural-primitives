# Problem Definition

The task is novel-view synthesis under a memory budget. For each of the eight
NeRF Synthetic (Blender) scenes (chair, drums, ficus, hotdog, lego, materials,
mic, ship) a system gets 100 posed RGBA training views at 100x100 pixels
(each pixel is the average of an 8x8 block of the original 800x800 image,
composited on a white background). It must build a scene representation that
fits in a fixed number of bytes and render held-out views from that
representation.

There are two experiments, which differ only in the budget:

| experiment | budget per scene | weight |
|---|---|---|
| `blender_low_memory` | 79,200 bytes | 0.6 |
| `blender_mid_memory` | 396,000 bytes | 0.4 |

The budget is counted from the tensors the method saves as its scene state
(`numel x element size`, summed). The state must be the complete
representation the renders come from; renders are not allowed to use anything
else (training images, caches, extra networks).

Data available to the method (`data/downloads/blender100/<scene>.pt`, built by
`python -m data.prepare_blender`):

- `train_c2w`, `train_rgb`, `train_alpha`: the 100 training views, used for
  fitting;
- `val_c2w`, `val_rgb`: 50 validation views (every second view of the
  original `val` split), used for model selection and reporting;
- `test_c2w`: camera poses of the 50 hidden test views (every fourth view of
  the original `test` split); their images are not in the method's data.

Cameras follow the NeRF/OpenGL convention (camera looks down -z, y up); the
focal length in pixels is in `focal`, and pixel centres are at +0.5.
