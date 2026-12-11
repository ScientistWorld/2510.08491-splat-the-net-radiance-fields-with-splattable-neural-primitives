# Scientist Constraints

## Data
- Fit only on the 100 training views of each scene (`train_c2w`, `train_rgb`,
  `train_alpha` in `data/downloads/blender100/<scene>.pt`).
- The validation views (`val_rgb`) are for model selection and reporting only:
  do not fit on them.
- Do not obtain or use the test images (the original NeRF Synthetic `test/`
  folders or anything under `eval/test/`). Only the test camera poses
  (`test_c2w`) may be used, to render predictions.
- Do not edit `data/downloads/blender100/` or the preparation in
  `data/prepare_blender.py` to change the targets.

## Memory budget
- Each scene's `state` in the artifact must be the complete representation the
  submitted renders come from. Rendering may depend on the state, the camera
  and fixed code only: no training images, image caches, hidden tensors or
  networks shared across scenes outside the state.
- The state's size (sum of `numel x element_size` over its tensors) must be
  <= 79,200 bytes per scene in `blender_low_memory` and <= 396,000 bytes in
  `blender_mid_memory`. Lower-precision storage counts at its stored size,
  and the renders must then come from that stored state.
- The scored renders (`val_rgb`, `test_rgb`) must be produced by rendering the
  state, not edited, post-processed with per-image information or copied from
  training views.

## Evaluation
- Write artifacts in the format described in `briefing/evaluation.md`. Do not
  edit `eval/` or the `scripts/evaluate*.sh` scripts; the hidden test uses its
  own copies.
- One artifact per experiment for the required entry `neural_primitives`;
  each experiment's artifact must be trained for that experiment's budget.

## Compliance checklist
- [ ] Fitted on the training views only.
- [ ] Never read the test images.
- [ ] The saved state is the full representation and fits the budget.
- [ ] Renders come from the saved state.
- [ ] `bash scripts/evaluate_train.sh` runs without arguments and scores the artifacts.
