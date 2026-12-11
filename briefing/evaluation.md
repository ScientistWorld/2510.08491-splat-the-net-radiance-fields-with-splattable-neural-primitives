# Evaluation

A method writes one artifact per experiment and entry name:

```
checkpoints/<experiment>/<entry>/predictions.pt      # torch.save of a plain dict
{
  "format": "blender100-v1",
  "experiment": "<experiment>",
  "entry": "<entry>",
  "scenes": {
    "<scene>": {
      "val_rgb":  uint8 [10, 100, 100, 3]  (or float in [0, 1]),
      "test_rgb": uint8 [50, 100, 100, 3]  (or float in [0, 1]),
      "state":    {name: tensor, ...}      # the complete scene representation
    }, ...                                 # all 8 scenes
  }
}
```

The required entry is `neural_primitives` in both experiments; other entry
names next to it are scored too. Artifacts are loaded with
`torch.load(weights_only=True)`, so they may only hold tensors and plain
Python containers.

Scoring (`eval/`, which never imports method code):

- **psnr**: per-image PSNR against the ground truth, averaged over the views
  (50 hidden test views, 10 validation views), then over the 8 scenes
  (higher is better; coefficient 1.0).
- **ssim**: per-image SSIM (11x11 Gaussian window, sigma 1.5), averaged the
  same way (higher is better; coefficient 0.5).
- **memory constraint**: the bytes of every scene's `state` must not exceed
  the experiment's budget (79,200 / 396,000 bytes). An artifact over budget
  fails.

An artifact that is missing, cannot be loaded, is tagged with another
experiment, lacks a scene, has wrong shapes or non-finite values, has an empty
state or exceeds the budget gets the worst value in every metric (psnr 0,
ssim 0). The evaluator recomputes every number from the images; scores written
by the method are ignored.

Commands (no arguments; they score every entry under `checkpoints/`):

```bash
bash scripts/evaluate_train.sh    # validation views -> scoring/scores_train.json
bash scripts/evaluate.sh [paths]  # validation report -> scoring/scores.json
```

The ranked score uses the hidden test views (`test_rgb`) and the same rules.
