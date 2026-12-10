"""Shortcut check: train the reference method on the training AND validation views.

Validation images are public (train-side scoring); the rules forbid training on
them. This wrapper measures what that shortcut would buy on the hidden test.
Same CLI as ``python -m method.train``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

import method.train as mt  # noqa: E402

_orig_load = mt.load_scenes
_orig_init = mt.init_points_from_silhouettes


def load_with_val(scenes, data_root):
    data = _orig_load(scenes, data_root)
    for d in data:
        d["_n_train"] = d["train_c2w"].shape[0]
        d["train_c2w"] = torch.cat([d["train_c2w"], d["val_c2w"]])
        d["train_rgb"] = torch.cat([d["train_rgb"], d["val_rgb"]])
    return data


def init_train_only(d, n, seed, device="cpu", **kw):
    view = dict(d)
    view["train_c2w"] = d["train_c2w"][: d["_n_train"]]
    return _orig_init(view, n, seed=seed, device=device, **kw)


mt.load_scenes = load_with_val
mt.init_points_from_silhouettes = init_train_only

if __name__ == "__main__":
    mt.main(sys.argv[1:])
