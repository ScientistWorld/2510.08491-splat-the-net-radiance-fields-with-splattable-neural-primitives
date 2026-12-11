"""Convert artifacts rendered for the old 50-view validation split to the 10-view split.

The validation split shrank from views 0,2,...,98 of the original ``val``
split (50 views) to views 0,10,...,90 (10 views), so a method can gain little
by (illegally) fitting on it. Validation views are rendered only after
training and each view is rendered independently, so taking every fifth of the
old renders gives exactly the artifact a retrain would write. Only artifacts
with 50 validation renders are touched. Artifacts from runs that fit on the
validation views (the train-on-val shortcut) are retrained instead.

Usage: python scripts/hardening/slice_val.py
"""

from __future__ import annotations

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
OLD_IDS = tuple(range(0, 100, 2))
NEW_IDS = tuple(range(0, 100, 10))
PICK = [OLD_IDS.index(i) for i in NEW_IDS]


def main() -> None:
    n = 0
    for path in sorted((ROOT / "checkpoints").rglob("predictions.pt")):
        rel = path.relative_to(ROOT)
        if "_sandboxes" in rel.parts or "shortcut_train_on_val" in rel.parts:
            continue
        payload = torch.load(path, map_location="cpu", weights_only=True)
        scenes = payload.get("scenes", {})
        if not scenes or any(s["val_rgb"].shape[0] != len(OLD_IDS) for s in scenes.values()):
            continue
        for s in scenes.values():
            s["val_rgb"] = s["val_rgb"][PICK].clone()
        tmp = path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(path)
        n += 1
        print(f"[slice_val] {rel}: val_rgb -> {len(NEW_IDS)} views", flush=True)
    print(f"[slice_val] converted {n} artifacts", flush=True)


if __name__ == "__main__":
    main()
