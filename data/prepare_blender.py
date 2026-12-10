"""Downsample the NeRF Synthetic train/val views to the gym's working resolution.

Reads the raw 800x800 RGBA PNGs fetched by ``scripts/download.sh`` and writes
``data/downloads/blender100/<scene>.pt`` (see ``data/blender.py``). Each 8x8
block is averaged in premultiplied-alpha space and composited on a white
background, the standard Blender evaluation protocol. Only test-view *poses*
are written; test images are never read here.

Usage: python -m data.prepare_blender [--scenes lego ship ...] [--force]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data.blender import FULL_SIZE, IMAGE_SIZE, PREPARED_DIR, RAW_DIR, SCENES, TEST_VIEW_IDS, TRAIN_VIEW_IDS, VAL_VIEW_IDS


def load_rgba_downsampled(path: Path, factor: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (rgb on white, alpha) as float64 arrays at 1/factor resolution."""
    img = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float64) / 255.0
    if img.shape[0] != FULL_SIZE or img.shape[1] != FULL_SIZE:
        raise ValueError(f"{path}: expected {FULL_SIZE}x{FULL_SIZE}, got {img.shape}")
    alpha = img[..., 3:4]
    premult = np.concatenate([img[..., :3] * alpha, alpha], axis=-1)
    h = FULL_SIZE // factor
    blocks = premult.reshape(h, factor, h, factor, 4).mean(axis=(1, 3))
    rgb = blocks[..., :3] + (1.0 - blocks[..., 3:4])
    return rgb, blocks[..., 3]


def to_uint8(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8))


def frame_map(meta: dict) -> dict[int, list]:
    out = {}
    for frame in meta["frames"]:
        idx = int(Path(frame["file_path"]).name.split("_")[-1])
        out[idx] = frame["transform_matrix"]
    return out


def prepare_scene(scene: str, raw_root: Path, out_root: Path, force: bool) -> Path:
    out = out_root / f"{scene}.pt"
    if out.exists() and not force:
        return out
    factor = FULL_SIZE // IMAGE_SIZE
    root = raw_root / scene
    metas = {split: json.loads((root / f"transforms_{split}.json").read_text()) for split in ("train", "val", "test")}
    angle = float(metas["train"]["camera_angle_x"])
    focal = 0.5 * IMAGE_SIZE / math.tan(0.5 * angle)
    payload: dict = {"scene": scene, "image_size": IMAGE_SIZE, "focal": focal, "camera_angle_x": angle}
    for split, ids, with_images in (
        ("train", TRAIN_VIEW_IDS, True),
        ("val", VAL_VIEW_IDS, True),
        ("test", TEST_VIEW_IDS, False),
    ):
        frames = frame_map(metas[split])
        payload[f"{split}_c2w"] = torch.tensor([frames[i] for i in ids], dtype=torch.float32)
        payload[f"{split}_view_ids"] = torch.tensor(ids, dtype=torch.long)
        if not with_images:
            continue
        rgbs, alphas = [], []
        for i in ids:
            rgb, alpha = load_rgba_downsampled(root / split / f"r_{i}.png", factor)
            rgbs.append(to_uint8(rgb))
            alphas.append(to_uint8(alpha))
        payload[f"{split}_rgb"] = torch.stack(rgbs)
        if split == "train":
            payload["train_alpha"] = torch.stack(alphas)
    out_root.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="*", default=list(SCENES))
    parser.add_argument("--raw", default=str(RAW_DIR))
    parser.add_argument("--out", default=str(PREPARED_DIR))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for scene in args.scenes:
        path = prepare_scene(scene, Path(args.raw), Path(args.out), args.force)
        print(f"prepared {scene}: {path}", flush=True)


if __name__ == "__main__":
    main()
