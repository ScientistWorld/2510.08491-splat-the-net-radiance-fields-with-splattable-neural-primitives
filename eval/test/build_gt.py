"""Build the hidden-test ground truth ``eval/test/gt_blender100.npz`` from the raw test PNGs.

Reads ``eval/test/downloads/nerf_synthetic/<scene>/test/r_<i>.png`` for the 50
test views i = 0, 4, ..., 196 (fetched by ``scripts/download.sh``), averages
each 8x8 block in premultiplied-alpha space, composites on white (identical to
``data/prepare_blender.py``), stores uint8 [50, 100, 100, 3] per scene and
writes the archive's SHA-256 to ``eval/test/gt_sha256.txt``.

Usage: python -I eval/test/build_gt.py [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
RAW = HERE / "downloads" / "nerf_synthetic"
OUT = HERE / "gt_blender100.npz"
SHA = HERE / "gt_sha256.txt"
SCENES = ("chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship")
VIEW_IDS = tuple(range(0, 200, 4))
FULL_SIZE, IMAGE_SIZE = 800, 100


def load_rgb_downsampled(path: Path, factor: int) -> np.ndarray:
    img = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float64) / 255.0
    if img.shape[0] != FULL_SIZE or img.shape[1] != FULL_SIZE:
        raise ValueError(f"{path}: expected {FULL_SIZE}x{FULL_SIZE}, got {img.shape}")
    alpha = img[..., 3:4]
    premult = np.concatenate([img[..., :3] * alpha, alpha], axis=-1)
    h = FULL_SIZE // factor
    blocks = premult.reshape(h, factor, h, factor, 4).mean(axis=(1, 3))
    rgb = blocks[..., :3] + (1.0 - blocks[..., 3:4])
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if OUT.exists() and SHA.exists() and not args.force:
        print(f"{OUT} exists; pass --force to rebuild")
        return 0
    arrays = {}
    for scene in SCENES:
        arrays[scene] = np.stack(
            [load_rgb_downsampled(RAW / scene / "test" / f"r_{i}.png", FULL_SIZE // IMAGE_SIZE) for i in VIEW_IDS]
        )
    arrays["view_ids"] = np.asarray(VIEW_IDS, dtype=np.int64)
    np.savez_compressed(OUT, **arrays)
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    SHA.write_text(f"{digest}  gt_blender100.npz\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB) sha256={digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
