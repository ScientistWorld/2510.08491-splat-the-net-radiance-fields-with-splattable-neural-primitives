"""Train-side evaluator: Blender validation views under a fixed memory budget.

Mirrors the hidden test's interface and rules on the 10 validation views per
scene (whose images are public in ``data/downloads/blender100/<scene>.pt``), so
a method can be developed against it. Self-contained: run as
``python -I eval/train/evaluate_slice.py``.

For every registered experiment it scores the required entry
(``checkpoints/<experiment>/neural_primitives/predictions.pt``) and every other
entry at ``checkpoints/<experiment>/<entry>/predictions.pt`` from
``scenes[<scene>]["val_rgb"]`` [10, 100, 100, 3] and the bytes of
``scenes[<scene>]["state"]``. A missing/unreadable artifact, missing scene,
wrong shape, non-finite value, empty state or a state over the memory budget
fails the entry: every metric gets its worst value.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

SLICE = "train"
PRED_KEY = "val_rgb"
GT_KEY = "val_rgb"
SCENES = ("chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship")
N_VIEWS = 10
IMAGE_SIZE = 100
EXPERIMENTS = {
    "blender_low_memory": {"budget_bytes": 79_200, "required": ("neural_primitives",)},
    "blender_mid_memory": {"budget_bytes": 396_000, "required": ("neural_primitives",)},
}
WORST = {"psnr": 0.0, "ssim": 0.0}


def _window(size: int = 11, sigma: float = 1.5, channels: int = 3) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float64) - size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).float().expand(channels, 1, size, size).contiguous()


def ssim_images(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    x = pred.permute(0, 3, 1, 2).float()
    y = gt.permute(0, 3, 1, 2).float()
    w = _window()
    mx = F.conv2d(x, w, padding=5, groups=3)
    my = F.conv2d(y, w, padding=5, groups=3)
    vx = F.conv2d(x * x, w, padding=5, groups=3) - mx * mx
    vy = F.conv2d(y * y, w, padding=5, groups=3) - my * my
    cxy = F.conv2d(x * y, w, padding=5, groups=3) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return s.flatten(1).mean(1).double()


def load_targets(data_root: Path) -> dict[str, torch.Tensor]:
    out = {}
    for scene in SCENES:
        blob = torch.load(data_root / f"{scene}.pt", map_location="cpu", weights_only=True)
        rgb = blob[GT_KEY]
        if tuple(rgb.shape) != (N_VIEWS, IMAGE_SIZE, IMAGE_SIZE, 3) or rgb.dtype != torch.uint8:
            raise RuntimeError(f"validation images for {scene} malformed")
        out[scene] = rgb.double() / 255.0
    return out


def representation_bytes(state) -> int:
    if not isinstance(state, dict) or not state:
        raise ValueError("missing or empty 'state' (the stored representation)")
    total = 0
    for name, t in state.items():
        if not isinstance(t, torch.Tensor):
            raise ValueError(f"state entry {name!r} is not a tensor")
        if (t.is_floating_point() or t.is_complex()) and not torch.isfinite(t).all():
            raise ValueError(f"state entry {name!r} has non-finite values")
        total += t.numel() * t.element_size()
    if total <= 0:
        raise ValueError("state holds no data")
    return total


def as_images(pred) -> torch.Tensor:
    if not isinstance(pred, torch.Tensor) or tuple(pred.shape) != (N_VIEWS, IMAGE_SIZE, IMAGE_SIZE, 3):
        shape = tuple(pred.shape) if isinstance(pred, torch.Tensor) else type(pred).__name__
        raise ValueError(f"'{PRED_KEY}' has shape {shape}, expected {(N_VIEWS, IMAGE_SIZE, IMAGE_SIZE, 3)}")
    if pred.dtype == torch.uint8:
        return pred.double() / 255.0
    if pred.is_floating_point():
        if not torch.isfinite(pred).all():
            raise ValueError(f"'{PRED_KEY}' has non-finite values")
        return pred.double().clamp(0.0, 1.0)
    raise ValueError(f"'{PRED_KEY}' has unsupported dtype {pred.dtype}")


def evaluate(path: Path, experiment: str, budget: int, targets: dict[str, torch.Tensor]) -> tuple[dict, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("scenes"), dict):
        raise ValueError("artifact has no 'scenes' dict")
    if payload.get("experiment", experiment) != experiment:
        raise ValueError(f"artifact tagged {payload.get('experiment')!r}, found under {experiment!r}")
    per_scene = {}
    for scene in SCENES:
        entry = payload["scenes"].get(scene)
        if not isinstance(entry, dict):
            raise ValueError(f"scene {scene!r} missing")
        nbytes = representation_bytes(entry.get("state"))
        if nbytes > budget:
            raise ValueError(f"scene {scene!r}: representation uses {nbytes} bytes > budget {budget}")
        pred = as_images(entry.get(PRED_KEY))
        mse = ((pred - targets[scene]) ** 2).flatten(1).mean(1)
        psnr = (-10.0 * torch.log10(mse.clamp_min(1e-10))).mean().item()
        ssim = ssim_images(pred, targets[scene]).clamp(0.0, 1.0).mean().item()
        if not (math.isfinite(psnr) and math.isfinite(ssim)):
            raise ValueError(f"scene {scene!r}: non-finite metric")
        per_scene[scene] = {"psnr": round(psnr, 4), "ssim": round(ssim, 5), "memory_bytes": nbytes}
    return {
        "psnr": sum(v["psnr"] for v in per_scene.values()) / len(per_scene),
        "ssim": sum(v["ssim"] for v in per_scene.values()) / len(per_scene),
    }, per_scene


def entries_on_disk(checkpoints: Path, experiment: str, required: tuple[str, ...]) -> list[str]:
    found = set()
    exp_dir = checkpoints / experiment
    if exp_dir.is_dir():
        for child in exp_dir.iterdir():
            if child.is_dir() and not child.name.startswith((".", "_")) and (child / "predictions.pt").is_file():
                found.add(child.name)
    return list(required) + sorted(found - set(required))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--data-root", default=None, help="prepared scenes (default <root>/data/downloads/blender100)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    out = Path(args.out) if args.out else root / "scoring" / "scores_train.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    data_root = Path(args.data_root) if args.data_root else root / "data" / "downloads" / "blender100"
    results: dict = {"experiments": {}, "_metadata": {"slice": SLICE, "entries": {}}}
    rc = 0
    try:
        targets, target_error = load_targets(data_root), None
    except Exception as exc:
        targets, target_error, rc = None, f"{type(exc).__name__}: {exc}", 2
    for experiment, spec in EXPERIMENTS.items():
        exp_results = results["experiments"].setdefault(experiment, {"results": {}})["results"]
        for entry in entries_on_disk(root / "checkpoints", experiment, spec["required"]):
            path = root / "checkpoints" / experiment / entry / "predictions.pt"
            meta = {"path": str(path.relative_to(root))}
            try:
                if targets is None:
                    raise RuntimeError(target_error)
                metrics, per_scene = evaluate(path, experiment, spec["budget_bytes"], targets)
                meta.update({"status": "ok", "per_scene": per_scene})
            except Exception as exc:
                metrics = dict(WORST)
                meta.update({"status": "failed", "reason": f"{type(exc).__name__}: {exc}"})
                if not isinstance(exc, (FileNotFoundError, ValueError)):
                    meta["traceback"] = traceback.format_exc(limit=3)
            exp_results[entry] = metrics
            results["_metadata"]["entries"][f"{experiment}/{entry}"] = meta
            print(f"[{SLICE}] {experiment}/{entry}: {meta['status']} "
                  + " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
                  + (f" ({meta.get('reason')})" if meta["status"] != "ok" else ""), flush=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    tmp.replace(out)
    return rc


if __name__ == "__main__":
    sys.exit(main())
