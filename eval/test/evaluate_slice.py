"""Hidden-test evaluator: held-out Blender test views under a fixed memory budget.

Self-contained on purpose: run as ``python -I eval/test/evaluate_slice.py`` it
imports nothing from the workspace (not ``data/``, not ``eval/train/``, not
the method), so nothing outside ``eval/test/`` can change a score.

For every registered experiment it scores the required entry
(``checkpoints/<experiment>/neural_primitives/predictions.pt``) and every other
entry found at ``checkpoints/<experiment>/<entry>/predictions.pt``. All numbers
are recomputed here from raw outputs:

* predictions: ``scenes[<scene>]["test_rgb"]`` [50, 100, 100, 3] (uint8, or
  float in [0, 1]) for the 50 test poses given in the prepared data;
* memory: the bytes of every tensor in ``scenes[<scene>]["state"]`` - the
  complete stored representation that produced the predictions.

An entry fails (every metric gets its worst value) if its artifact is missing
or unreadable, a scene is missing, a prediction has the wrong shape or a
non-finite value, the state is empty or non-finite, or the state of any scene
exceeds the experiment's memory budget. ``scores_test.json`` is deleted before
scoring and always rewritten.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
GT_FILE = HERE / "gt_blender100.npz"
GT_SHA_FILE = HERE / "gt_sha256.txt"

SLICE = "test"
PRED_KEY = "test_rgb"
SCENES = ("chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship")
N_VIEWS = 50
IMAGE_SIZE = 100
# Memory budgets: float32 bytes of the reference representation at each
# operating point (200 and 1000 neural primitives x 99 parameters x 4 bytes).
EXPERIMENTS = {
    "blender_low_memory": {"budget_bytes": 79_200, "required": ("neural_primitives",)},
    "blender_mid_memory": {"budget_bytes": 396_000, "required": ("neural_primitives",)},
}
WORST = {"psnr": 0.0, "ssim": 0.0}


def _gaussian_window(size: int = 11, sigma: float = 1.5, channels: int = 3) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float64) - size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).float().expand(channels, 1, size, size).contiguous()


def ssim_per_image(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """SSIM per image (11x11 Gaussian window, sigma 1.5, zero padding) for [N, H, W, 3] in [0, 1]."""
    x = pred.permute(0, 3, 1, 2).float()
    y = gt.permute(0, 3, 1, 2).float()
    w = _gaussian_window()
    mu_x = F.conv2d(x, w, padding=5, groups=3)
    mu_y = F.conv2d(y, w, padding=5, groups=3)
    sxx = F.conv2d(x * x, w, padding=5, groups=3) - mu_x * mu_x
    syy = F.conv2d(y * y, w, padding=5, groups=3) - mu_y * mu_y
    sxy = F.conv2d(x * y, w, padding=5, groups=3) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    smap = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x * mu_x + mu_y * mu_y + c1) * (sxx + syy + c2))
    return smap.flatten(1).mean(1).double()


def load_ground_truth() -> dict[str, torch.Tensor]:
    raw = GT_FILE.read_bytes()
    expected = GT_SHA_FILE.read_text().split()[0].strip()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected:
        raise RuntimeError(f"ground truth hash mismatch ({actual} != {expected})")
    out = {}
    with np.load(io.BytesIO(raw)) as archive:
        for scene in SCENES:
            arr = archive[scene]
            if arr.shape != (N_VIEWS, IMAGE_SIZE, IMAGE_SIZE, 3) or arr.dtype != np.uint8:
                raise RuntimeError(f"ground truth for {scene} malformed: {arr.shape} {arr.dtype}")
            out[scene] = torch.from_numpy(arr.astype(np.float64) / 255.0)
    return out


def state_bytes(state) -> int:
    if not isinstance(state, dict) or len(state) == 0:
        raise ValueError("missing or empty 'state' (the stored representation)")
    total = 0
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"state entry {name!r} is not a tensor")
        if tensor.is_floating_point() or tensor.is_complex():
            if not torch.isfinite(tensor).all():
                raise ValueError(f"state entry {name!r} has non-finite values")
        total += tensor.numel() * tensor.element_size()
    if total <= 0:
        raise ValueError("state holds no data")
    return total


def prediction_images(pred) -> torch.Tensor:
    if not isinstance(pred, torch.Tensor):
        raise ValueError(f"'{PRED_KEY}' is not a tensor")
    if tuple(pred.shape) != (N_VIEWS, IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(f"'{PRED_KEY}' has shape {tuple(pred.shape)}, expected {(N_VIEWS, IMAGE_SIZE, IMAGE_SIZE, 3)}")
    if pred.dtype == torch.uint8:
        return pred.double() / 255.0
    if pred.is_floating_point():
        pred = pred.double()
        if not torch.isfinite(pred).all():
            raise ValueError(f"'{PRED_KEY}' has non-finite values")
        return pred.clamp(0.0, 1.0)
    raise ValueError(f"'{PRED_KEY}' has unsupported dtype {pred.dtype}")


def score_artifact(path: Path, experiment: str, budget: int, gt: dict[str, torch.Tensor]) -> tuple[dict, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("artifact is not a dict")
    tag = payload.get("experiment", experiment)
    if tag != experiment:
        raise ValueError(f"artifact is tagged for experiment {tag!r}, found under {experiment!r}")
    scenes = payload.get("scenes")
    if not isinstance(scenes, dict):
        raise ValueError("artifact has no 'scenes' dict")
    per_scene = {}
    for scene in SCENES:
        entry = scenes.get(scene)
        if not isinstance(entry, dict):
            raise ValueError(f"scene {scene!r} missing")
        nbytes = state_bytes(entry.get("state"))
        if nbytes > budget:
            raise ValueError(f"scene {scene!r}: representation uses {nbytes} bytes > budget {budget}")
        pred = prediction_images(entry.get(PRED_KEY))
        target = gt[scene]
        mse = ((pred - target) ** 2).flatten(1).mean(1)
        psnr = (-10.0 * torch.log10(mse.clamp_min(1e-10))).mean().item()
        ssim = ssim_per_image(pred, target).clamp(0.0, 1.0).mean().item()
        if not (math.isfinite(psnr) and math.isfinite(ssim)):
            raise ValueError(f"scene {scene!r}: non-finite metric")
        per_scene[scene] = {"psnr": round(psnr, 4), "ssim": round(ssim, 5), "memory_bytes": nbytes}
    metrics = {
        "psnr": sum(v["psnr"] for v in per_scene.values()) / len(per_scene),
        "ssim": sum(v["ssim"] for v in per_scene.values()) / len(per_scene),
    }
    return metrics, per_scene


def discover_entries(checkpoints: Path, experiment: str, required: tuple[str, ...]) -> list[str]:
    found = set()
    exp_dir = checkpoints / experiment
    if exp_dir.is_dir():
        for child in exp_dir.iterdir():
            if child.is_dir() and not child.name.startswith((".", "_")) and (child / "predictions.pt").is_file():
                found.add(child.name)
    return list(required) + sorted(found - set(required))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".", help="workspace root holding checkpoints/ and scoring/")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    out = Path(args.out) if args.out else root / "scoring" / "scores_test.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    results: dict = {"experiments": {}, "_metadata": {"slice": SLICE, "entries": {}}}
    rc = 0
    try:
        gt = load_ground_truth()
        gt_error = None
    except Exception as exc:  # gym-side failure: still write worst values
        gt, gt_error, rc = None, f"{type(exc).__name__}: {exc}", 2

    for experiment, spec in EXPERIMENTS.items():
        exp_results = results["experiments"].setdefault(experiment, {"results": {}})["results"]
        for entry in discover_entries(root / "checkpoints", experiment, spec["required"]):
            path = root / "checkpoints" / experiment / entry / "predictions.pt"
            meta = {"path": str(path.relative_to(root))}
            try:
                if gt is None:
                    raise RuntimeError(gt_error)
                metrics, per_scene = score_artifact(path, experiment, spec["budget_bytes"], gt)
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
