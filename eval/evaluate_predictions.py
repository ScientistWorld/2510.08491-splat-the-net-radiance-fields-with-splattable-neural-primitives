from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def load_targets(data_path: Path) -> torch.Tensor:
    data = torch.load(data_path, map_location="cpu")
    test_idx = torch.nonzero(data["test_mask"], as_tuple=False).squeeze(-1)
    return data["rgb"][test_idx].float().clamp(0.0, 1.0)


def compute_metrics(path: Path, target: torch.Tensor) -> dict[str, float]:
    payload = torch.load(path, map_location="cpu")
    pred = payload["pred_rgb"].float().clamp(0.0, 1.0)
    if pred.shape != target.shape:
        raise ValueError(f"{path} predictions have shape {tuple(pred.shape)} but expected {tuple(target.shape)}")
    mse = torch.mean((pred - target) ** 2).item()
    psnr = -10.0 * torch.log10(torch.tensor(max(mse, 1e-10))).item()
    return {
        "psnr": psnr,
        "mse": mse,
        "primitive_count": float(payload["primitive_count"]),
        "param_count": float(payload["param_count"]),
        "closed_form_integral": 1.0 if payload.get("uses_closed_form_integral", False) else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--data", default="data/generated/synthetic_views.pt")
    parser.add_argument("--out", default="scoring/scores.json")
    args = parser.parse_args()
    target = load_targets(Path(args.data))
    results: dict[str, dict[str, dict[str, float]]] = {"experiments": {"synthetic_low_memory": {"results": {}}}}
    for item in args.inputs:
        path = Path(item)
        payload = torch.load(path, map_location="cpu")
        results["experiments"]["synthetic_low_memory"]["results"][payload["method"]] = compute_metrics(path, target)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
