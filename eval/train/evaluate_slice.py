from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


DEFAULT_DATASETS = {
    "synthetic_low_memory": Path("data/generated/synthetic_low_memory.pt"),
    "synthetic_high_frequency": Path("data/generated/synthetic_high_frequency.pt"),
    "network_width_ablation": Path("data/generated/synthetic_low_memory.pt"),
}

SLICE = "train"
SPLIT_SEED = 251008491


def load_targets(data_path: Path) -> torch.Tensor:
    data = torch.load(data_path, map_location="cpu")
    test_idx = torch.nonzero(data["test_mask"], as_tuple=False).squeeze(-1)
    return data["rgb"][test_idx].float().clamp(0.0, 1.0)


def slice_indices(n_items: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    perm = torch.randperm(n_items, generator=generator)
    midpoint = n_items // 2
    return torch.sort(perm[:midpoint]).values


def compute_metrics(path: Path, target: torch.Tensor, payload: dict | None = None) -> dict[str, float]:
    if payload is None:
        payload = torch.load(path, map_location="cpu")
    pred = payload["pred_rgb"].float().clamp(0.0, 1.0)
    if pred.shape != target.shape:
        raise ValueError(f"{path} predictions have shape {tuple(pred.shape)} but expected {tuple(target.shape)}")
    idx = slice_indices(target.shape[0])
    pred_slice = pred[idx]
    target_slice = target[idx]
    mse = torch.mean((pred_slice - target_slice) ** 2).item()
    psnr = -10.0 * torch.log10(torch.tensor(max(mse, 1e-10))).item()
    return {
        "psnr": psnr,
        "mse": mse,
        "primitive_count": float(payload["primitive_count"]),
        "param_count": float(payload["param_count"]),
        "memory_mb": float(payload["param_count"]) * 4.0 / 1_000_000.0,
        "closed_form_integral": 1.0 if payload.get("uses_closed_form_integral", False) else 0.0,
    }


def reference_metrics(path: Path) -> dict[str, set[str]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return {
        name: set(exp.get("metrics", {}).keys())
        for name, exp in data.get("experiments", {}).items()
        if isinstance(exp, dict)
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", default="scoring/scores_train.json")
    parser.add_argument("--reference", default="scoring/reference.json")
    args = parser.parse_args()

    loaded = [(Path(item), torch.load(item, map_location="cpu")) for item in args.inputs]
    experiments = {payload.get("experiment", "synthetic_low_memory") for _, payload in loaded}
    target_cache: dict[str, torch.Tensor] = {}
    results: dict[str, object] = {
        "experiments": {},
        "_metadata": {
            "slice": SLICE,
            "split_seed": SPLIT_SEED,
            "sources": [],
        },
    }
    data_override = Path(args.data) if args.data else None
    metric_filter = reference_metrics(Path(args.reference))

    for path, payload in loaded:
        experiment = payload.get("experiment", "synthetic_low_memory")
        method = payload["method"]
        if experiment not in target_cache:
            if data_override is not None and len(experiments) == 1:
                data_path = data_override
            else:
                data_path = DEFAULT_DATASETS.get(experiment)
                if data_path is None:
                    raise ValueError(f"No default target dataset registered for experiment '{experiment}'")
            target_cache[experiment] = load_targets(data_path)
        experiments_out = results["experiments"]
        assert isinstance(experiments_out, dict)
        experiments_out.setdefault(experiment, {"results": {}})
        metrics = compute_metrics(path, target_cache[experiment], payload)
        allowed = metric_filter.get(experiment)
        if allowed:
            metrics = {key: value for key, value in metrics.items() if key in allowed}
        experiments_out[experiment]["results"][method] = metrics
        metadata = results["_metadata"]
        assert isinstance(metadata, dict)
        metadata["sources"].append(
            {
                "slice": SLICE,
                "experiment": experiment,
                "method": method,
                "path": str(path),
            }
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
