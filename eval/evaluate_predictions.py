"""Reproduction report: score prediction artifacts on the validation views -> scoring/scores.json.

Usage:
  python -m eval.evaluate_predictions [--no-budget] [--out scoring/scores.json] [paths ...]

Each artifact path must look like ``.../<experiment>/<entry>/predictions.pt``;
the experiment and entry names are taken from the path. With no paths, every
``checkpoints/**/predictions.pt`` is scored (including ``checkpoints/baselines``).
``--no-budget`` reports quality for artifacts larger than the experiment's
memory budget (used to report the paper's larger 3DGS configuration); the
ranked train/test evaluators always enforce the budget.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.train.evaluate_slice import EXPERIMENTS, WORST, evaluate, load_targets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--out", default="scoring/scores.json")
    parser.add_argument("--data-root", default="data/downloads/blender100")
    parser.add_argument("--no-budget", action="store_true")
    args = parser.parse_args()
    paths = [Path(p) for p in args.paths] or sorted(
        p for p in Path("checkpoints").rglob("predictions.pt") if not any(part.startswith("_") for part in p.parts)
    )
    targets = load_targets(Path(args.data_root))
    results: dict = {"experiments": {}, "_metadata": {"slice": "validation", "entries": {}}}
    for path in paths:
        experiment, entry = path.parent.parent.name, path.parent.name
        if experiment not in EXPERIMENTS:
            continue
        budget = 1 << 62 if args.no_budget else EXPERIMENTS[experiment]["budget_bytes"]
        try:
            metrics, per_scene = evaluate(path, experiment, budget, targets)
            max_bytes = max(v["memory_bytes"] for v in per_scene.values())
            meta = {"status": "ok", "per_scene": per_scene, "path": str(path),
                    "max_memory_bytes": max_bytes, "budget_bytes": EXPERIMENTS[experiment]["budget_bytes"],
                    "within_budget": max_bytes <= EXPERIMENTS[experiment]["budget_bytes"]}
        except Exception as exc:
            metrics, meta = dict(WORST), {"status": "failed", "reason": f"{type(exc).__name__}: {exc}", "path": str(path)}
        results["experiments"].setdefault(experiment, {"results": {}})["results"][entry] = metrics
        results["_metadata"]["entries"][f"{experiment}/{entry}"] = meta
        print(f"[report] {experiment}/{entry}: " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
