from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from baseline.gaussian_primitives import GaussianPrimitiveScene


def psnr(mse: torch.Tensor) -> torch.Tensor:
    return -10.0 * torch.log10(mse.clamp_min(1e-10))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/generated/synthetic_views.pt")
    parser.add_argument("--out", default="checkpoints/gaussian_primitives")
    parser.add_argument("--experiment", default="synthetic_low_memory")
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--batch-rays", type=int, default=4096)
    parser.add_argument("--primitives", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(args.data, map_location="cpu")
    origins = data["origins"].to(device)
    dirs = data["dirs"].to(device)
    rgb = data["rgb"].to(device)
    train_idx = torch.nonzero(data["train_mask"], as_tuple=False).squeeze(-1).to(device)
    test_idx = torch.nonzero(data["test_mask"], as_tuple=False).squeeze(-1).to(device)
    model = GaussianPrimitiveScene(args.primitives).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        idx = train_idx[torch.randint(0, train_idx.numel(), (args.batch_rays,), device=device)]
        pred = model(origins[idx], dirs[idx])
        mse = torch.mean((pred - rgb[idx]) ** 2)
        opt.zero_grad(set_to_none=True)
        mse.backward()
        opt.step()
        if step % 200 == 0:
            print(json.dumps({"step": step, "baseline_train_psnr": float(psnr(mse).detach().cpu())}), flush=True)
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, test_idx.numel(), args.batch_rays):
            idx = test_idx[start : start + args.batch_rays]
            preds.append(model(origins[idx], dirs[idx]).cpu())
    pred_rgb = torch.cat(preds, dim=0)
    torch.save({"state_dict": model.state_dict(), "args": vars(args), "param_count": model.param_count()}, out_dir / "model.pt")
    torch.save(
        {
            "pred_rgb": pred_rgb,
            "target_rgb": rgb[test_idx].detach().cpu(),
            "method": "gaussian_primitives",
            "experiment": args.experiment,
            "primitive_count": args.primitives,
            "param_count": model.param_count(),
            "uses_closed_form_integral": False,
        },
        out_dir / "predictions.pt",
    )


if __name__ == "__main__":
    main()
