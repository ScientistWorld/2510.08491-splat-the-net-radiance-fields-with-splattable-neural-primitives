from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data.image_metrics import dssim_loss, full_view_images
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
    parser.add_argument("--lambda-dssim", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(args.data, map_location="cpu")
    origins = data["origins"].to(device)
    dirs = data["dirs"].to(device)
    rgb = data["rgb"].to(device)
    view_ids = data["view_ids"].to(device)
    image_size = int(data["image_size"].item())
    train_idx = torch.nonzero(data["train_mask"], as_tuple=False).squeeze(-1).to(device)
    test_idx = torch.nonzero(data["test_mask"], as_tuple=False).squeeze(-1).to(device)
    train_mask = data["train_mask"].to(device)
    train_views = torch.unique(view_ids[train_idx])
    model = GaussianPrimitiveScene(args.primitives).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        view = train_views[torch.randint(0, train_views.numel(), (1,), device=device)]
        idx = torch.nonzero((view_ids == view) & train_mask, as_tuple=False).squeeze(-1)
        pred = model(origins[idx], dirs[idx])
        mse = torch.mean((pred - rgb[idx]) ** 2)
        pred_img = full_view_images(pred, image_size)
        target_img = full_view_images(rgb[idx], image_size)
        loss = (1.0 - args.lambda_dssim) * torch.mean(torch.abs(pred_img - target_img))
        loss = loss + args.lambda_dssim * dssim_loss(pred_img, target_img)
        opt.zero_grad(set_to_none=True)
        loss.backward()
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
