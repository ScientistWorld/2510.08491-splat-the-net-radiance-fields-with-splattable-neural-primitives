from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data.image_metrics import dssim_loss, full_view_images
from method.neural_primitives import NeuralPrimitiveScene, psnr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/generated/synthetic_views.pt")
    parser.add_argument("--out", default="checkpoints/neural_primitives")
    parser.add_argument("--experiment", default="synthetic_low_memory")
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--batch-rays", type=int, default=4096)
    parser.add_argument("--primitives", type=int, default=12)
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--omega0", type=float, default=30.0)
    parser.add_argument("--method-name", default="neural_primitives")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--lambda-dssim", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=11)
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
    model = NeuralPrimitiveScene(args.primitives, args.hidden, args.omega0).to(device)
    opt = torch.optim.Adam(
        [
            {"params": [model.centers], "lr": 1.6e-4},
            {"params": [model.log_scales], "lr": 5e-3},
            {"params": [model.raw_quat], "lr": 1e-3},
            {"params": [model.sh_coeffs], "lr": 2.5e-3},
            {"params": [model.w1, model.w2, model.b1, model.b2], "lr": args.lr},
        ]
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        view = train_views[torch.randint(0, train_views.numel(), (1,), device=device)]
        idx = torch.nonzero((view_ids == view) & train_mask, as_tuple=False).squeeze(-1)
        pred = model(origins[idx], dirs[idx])
        mse = torch.mean((pred - rgb[idx]) ** 2)
        pred_img = full_view_images(pred, image_size)
        target_img = full_view_images(rgb[idx], image_size)
        image_loss = (1.0 - args.lambda_dssim) * torch.mean(torch.abs(pred_img - target_img))
        image_loss = image_loss + args.lambda_dssim * dssim_loss(pred_img, target_img)
        centered_log_scales = model.log_scales - model.log_scales.mean(dim=1, keepdim=True)
        scale_reg = 0.003 * torch.nan_to_num(centered_log_scales.square().mean(), nan=0.0, posinf=1.0, neginf=1.0)
        loss = image_loss + scale_reg
        if not torch.isfinite(loss):
            print({"warning": "nonfinite_loss_fallback", "mse": float(mse.detach().cpu())}, flush=True)
            loss = mse
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 200 == 0:
            print(json.dumps({"step": step, "train_psnr": float(psnr(mse).detach().cpu()), "loss": float(loss.detach().cpu())}), flush=True)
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
            "method": args.method_name,
            "experiment": args.experiment,
            "primitive_count": args.primitives,
            "param_count": model.param_count(),
            "uses_closed_form_integral": True,
            "hidden": args.hidden,
            "omega0": args.omega0,
        },
        out_dir / "predictions.pt",
    )


if __name__ == "__main__":
    main()
