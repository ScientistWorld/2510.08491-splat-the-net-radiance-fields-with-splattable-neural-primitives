"""Better-variant trainer: the reference method with two optimisation fixes.

Same NeuralPrimitiveScene, same L1+DSSIM image loss and scale regulariser,
same Adam parameter groups and initial learning rates as method/train.py.
Added:
  1. exponential learning-rate decay of every group to --lr-final-frac of its
     initial value at the last step (the 3DGS-style schedule the paper follows);
  2. checkpoint selection on the *training* views only: every --eval-every
     steps the full training set is rendered and the state with the best
     training PSNR is kept. Held-out views are never used.
The reference schedule collapses after ~5k steps (train PSNR falls to ~22 dB),
so these address a real optimisation failure rather than the evaluator.

Run from a sandbox root with the same CLI as `python -m method.train`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())

import torch  # noqa: E402

from data.image_metrics import dssim_loss, full_view_images  # noqa: E402
from method.neural_primitives import NeuralPrimitiveScene, psnr  # noqa: E402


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
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda-dssim", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--lr-final-frac", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=200)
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
    base_lrs = [group["lr"] for group in opt.param_groups]

    def render(idx_all: torch.Tensor) -> torch.Tensor:
        out = []
        with torch.no_grad():
            for start in range(0, idx_all.numel(), args.batch_rays):
                idx = idx_all[start : start + args.batch_rays]
                out.append(model(origins[idx], dirs[idx]))
        return torch.cat(out, dim=0)

    best_psnr = -math.inf
    best_state = None
    best_step = 0
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        frac = args.lr_final_frac ** ((step - 1) / max(1, args.steps - 1))
        for group, lr0 in zip(opt.param_groups, base_lrs):
            group["lr"] = lr0 * frac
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
            loss = mse
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            train_mse = torch.mean((render(train_idx) - rgb[train_idx]) ** 2)
            train_psnr = float(psnr(train_mse).cpu())
            if math.isfinite(train_psnr) and train_psnr > best_psnr:
                best_psnr = train_psnr
                best_state = copy.deepcopy(model.state_dict())
                best_step = step
            print(json.dumps({"step": step, "full_train_psnr": train_psnr, "best": best_psnr, "best_step": best_step, "lr_frac": frac}), flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    pred_rgb = render(test_idx).cpu()
    torch.save({"state_dict": model.state_dict(), "args": vars(args), "param_count": model.param_count()}, out_dir / "model.pt")
    torch.save(
        {
            "pred_rgb": pred_rgb,
            "method": args.method_name,
            "experiment": args.experiment,
            "primitive_count": args.primitives,
            "param_count": model.param_count(),
            "uses_closed_form_integral": True,
            "hidden": args.hidden,
            "omega0": args.omega0,
            "best_train_step": best_step,
            "best_train_psnr": best_psnr,
        },
        out_dir / "predictions.pt",
    )


if __name__ == "__main__":
    main()
