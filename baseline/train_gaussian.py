"""Train 3D Gaussian primitives (3DGS) on the Blender scenes under a fixed primitive budget.

Same protocol as the paper's 3DGS comparison at fixed memory (Sec. 4.2):
geometry-initialised centres, no densification and no opacity reset, the 3DGS
learning rates (means 1.6e-4 x extent with exponential decay, scales 5e-3,
rotations 1e-3, opacity 0.05, SH 2.5e-3 / 2.5e-3 / 20), the 3DGS loss, SH degree
raised every 1000 steps, and the 30k-iteration 3DGS schedule scaled by the same
factor as the neural method's (30k -> 4.5k).

Writes ``<out-root>/<experiment>/<entry>/predictions.pt`` in the gym's format.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from baseline.gaussian_primitives import GaussianPrimitiveScenes
from data.blender import SCENES, camera_rays, init_points_from_silhouettes, load_scene, psnr_from_mse, scene_extent
from data.image_metrics import gs_image_loss


def exp_lr(step: int, total: int, lr0: float, lr1: float) -> float:
    t = min(max(step / max(total, 1), 0.0), 1.0)
    return math.exp(math.log(lr0) * (1.0 - t) + math.log(lr1) * t)


def to_uint8(img: torch.Tensor) -> torch.Tensor:
    return (img.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu()


@torch.no_grad()
def render_views(model, c2w: torch.Tensor, image_size: int, focal: float, active_degree: int, k: int) -> torch.Tensor:
    n_s, n_v = c2w.shape[:2]
    out = []
    for v in range(n_v):
        origins, dirs = camera_rays(c2w[:, v], image_size, focal)
        rgb = model(origins, dirs, c2w[:, v, :3, 3], active_degree, k=k)
        out.append(to_uint8(rgb.reshape(n_s, image_size, image_size, 3)))
    return torch.stack(out, dim=1)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True)
    p.add_argument("--entry", default="gaussian_primitives")
    p.add_argument("--out-root", default="checkpoints/baselines")
    p.add_argument("--data-root", default=None)
    p.add_argument("--scenes", nargs="*", default=list(SCENES))
    p.add_argument("--primitives", type=int, required=True)
    p.add_argument("--sh-degree", type=int, default=3)
    p.add_argument("--steps", type=int, default=4500)
    p.add_argument("--lr-position", type=float, default=1.6e-4)
    p.add_argument("--lr-position-final", type=float, default=1.6e-6)
    p.add_argument("--lr-scale", type=float, default=5e-3)
    p.add_argument("--lr-rotation", type=float, default=1e-3)
    p.add_argument("--lr-opacity", type=float, default=0.05)
    p.add_argument("--lr-sh", type=float, default=2.5e-3)
    p.add_argument("--lambda-dssim", type=float, default=0.2)
    p.add_argument("--sh-ramp", type=int, default=1000)
    p.add_argument("--k", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    scenes = list(args.scenes)
    data = [load_scene(s) if args.data_root is None else load_scene(s, args.data_root) for s in scenes]
    image_size = int(data[0]["image_size"])
    focal = float(data[0]["focal"])
    n_s = len(scenes)
    train_c2w = torch.stack([d["train_c2w"] for d in data]).to(device)
    train_rgb = torch.stack([d["train_rgb"] for d in data]).to(device).float() / 255.0
    n_views = train_c2w.shape[1]
    rays = [camera_rays(train_c2w[s], image_size, focal) for s in range(n_s)]
    train_o = torch.stack([r[0] for r in rays])
    train_d = torch.stack([r[1] for r in rays])

    centers, spacing = [], []
    for i, d in enumerate(data):
        c, h = init_points_from_silhouettes(d, args.primitives, seed=args.seed * 1000 + i, device=device)
        centers.append(c.cpu())
        spacing.append(h.cpu())
    model = GaussianPrimitiveScenes(torch.stack(centers), torch.stack(spacing), sh_degree=args.sh_degree).to(device)

    extent = sum(scene_extent(d["train_c2w"]) for d in data) / n_s
    pos_lr0, pos_lr1 = args.lr_position * extent, args.lr_position_final * extent
    groups = [
        {"params": [model.centers], "lr": pos_lr0, "name": "position"},
        {"params": [model.log_scales], "lr": args.lr_scale},
        {"params": [model.quats], "lr": args.lr_rotation},
        {"params": [model.opacity_logits], "lr": args.lr_opacity},
        {"params": [model.sh_dc], "lr": args.lr_sh},
    ]
    if model.sh_rest is not None:
        groups.append({"params": [model.sh_rest], "lr": args.lr_sh / 20.0})
    opt = torch.optim.Adam(groups, lr=0.0, eps=1e-15)

    gen_views = torch.Generator().manual_seed(args.seed + 12345)
    perms = [torch.randperm(n_views, generator=gen_views) for _ in range(n_s)]
    cursor = 0
    log, window_mse, t0 = [], torch.zeros(n_s, device=device), time.time()
    scene_idx = torch.arange(n_s, device=device)
    print(json.dumps({"start": args.experiment, "entry": args.entry, "primitives": args.primitives,
                      "params_per_scene": model.params_per_scene(), "device": str(device)}), flush=True)
    for step in range(1, args.steps + 1):
        if cursor == n_views:
            perms = [torch.randperm(n_views, generator=gen_views) for _ in range(n_s)]
            cursor = 0
        view = torch.tensor([int(perm[cursor]) for perm in perms], device=device)
        cursor += 1
        for g in opt.param_groups:
            if g.get("name") == "position":
                g["lr"] = exp_lr(step - 1, args.steps, pos_lr0, pos_lr1)
        active = min(args.sh_degree, (step - 1) // args.sh_ramp)
        pred = model(train_o[scene_idx, view], train_d[scene_idx, view], train_c2w[scene_idx, view, :3, 3], active, k=args.k)
        pred = pred.reshape(n_s, image_size, image_size, 3)
        target = train_rgb[scene_idx, view]
        loss = gs_image_loss(pred, target, args.lambda_dssim).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            window_mse += ((pred - target) ** 2).flatten(1).mean(1)
        if step % args.log_every == 0 or step == args.steps:
            n = args.log_every if step % args.log_every == 0 else step % args.log_every
            psnrs = psnr_from_mse(window_mse / n).tolist()
            entry = {"step": step, "train_psnr": {s: round(v, 3) for s, v in zip(scenes, psnrs)},
                     "mean_train_psnr": round(sum(psnrs) / n_s, 3), "loss": float(loss.detach()),
                     "sec": round(time.time() - t0, 1)}
            log.append(entry)
            print(json.dumps(entry), flush=True)
            window_mse.zero_()
            if not math.isfinite(entry["loss"]):
                raise RuntimeError("non-finite loss")

    model.eval()
    active = min(args.sh_degree, (args.steps - 1) // args.sh_ramp)
    val_c2w = torch.stack([d["val_c2w"] for d in data]).to(device)
    test_c2w = torch.stack([d["test_c2w"] for d in data]).to(device)
    val_rgb = render_views(model, val_c2w, image_size, focal, active, args.k)
    test_rgb = render_views(model, test_c2w, image_size, focal, active, args.k)
    payload = {
        "format": "blender100-v1",
        "experiment": args.experiment,
        "entry": args.entry,
        "scenes": {
            scene: {"val_rgb": val_rgb[i], "test_rgb": test_rgb[i], "state": model.scene_state(i)}
            for i, scene in enumerate(scenes)
        },
        "config": {k: v for k, v in vars(args).items() if isinstance(v, (str, int, float, bool, list)) or v is None},
    }
    out_dir = Path(args.out_root) / args.experiment / args.entry
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "predictions.pt.tmp"
    torch.save(payload, tmp)
    tmp.replace(out_dir / "predictions.pt")
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=1) + "\n")
    print(json.dumps({"done": str(out_dir), "sec": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
