"""Train splattable neural primitives on the Blender scenes under a fixed primitive budget.

Protocol (paper Sec. 3.3, 4.2 and App. B, scaled): primitive centres initialised
from scene geometry and no densification (the paper's fixed-budget protocol),
Adam with the paper's learning rates (MLP 1e-3, means 1.6e-4 x scene extent
with 3DGS exponential decay, scales 5e-3, quaternions 1e-3, SH 2.5e-3), the 3DGS
image loss (0.8 L1 + 0.2 D-SSIM) on one full training image per step, the
anisotropy regulariser (std of the scale-vector components), SH degree raised
every 1000 steps as in 3DGS, and the paper's 100k-iteration schedule scaled to
15k. All scenes of an experiment train in one process with independent
parameters (the loss is a sum over scenes and Adam is element-wise).

Writes ``<out-root>/<experiment>/<entry>/predictions.pt``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from data.blender import SCENES, camera_rays, init_points_from_silhouettes, load_scene, psnr_from_mse, scene_extent
from data.image_metrics import gs_image_loss
from method.neural_primitives import NeuralPrimitiveScenes


def exp_lr(step: int, total: int, lr0: float, lr1: float) -> float:
    t = min(max(step / max(total, 1), 0.0), 1.0)
    return math.exp(math.log(lr0) * (1.0 - t) + math.log(lr1) * t)


def load_scenes(scenes: list[str], data_root: str | None):
    data = [load_scene(s) if data_root is None else load_scene(s, data_root) for s in scenes]
    return data


def to_uint8(img: torch.Tensor) -> torch.Tensor:
    return (img.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu()


@torch.no_grad()
def render_views(model, c2w: torch.Tensor, image_size: int, focal: float, active_degree: int, k: int) -> torch.Tensor:
    """Render views c2w [S, V, 4, 4] -> uint8 [S, V, H, W, 3]."""
    n_s, n_v = c2w.shape[:2]
    out = []
    for v in range(n_v):
        origins, dirs = camera_rays(c2w[:, v], image_size, focal)
        rgb = model(origins, dirs, c2w[:, v, :3, 3], active_degree, k=k)
        out.append(to_uint8(rgb.reshape(n_s, image_size, image_size, 3)))
    return torch.stack(out, dim=1)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True)
    p.add_argument("--entry", default="neural_primitives")
    p.add_argument("--out-root", default="checkpoints")
    p.add_argument("--data-root", default=None)
    p.add_argument("--scenes", nargs="*", default=list(SCENES))
    p.add_argument("--primitives", type=int, required=True)
    p.add_argument("--hidden", type=int, default=8)
    p.add_argument("--omega0", type=float, default=30.0)
    p.add_argument("--sh-degree", type=int, default=3)
    p.add_argument("--density", choices=["neural", "constant"], default="neural")
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--lr-mlp", type=float, default=1e-3)
    p.add_argument("--lr-position", type=float, default=1.6e-4)
    p.add_argument("--lr-position-final", type=float, default=1.6e-6)
    p.add_argument("--lr-scale", type=float, default=5e-3)
    p.add_argument("--lr-rotation", type=float, default=1e-3)
    p.add_argument("--lr-sh", type=float, default=2.5e-3)
    p.add_argument("--lambda-dssim", type=float, default=0.2)
    p.add_argument("--lambda-scale-reg", type=float, default=0.01)
    p.add_argument("--b2-init", type=float, default=0.1)
    p.add_argument("--radius-mult", type=float, default=1.0)
    p.add_argument("--sh-ramp", type=int, default=1000)
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--device", default=None)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    scenes = list(args.scenes)
    data = load_scenes(scenes, args.data_root)
    image_size = int(data[0]["image_size"])
    focal = float(data[0]["focal"])
    n_s = len(scenes)

    train_c2w = torch.stack([d["train_c2w"] for d in data]).to(device)
    train_rgb = torch.stack([d["train_rgb"] for d in data]).to(device).float() / 255.0
    n_views = train_c2w.shape[1]
    rays = [camera_rays(train_c2w[s], image_size, focal) for s in range(n_s)]
    train_o = torch.stack([r[0] for r in rays])  # [S, V, R, 3]
    train_d = torch.stack([r[1] for r in rays])

    centers, spacing = [], []
    for i, d in enumerate(data):
        c, h = init_points_from_silhouettes(d, args.primitives, seed=args.seed * 1000 + i, device=device)
        centers.append(c.cpu())
        spacing.append(h.cpu())
    gen = torch.Generator().manual_seed(args.seed)
    model = NeuralPrimitiveScenes(
        torch.stack(centers),
        torch.stack(spacing) * args.radius_mult,
        hidden=args.hidden,
        omega0=args.omega0,
        sh_degree=args.sh_degree,
        density=args.density,
        b2_init=args.b2_init,
        generator=gen,
    ).to(device)

    extent = sum(scene_extent(d["train_c2w"]) for d in data) / n_s
    pos_lr0, pos_lr1 = args.lr_position * extent, args.lr_position_final * extent
    mlp_params = [model.b2] + ([model.w1, model.b1, model.w2] if args.density == "neural" else [])
    groups = [
        {"params": [model.centers], "lr": pos_lr0, "name": "position"},
        {"params": [model.log_scales], "lr": args.lr_scale},
        {"params": [model.quats], "lr": args.lr_rotation},
        {"params": [model.sh_dc], "lr": args.lr_sh},
        {"params": mlp_params, "lr": args.lr_mlp},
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
        origins = train_o[scene_idx, view]
        dirs = train_d[scene_idx, view]
        cam = train_c2w[scene_idx, view, :3, 3]
        target = train_rgb[scene_idx, view]
        pred = model(origins, dirs, cam, active, k=args.k).reshape(n_s, image_size, image_size, 3)
        loss_img = gs_image_loss(pred, target, args.lambda_dssim)
        scales = model.scales()
        reg = scales.std(dim=-1).mean(dim=-1)
        loss = (loss_img + args.lambda_scale_reg * reg).sum()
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
