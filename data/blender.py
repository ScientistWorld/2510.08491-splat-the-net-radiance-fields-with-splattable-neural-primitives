"""NeRF Synthetic (Blender) scenes at the gym's working resolution.

Shared, method-agnostic data utilities. Methods may use any of these helpers or
none of them; the evaluators never import this module.

Prepared files (written by ``python -m data.prepare_blender``) live in
``data/downloads/blender100/<scene>.pt`` and contain

* ``train_rgb``   uint8 [100, H, W, 3]  training views composited on white
* ``train_alpha`` uint8 [100, H, W]     training-view alpha (object coverage)
* ``train_c2w``   float32 [100, 4, 4]   camera-to-world matrices (NeRF/OpenGL convention)
* ``val_rgb``     uint8 [10, H, W, 3]   validation views (train-side scoring only)
* ``val_c2w``     float32 [10, 4, 4]
* ``test_c2w``    float32 [50, 4, 4]    poses of the hidden test views (no images)
* ``focal``       float  focal length in pixels at the working resolution
* ``image_size``  int    H = W

Test-view images are deliberately absent: they exist only under ``eval/test/``.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

SCENES = ("chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship")
FULL_SIZE = 800
IMAGE_SIZE = 100
TRAIN_VIEW_IDS = tuple(range(0, 100))
# Ten validation views per scene: enough for paired model selection, few enough
# that fitting on them (forbidden) gains little.
VAL_VIEW_IDS = tuple(range(0, 100, 10))
TEST_VIEW_IDS = tuple(range(0, 200, 4))

RAW_DIR = Path("data/downloads/nerf_synthetic")
PREPARED_DIR = Path("data/downloads/blender100")
SCENE_BOUND = 1.5  # all Blender objects lie inside [-1.5, 1.5]^3


def prepared_path(scene: str, root: Path | str = PREPARED_DIR) -> Path:
    return Path(root) / f"{scene}.pt"


def load_scene(scene: str, root: Path | str = PREPARED_DIR) -> dict:
    path = prepared_path(scene, root)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `bash scripts/download.sh` then `python -m data.prepare_blender`")
    return torch.load(path, map_location="cpu")


def camera_rays(c2w: torch.Tensor, image_size: int, focal: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-pixel rays for camera-to-world matrices [V, 4, 4].

    Returns origins and unit directions, both [V, H*W, 3], pixels in row-major
    order. Pixel (row i, col j) looks through its centre (j + 0.5, i + 0.5),
    which is also the centre of the 8x8 full-resolution block it averages.
    """
    c2w = c2w.float()
    device = c2w.device
    coords = torch.arange(image_size, dtype=torch.float32, device=device) + 0.5
    rows, cols = torch.meshgrid(coords, coords, indexing="ij")
    x = (cols - 0.5 * image_size) / focal
    y = -(rows - 0.5 * image_size) / focal
    cam_dirs = torch.stack([x, y, -torch.ones_like(x)], dim=-1).reshape(-1, 3)
    dirs = torch.einsum("vij,rj->vri", c2w[:, :3, :3], cam_dirs)
    dirs = torch.nn.functional.normalize(dirs, dim=-1)
    origins = c2w[:, None, :3, 3].expand_as(dirs).contiguous()
    return origins, dirs


def project_points(points: torch.Tensor, c2w: torch.Tensor, image_size: int, focal: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project world points [N, 3] into views [V, 4, 4]; returns (row, col, in_front)."""
    rot = c2w[:, :3, :3]
    cam = c2w[:, :3, 3]
    rel = points[None, :, :] - cam[:, None, :]
    pc = torch.einsum("vji,vnj->vni", rot, rel)  # R^T (x - o)
    depth = -pc[..., 2]
    in_front = depth > 1e-4
    safe = torch.where(in_front, depth, torch.ones_like(depth))
    u = focal * pc[..., 0] / safe + 0.5 * image_size
    v = -focal * pc[..., 1] / safe + 0.5 * image_size
    return v, u, in_front


@torch.no_grad()
def visual_hull_surface(
    alpha: torch.Tensor,
    c2w: torch.Tensor,
    focal: float,
    grid: int = 96,
    bound: float = SCENE_BOUND,
    threshold: float = 0.1,
) -> torch.Tensor:
    """Surface voxels of the visual hull carved from training silhouettes.

    alpha: [V, H, W] in [0, 1]. Returns voxel-centre points [M, 3].
    """
    device = alpha.device
    image_size = alpha.shape[-1]
    lin = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid * (2 * bound) - bound
    gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
    pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
    occupied = torch.ones(pts.shape[0], dtype=torch.bool, device=device)
    mask = alpha > threshold
    for start in range(0, c2w.shape[0], 10):
        rows, cols, front = project_points(pts, c2w[start : start + 10].to(device), image_size, focal)
        r = rows.floor().long()
        c = cols.floor().long()
        inside = front & (r >= 0) & (r < image_size) & (c >= 0) & (c < image_size)
        rc = r.clamp(0, image_size - 1)
        cc = c.clamp(0, image_size - 1)
        view_idx = torch.arange(rows.shape[0], device=device)[:, None].expand_as(rc) + start
        hit = mask[view_idx, rc, cc] & inside
        occupied &= hit.all(dim=0)
    occ = occupied.reshape(grid, grid, grid)
    padded = torch.nn.functional.pad(occ[None, None].float(), (1, 1, 1, 1, 1, 1))[0, 0] > 0.5
    interior = occ.clone()
    for axis in range(3):
        for shift in (1, -1):
            nb = torch.roll(padded, shifts=shift, dims=axis)[1:-1, 1:-1, 1:-1]
            interior &= nb
    surface = occ & ~interior
    return pts[surface.reshape(-1)]


@torch.no_grad()
def farthest_point_sample(points: torch.Tensor, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Farthest point sampling of n points from [M, 3] (with replacement if M < n)."""
    m = points.shape[0]
    if m == 0:
        raise ValueError("cannot sample from an empty point set")
    if m <= n:
        extra = torch.randint(0, m, (n - m,), generator=generator, device="cpu").to(points.device)
        return torch.cat([points, points[extra]], dim=0)
    first = int(torch.randint(0, m, (1,), generator=generator, device="cpu").item())
    chosen = torch.empty(n, dtype=torch.long, device=points.device)
    chosen[0] = first
    dist = ((points - points[first]) ** 2).sum(-1)
    for i in range(1, n):
        nxt = torch.argmax(dist)
        chosen[i] = nxt
        dist = torch.minimum(dist, ((points - points[nxt]) ** 2).sum(-1))
    return points[chosen]


@torch.no_grad()
def knn_rms_distance(points: torch.Tensor, k: int = 3) -> torch.Tensor:
    """sqrt(mean squared distance to the k nearest other points), as in 3DGS init."""
    d2 = torch.cdist(points, points).pow(2)
    d2.fill_diagonal_(float("inf"))
    nearest = torch.topk(d2, k=min(k, points.shape[0] - 1), largest=False).values
    return nearest.mean(dim=-1).clamp_min(1e-7).sqrt()


@torch.no_grad()
def init_points_from_silhouettes(
    scene_data: dict,
    n_points: int,
    seed: int,
    device: torch.device | str = "cpu",
    grid: int = 96,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Geometry-aware initial primitive centres from training views only.

    The paper initialises primitive centres from mesh vertices resampled to the
    primitive budget. Meshes are not part of the public dataset, so this uses
    the visual-hull surface carved from the training silhouettes, resampled to
    ``n_points`` by farthest point sampling and jittered within a voxel.
    Returns (centres [n, 3], 3-NN rms spacing [n]).
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    alpha = scene_data["train_alpha"].to(device).float() / 255.0
    c2w = scene_data["train_c2w"].to(device).float()
    surface = visual_hull_surface(alpha, c2w, float(scene_data["focal"]), grid=grid)
    if surface.shape[0] == 0:
        surface = (torch.rand(4096, 3, generator=gen) * 2 - 1).to(device) * SCENE_BOUND * 0.8
    pts = farthest_point_sample(surface, n_points, generator=gen)
    voxel = 2 * SCENE_BOUND / grid
    jitter = (torch.rand(pts.shape, generator=gen) - 0.5).to(device) * voxel
    pts = pts + jitter
    return pts, knn_rms_distance(pts)


def scene_extent(c2w: torch.Tensor) -> float:
    """3DGS ``spatial_lr_scale``: 1.1 x the max camera distance from the camera centroid."""
    centers = c2w[:, :3, 3].float()
    return float(1.1 * (centers - centers.mean(0)).norm(dim=-1).max())


def psnr_from_mse(mse: torch.Tensor) -> torch.Tensor:
    return -10.0 * torch.log10(mse.clamp_min(1e-10))


__all__ = [
    "SCENES",
    "IMAGE_SIZE",
    "TRAIN_VIEW_IDS",
    "VAL_VIEW_IDS",
    "TEST_VIEW_IDS",
    "load_scene",
    "camera_rays",
    "init_points_from_silhouettes",
    "scene_extent",
    "psnr_from_mse",
    "math",
]
