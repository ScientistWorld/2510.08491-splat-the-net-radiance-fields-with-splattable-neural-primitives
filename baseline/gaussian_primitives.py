"""3D Gaussian primitives (3DGS, Kerbl et al. 2023), rendered per ray and batched over scenes.

Each primitive has a centre, scales, quaternion, opacity and degree-3 SH colour
(59 parameters, as counted in the paper). The 3DGS splatting kernel
alpha = opacity * exp(-1/2 d^2) is evaluated at the ray's point of maximum
Gaussian response (d = Mahalanobis distance of the ray to the centre), which is
the perspective-correct form of the 2D projected kernel. Primitives are
composited front to back by the depth of that point, with the 3DGS rules
alpha <= 0.99 and alpha < 1/255 skipped.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from baseline.spherical_harmonics import sh_basis_degree3

NEAR = 0.05
ALPHA_MAX = 0.99
ALPHA_MIN = 1.0 / 255.0


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], dim=-1),
            torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], dim=-1),
            torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], dim=-1),
        ],
        dim=-2,
    )


def peak_response(p: torch.Tensor, q: torch.Tensor):
    """Depth of maximum response and squared Mahalanobis distance there (p, q in the whitened frame)."""
    a = (q * q).sum(-1).clamp_min(1e-12)
    t_star = -(p * q).sum(-1) / a
    p_c = p + t_star[..., None] * q
    return t_star, (p_c * p_c).sum(-1)


class GaussianPrimitiveScenes(nn.Module):
    def __init__(self, centers: torch.Tensor, spacing: torch.Tensor, sh_degree: int = 3, init_opacity: float = 0.1) -> None:
        super().__init__()
        n_scenes, n_prims = centers.shape[:2]
        self.n_scenes, self.n_prims, self.sh_degree = n_scenes, n_prims, sh_degree
        self.centers = nn.Parameter(centers.detach().float().cpu().clone())
        self.log_scales = nn.Parameter(spacing.detach().float().cpu().log()[..., None].repeat(1, 1, 3))
        quats = torch.zeros(n_scenes, n_prims, 4)
        quats[..., 0] = 1.0
        self.quats = nn.Parameter(quats)
        logit = torch.log(torch.tensor(init_opacity / (1.0 - init_opacity)))
        self.opacity_logits = nn.Parameter(torch.full((n_scenes, n_prims), float(logit)))
        n_sh = (sh_degree + 1) ** 2
        self.sh_dc = nn.Parameter(torch.zeros(n_scenes, n_prims, 1, 3))
        if n_sh > 1:
            self.sh_rest = nn.Parameter(torch.zeros(n_scenes, n_prims, n_sh - 1, 3))
        else:
            self.register_parameter("sh_rest", None)

    def scales(self) -> torch.Tensor:
        return self.log_scales.exp()

    def colors(self, cam_pos: torch.Tensor, active_degree: int) -> torch.Tensor:
        dirs = F.normalize(self.centers - cam_pos[:, None, :], dim=-1)
        n_active = (min(active_degree, self.sh_degree) + 1) ** 2
        basis = sh_basis_degree3(dirs)[..., :n_active]
        coeffs = self.sh_dc if self.sh_rest is None else torch.cat([self.sh_dc, self.sh_rest], dim=-2)
        return ((basis[..., None] * coeffs[..., :n_active, :]).sum(-2) + 0.5).clamp_min(0.0)

    @torch.no_grad()
    def cull(self, origins: torch.Tensor, dirs: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        scales = self.scales()
        rot = quat_to_rotmat(self.quats)
        opacity = torch.sigmoid(self.opacity_logits)
        idx_all, valid_all = [], []
        for s in range(self.n_scenes):
            rel = origins[s][:, None, :] - self.centers[s][None, :, :]
            p = torch.einsum("rpi,pij->rpj", rel, rot[s]) / scales[s][None]
            q = torch.einsum("ri,pij->rpj", dirs[s], rot[s]) / scales[s][None]
            t_star, d2 = peak_response(p, q)
            alpha = opacity[s][None] * torch.exp(-0.5 * d2)
            hit = (d2 < 9.0) & (t_star > NEAR) & (alpha >= ALPHA_MIN)
            key = torch.where(hit, t_star, torch.full_like(t_star, float("inf")))
            vals, idx = torch.topk(key, k, dim=1, largest=False, sorted=True)
            idx_all.append(idx)
            valid_all.append(torch.isfinite(vals))
        return torch.stack(idx_all), torch.stack(valid_all)

    def forward(self, origins, dirs, cam_pos, active_degree: int, k: int = 128, background: float = 1.0) -> torch.Tensor:
        n_s, n_p = self.n_scenes, self.n_prims
        k = min(k, n_p)
        idx, valid = self.cull(origins, dirs, k)
        flat = idx + (torch.arange(n_s, device=idx.device) * n_p)[:, None, None]

        def gather(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(n_s * n_p, *t.shape[2:])[flat]

        centers = gather(self.centers)
        scales = gather(self.scales())
        rot = gather(quat_to_rotmat(self.quats))
        opacity = gather(torch.sigmoid(self.opacity_logits))
        colors = gather(self.colors(cam_pos, active_degree))
        rel = origins[:, :, None, :] - centers
        p = torch.einsum("srki,srkij->srkj", rel, rot) / scales
        q = torch.einsum("sri,srkij->srkj", dirs, rot) / scales
        _, d2 = peak_response(p, q)
        alpha = (opacity * torch.exp(-0.5 * d2)).clamp_max(ALPHA_MAX)
        keep = valid & (alpha >= ALPHA_MIN)
        alpha = torch.where(keep, alpha, torch.zeros_like(alpha))
        trans = torch.cumprod(torch.cat([torch.ones_like(alpha[..., :1]), 1.0 - alpha[..., :-1]], dim=-1), dim=-1)
        weights = alpha * trans
        final_t = trans[..., -1] * (1.0 - alpha[..., -1])
        return (weights[..., None] * colors).sum(-2) + final_t[..., None] * background

    def scene_state(self, s: int) -> dict[str, torch.Tensor]:
        return {name: p[s].detach().float().cpu().clone() for name, p in self.named_parameters()}

    def params_per_scene(self) -> int:
        return sum(p[0].numel() for p in self.parameters())
