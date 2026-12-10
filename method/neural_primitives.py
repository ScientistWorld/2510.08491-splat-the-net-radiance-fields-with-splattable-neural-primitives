"""Splattable neural primitives (Zhou et al., "Splat the Net", Sec. 3), batched over scenes.

Each primitive i is an ellipsoid B_i (centre x_B, scales s_B, quaternion q_B)
holding a neural density field (Eq. 5-6)

    sigma(x) = f(x_n),   x_n = (x - x_B) / ||s_B||_inf,
    f(x)     = W2 cos(omega0 (W1 x + b1)) + b2,

with view-dependent colour from degree-3 spherical harmonics. Rendering a ray
(Sec. 3.2): analytic ray/ellipsoid intersection gives the entry/exit depths
t_in, t_out; the density integral between them has the closed form of Eq. 7-8,

    S(u_out) - S(u_in) = sum_h W2_h [sin(k_h u_out + c_h) - sin(k_h u_in + c_h)] / k_h + b2 du,
    k_h = omega0 W1_h . d,

which this file evaluates through the identity
sin A - sin B = 2 cos((A + B) / 2) sin((A - B) / 2), i.e.

    integral = du * [ sum_h W2_h cos(omega0 (W1_h x_mid + b1_h)) sinc(k_h du / 2) + b2 ],

the same closed-form antiderivative difference, written so that it stays finite
when W1_h . d -> 0. The ray parameter u is arc length in the primitive's
normalised frame (u = t / ||s_B||_inf), so a given f produces the same opacity
for a small or a large primitive. The splatting kernel is Eq. 9,
alpha = 1 - exp(-max(0, integral)), and pixels are composited front to back
(Eq. 4) over the primitives the ray intersects, ordered by chord midpoint.

All parameters carry a leading scene axis S so that several independent scenes
train in one process; no parameter or loss term couples scenes.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from method.spherical_harmonics import sh_basis_degree3

NEAR = 0.05
ALPHA_MAX = 0.99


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


def sinc(x: torch.Tensor) -> torch.Tensor:
    """Unnormalised sinc sin(x)/x with a smooth value and gradient at 0."""
    small = x.abs() < 1e-3
    safe = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, 1.0 - x * x / 6.0, torch.sin(safe) / safe)


def chord(p: torch.Tensor, q: torch.Tensor):
    """Entry/exit depths of rays p + t q through the unit sphere (ellipsoid-normalised frame).

    p = R^T (origin - centre) / s, q = R^T dir / s, both [..., 3].
    Returns (t_in, t_out, hit) in world ray units.
    """
    a = (q * q).sum(-1).clamp_min(1e-12)
    t_c = -(p * q).sum(-1) / a
    p_c = p + t_c[..., None] * q
    h2 = 1.0 - (p_c * p_c).sum(-1)
    half = h2.clamp_min(1e-10).sqrt() / a.sqrt()
    t_in = (t_c - half).clamp_min(NEAR)
    t_out = t_c + half
    hit = (h2 > 0) & (t_out > t_in)
    return t_in, t_out, hit


class NeuralPrimitiveScenes(nn.Module):
    def __init__(
        self,
        centers: torch.Tensor,
        radius: torch.Tensor,
        hidden: int = 8,
        omega0: float = 30.0,
        sh_degree: int = 3,
        density: str = "neural",
        b2_init: float = 0.1,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        if density not in ("neural", "constant"):
            raise ValueError(f"unknown density type {density}")
        n_scenes, n_prims = centers.shape[:2]
        self.n_scenes, self.n_prims = n_scenes, n_prims
        self.hidden, self.omega0, self.sh_degree, self.density = hidden, float(omega0), sh_degree, density
        self.centers = nn.Parameter(centers.detach().float().cpu().clone())
        self.log_scales = nn.Parameter(radius.detach().float().cpu().log()[..., None].repeat(1, 1, 3))
        quats = torch.zeros(n_scenes, n_prims, 4)
        quats[..., 0] = 1.0
        self.quats = nn.Parameter(quats)

        def uniform(shape, bound):
            return (torch.rand(shape, generator=generator) * 2.0 - 1.0) * bound

        if density == "neural":
            # SIREN initialisation (Sec. 3.3): W1 ~ U(-1/3, 1/3), W2 ~ U(+-sqrt(6/N)/omega0);
            # biases follow nn.Linear defaults, U(+-1/sqrt(fan_in)).
            self.w1 = nn.Parameter(uniform((n_scenes, n_prims, hidden, 3), 1.0 / 3.0))
            self.b1 = nn.Parameter(uniform((n_scenes, n_prims, hidden), 1.0 / math.sqrt(3.0)))
            self.w2 = nn.Parameter(uniform((n_scenes, n_prims, hidden), math.sqrt(6.0 / hidden) / self.omega0))
        # Density offset: positive so that every primitive starts semi-transparent
        # (peak opacity 1 - exp(-2 b2) ~ 0.18 through the centre) and receives gradient.
        self.b2 = nn.Parameter(torch.full((n_scenes, n_prims), float(b2_init)))
        n_sh = (sh_degree + 1) ** 2
        self.sh_dc = nn.Parameter(torch.zeros(n_scenes, n_prims, 1, 3))
        if n_sh > 1:
            self.sh_rest = nn.Parameter(torch.zeros(n_scenes, n_prims, n_sh - 1, 3))
        else:
            self.register_parameter("sh_rest", None)

    # ------------------------------------------------------------------ helpers
    def scales(self) -> torch.Tensor:
        return self.log_scales.exp()

    def colors(self, cam_pos: torch.Tensor, active_degree: int) -> torch.Tensor:
        """Per-primitive RGB [S, P, 3] seen from camera centres cam_pos [S, 3] (3DGS convention)."""
        dirs = F.normalize(self.centers - cam_pos[:, None, :], dim=-1)
        n_active = (min(active_degree, self.sh_degree) + 1) ** 2
        basis = sh_basis_degree3(dirs)[..., :n_active]
        coeffs = self.sh_dc if self.sh_rest is None else torch.cat([self.sh_dc, self.sh_rest], dim=-2)
        rgb = (basis[..., None] * coeffs[..., :n_active, :]).sum(-2) + 0.5
        return rgb.clamp_min(0.0)

    @torch.no_grad()
    def cull(self, origins: torch.Tensor, dirs: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Indices [S, R, k] of the k nearest intersected primitives per ray (sorted front to back)."""
        scales = self.scales()
        rot = quat_to_rotmat(self.quats)
        idx_all, valid_all = [], []
        for s in range(self.n_scenes):
            rel = origins[s][:, None, :] - self.centers[s][None, :, :]
            p = torch.einsum("rpi,pij->rpj", rel, rot[s]) / scales[s][None]
            q = torch.einsum("ri,pij->rpj", dirs[s], rot[s]) / scales[s][None]
            t_in, t_out, hit = chord(p, q)
            key = torch.where(hit, 0.5 * (t_in + t_out), torch.full_like(t_in, float("inf")))
            vals, idx = torch.topk(key, k, dim=1, largest=False, sorted=True)
            idx_all.append(idx)
            valid_all.append(torch.isfinite(vals))
        return torch.stack(idx_all), torch.stack(valid_all)

    def forward(
        self,
        origins: torch.Tensor,
        dirs: torch.Tensor,
        cam_pos: torch.Tensor,
        active_degree: int,
        k: int = 64,
        background: float = 1.0,
    ) -> torch.Tensor:
        """Render rays origins/dirs [S, R, 3] (one camera per scene at cam_pos [S, 3]) -> RGB [S, R, 3]."""
        n_s, n_p = self.n_scenes, self.n_prims
        k = min(k, n_p)
        idx, valid = self.cull(origins, dirs, k)
        flat = idx + (torch.arange(n_s, device=idx.device) * n_p)[:, None, None]

        def gather(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(n_s * n_p, *t.shape[2:])[flat]

        centers = gather(self.centers)
        scales = gather(self.scales())
        rot = gather(quat_to_rotmat(self.quats))
        colors = gather(self.colors(cam_pos, active_degree))
        rel = origins[:, :, None, :] - centers
        d = dirs[:, :, None, :]
        p = torch.einsum("srki,srkij->srkj", rel, rot) / scales
        q = torch.einsum("sri,srkij->srkj", dirs, rot) / scales
        t_in, t_out, hit = chord(p, q)
        hit = hit & valid
        s_inf = scales.amax(-1)
        du = ((t_out - t_in) / s_inf).clamp_min(0.0)
        b2 = gather(self.b2)
        if self.density == "neural":
            t_mid = 0.5 * (t_in + t_out)
            x_mid = (rel + t_mid[..., None] * d) / s_inf[..., None]
            w1 = gather(self.w1)
            b1 = gather(self.b1)
            w2 = gather(self.w2)
            phase = self.omega0 * (torch.einsum("srkhc,srkc->srkh", w1, x_mid) + b1)
            freq = self.omega0 * torch.einsum("srkhc,src->srkh", w1, dirs)
            mlp = (w2 * torch.cos(phase) * sinc(0.5 * freq * du[..., None])).sum(-1)
            integral = du * (mlp + b2)
        else:
            integral = du * b2
        alpha = (1.0 - torch.exp(-integral.clamp_min(0.0))).clamp_max(ALPHA_MAX)
        alpha = torch.where(hit, alpha, torch.zeros_like(alpha))
        trans = torch.cumprod(torch.cat([torch.ones_like(alpha[..., :1]), 1.0 - alpha[..., :-1]], dim=-1), dim=-1)
        weights = alpha * trans
        final_t = trans[..., -1] * (1.0 - alpha[..., -1])
        return (weights[..., None] * colors).sum(-2) + final_t[..., None] * background

    # ------------------------------------------------------------------ export
    def scene_state(self, s: int) -> dict[str, torch.Tensor]:
        return {name: p[s].detach().float().cpu().clone() for name, p in self.named_parameters()}

    def params_per_scene(self) -> int:
        return sum(p[0].numel() for p in self.parameters())
