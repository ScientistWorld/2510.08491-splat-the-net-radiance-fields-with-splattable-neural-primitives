"""Splattable neural primitive renderer from Zhou et al., "Splat the Net"."""

from __future__ import annotations

import math

import torch
from torch import nn

from method.spherical_harmonics import sh_basis_degree3


def psnr(mse: torch.Tensor) -> torch.Tensor:
    return -10.0 * torch.log10(mse.clamp_min(1e-10))


class NeuralPrimitiveScene(nn.Module):
    def __init__(self, n_primitives: int = 12, hidden: int = 8, omega0: float = 30.0) -> None:
        super().__init__()
        self.n_primitives = n_primitives
        self.hidden = hidden
        self.omega0 = omega0
        side = math.ceil(n_primitives ** (1.0 / 3.0))
        grid = torch.stack(torch.meshgrid(*(torch.linspace(-0.55, 0.55, side),) * 3, indexing="ij"), dim=-1).reshape(-1, 3)
        centers = grid[:n_primitives] + 0.03 * torch.randn(n_primitives, 3)
        self.centers = nn.Parameter(centers)
        self.log_scales = nn.Parameter(torch.full((n_primitives, 3), -0.55))
        self.raw_quat = nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n_primitives, 1))
        self.w1 = nn.Parameter(0.18 * torch.randn(n_primitives, hidden, 3))
        self.b1 = nn.Parameter(2.0 * math.pi * torch.rand(n_primitives, hidden))
        self.w2 = nn.Parameter(0.05 * torch.randn(n_primitives, hidden))
        self.b2 = nn.Parameter(torch.full((n_primitives,), 0.02))
        self.sh_coeffs = nn.Parameter(torch.zeros(n_primitives, 16, 3))
        with torch.no_grad():
            self.sh_coeffs[:, 0, :] = 0.5

    def rotation_matrices(self) -> torch.Tensor:
        q = torch.nn.functional.normalize(self.raw_quat, dim=-1)
        w, x, y, z = q.unbind(-1)
        return torch.stack(
            [
                torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], dim=-1),
                torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], dim=-1),
                torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], dim=-1),
            ],
            dim=-2,
        )

    def forward(self, origins: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        scales = torch.nn.functional.softplus(self.log_scales) + 0.04
        rot = self.rotation_matrices()
        rel_o = origins[:, None, :] - self.centers[None, :, :]
        o_local = torch.einsum("rpi,pji->rpj", rel_o, rot)
        d_local = torch.einsum("ri,pji->rpj", dirs, rot)
        qa = ((d_local / scales) ** 2).sum(dim=-1).clamp_min(eps)
        qb = 2.0 * ((o_local * d_local) / (scales * scales)).sum(dim=-1)
        qc = ((o_local / scales) ** 2).sum(dim=-1) - 1.0
        disc = qb * qb - 4.0 * qa * qc
        hit = disc > 0.0
        sqrt_disc = disc.clamp_min(0.0).sqrt()
        t0 = (-qb - sqrt_disc) / (2.0 * qa)
        t1 = (-qb + sqrt_disc) / (2.0 * qa)
        t_in = t0.clamp_min(0.0)
        t_out = t1.clamp_min(0.0)
        hit = hit & (t_out > t_in)

        s_inf = scales.amax(dim=-1)
        o_norm = o_local / s_inf[None, :, None]
        d_norm = d_local / s_inf[None, :, None]
        wd = torch.einsum("phc,rpc->rph", self.w1, d_norm)
        wo = torch.einsum("phc,rpc->rph", self.w1, o_norm)

        def antiderivative(t: torch.Tensor) -> torch.Tensor:
            phase = self.omega0 * (t[..., None] * wd + wo + self.b1[None, :, :])
            denom = self.omega0 * wd
            denom_safe = torch.where(denom.abs() > 1e-5, denom, torch.ones_like(denom))
            sinus = torch.where(
                denom.abs() > 1e-5,
                torch.sin(phase) / denom_safe,
                t[..., None] * torch.cos(self.omega0 * (wo + self.b1[None, :, :])),
            )
            return (sinus * self.w2[None, :, :]).sum(dim=-1) + t * self.b2[None, :]

        density_integral = (antiderivative(t_out) - antiderivative(t_in)).clamp_min(0.0)
        alpha = (1.0 - torch.exp(-density_integral)).masked_fill(~hit, 0.0)
        depth = torch.where(hit, 0.5 * (t_in + t_out), torch.full_like(t_in, 1e6))
        order = torch.argsort(depth, dim=1)
        alpha = torch.gather(alpha, 1, order)
        sh = sh_basis_degree3(dirs)
        all_colors = torch.sigmoid(torch.einsum("rb,pbc->rpc", sh, self.sh_coeffs))
        colors = torch.gather(all_colors, 1, order[..., None].expand(-1, -1, 3))
        trans = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha[:, :-1] + 1e-8], dim=1), dim=1)
        rgb = (trans[..., None] * alpha[..., None] * colors).sum(dim=1)
        return rgb.clamp(0.0, 1.0)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
