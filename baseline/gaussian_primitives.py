from __future__ import annotations

import math

import torch
from torch import nn

from data.spherical_harmonics import sh_basis_degree3


class GaussianPrimitiveScene(nn.Module):
    def __init__(self, n_primitives: int = 20) -> None:
        super().__init__()
        self.n_primitives = n_primitives
        side = math.ceil(n_primitives ** (1.0 / 3.0))
        grid = torch.stack(torch.meshgrid(*(torch.linspace(-0.6, 0.6, side),) * 3, indexing="ij"), dim=-1).reshape(-1, 3)
        self.centers = nn.Parameter(grid[:n_primitives] + 0.03 * torch.randn(n_primitives, 3))
        self.log_scales = nn.Parameter(torch.full((n_primitives, 3), -1.05))
        self.raw_quat = nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n_primitives, 1))
        self.density_logits = nn.Parameter(torch.zeros(n_primitives))
        self.sh_coeffs = nn.Parameter(torch.zeros(n_primitives, 16, 3))
        with torch.no_grad():
            self.sh_coeffs[:, 0, :] = 0.5

    def forward(self, origins: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
        scales = torch.nn.functional.softplus(self.log_scales) + 0.03
        rel = origins[:, None, :] - self.centers[None, :, :]
        inv_var = 1.0 / (scales * scales)
        a = (dirs[:, None, :] * dirs[:, None, :] * inv_var[None, :, :]).sum(dim=-1).clamp_min(1e-6)
        b = 2.0 * (rel * dirs[:, None, :] * inv_var[None, :, :]).sum(dim=-1)
        c = (rel * rel * inv_var[None, :, :]).sum(dim=-1)
        t_mean = (-0.5 * b / a).clamp_min(0.0)
        dist = (c - 0.25 * b * b / a).clamp_min(0.0)
        sigma0 = torch.nn.functional.softplus(self.density_logits)[None, :]
        integral = sigma0 * torch.sqrt(torch.tensor(2.0 * math.pi, device=origins.device) / a) * torch.exp(-0.5 * dist)
        alpha = 1.0 - torch.exp(-integral.clamp_min(0.0))
        order = torch.argsort(t_mean, dim=1)
        alpha = torch.gather(alpha, 1, order)
        sh = sh_basis_degree3(dirs)
        all_colors = torch.sigmoid(torch.einsum("rb,pbc->rpc", sh, self.sh_coeffs))
        colors = torch.gather(all_colors, 1, order[..., None].expand(-1, -1, 3))
        trans = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha[:, :-1] + 1e-8], dim=1), dim=1)
        return (trans[..., None] * alpha[..., None] * colors).sum(dim=1).clamp(0.0, 1.0)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
