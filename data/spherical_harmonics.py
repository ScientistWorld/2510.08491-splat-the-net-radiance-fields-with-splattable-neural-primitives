"""Real spherical-harmonic basis used by primitive color fields."""

from __future__ import annotations

import torch


def sh_basis_degree3(dirs: torch.Tensor) -> torch.Tensor:
    """Return 16 real SH-like basis values for normalized directions.

    The constants are the common 3DGS basis normalization factors. This shared
    utility keeps method and baseline preprocessing consistent without putting
    evaluation code in the method package.
    """
    d = torch.nn.functional.normalize(dirs, dim=-1)
    x, y, z = d.unbind(dim=-1)
    return torch.stack(
        [
            torch.full_like(x, 0.28209479177387814),
            -0.4886025119029199 * y,
            0.4886025119029199 * z,
            -0.4886025119029199 * x,
            1.0925484305920792 * x * y,
            -1.0925484305920792 * y * z,
            0.31539156525252005 * (3.0 * z * z - 1.0),
            -1.0925484305920792 * x * z,
            0.5462742152960396 * (x * x - y * y),
            -0.5900435899266435 * y * (3.0 * x * x - y * y),
            2.890611442640554 * x * y * z,
            -0.4570457994644658 * y * (5.0 * z * z - 1.0),
            0.3731763325901154 * z * (5.0 * z * z - 3.0),
            -0.4570457994644658 * x * (5.0 * z * z - 1.0),
            1.445305721320277 * z * (x * x - y * y),
            -0.5900435899266435 * x * (x * x - 3.0 * y * y),
        ],
        dim=-1,
    )
