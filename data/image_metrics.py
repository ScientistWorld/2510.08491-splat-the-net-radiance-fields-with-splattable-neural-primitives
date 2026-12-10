"""Differentiable image metrics for training losses (3DGS conventions).

These helpers are for methods. The evaluators carry their own copies so that
editing this file cannot change a score.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_WINDOW_CACHE: dict[tuple, torch.Tensor] = {}


def _gaussian_window(size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    key = (size, sigma, channels, str(device), dtype)
    if key not in _WINDOW_CACHE:
        coords = torch.arange(size, dtype=torch.float64) - size // 2
        g = torch.exp(-(coords**2) / (2 * sigma**2))
        g = g / g.sum()
        w = (g[:, None] * g[None, :]).to(device=device, dtype=dtype)
        _WINDOW_CACHE[key] = w.expand(channels, 1, size, size).contiguous()
    return _WINDOW_CACHE[key]


def ssim_nchw(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Per-image SSIM [N] for images [N, C, H, W] in [0, 1] (zero-padded 11x11 Gaussian window)."""
    channels = img1.shape[1]
    window = _gaussian_window(window_size, sigma, channels, img1.device, img1.dtype)
    pad = window_size // 2
    mu1 = F.conv2d(img1, window, padding=pad, groups=channels)
    mu2 = F.conv2d(img2, window, padding=pad, groups=channels)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = F.conv2d(img1 * img1, window, padding=pad, groups=channels) - mu1_sq
    s2 = F.conv2d(img2 * img2, window, padding=pad, groups=channels) - mu2_sq
    s12 = F.conv2d(img1 * img2, window, padding=pad, groups=channels) - mu12
    c1, c2 = 0.01**2, 0.03**2
    ssim_map = ((2 * mu12 + c1) * (2 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1 + s2 + c2))
    return ssim_map.flatten(1).mean(dim=1)


def ssim_nhwc(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    """Per-image SSIM [N] for images [N, H, W, 3]."""
    return ssim_nchw(img1.permute(0, 3, 1, 2), img2.permute(0, 3, 1, 2))


def gs_image_loss(pred: torch.Tensor, target: torch.Tensor, lambda_dssim: float = 0.2) -> torch.Tensor:
    """3DGS photometric loss per image [N]: (1 - l) * L1 + l * (1 - SSIM), images [N, H, W, 3]."""
    l1 = (pred - target).abs().flatten(1).mean(dim=1)
    return (1.0 - lambda_dssim) * l1 + lambda_dssim * (1.0 - ssim_nhwc(pred, target))
