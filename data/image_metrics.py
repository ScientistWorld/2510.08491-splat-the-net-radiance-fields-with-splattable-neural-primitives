from __future__ import annotations

import torch
import torch.nn.functional as F


def _image_nchw(images: torch.Tensor) -> torch.Tensor:
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"Expected images with shape [N, H, W, 3], got {tuple(images.shape)}")
    return images.permute(0, 3, 1, 2).contiguous()


def ssim_from_images(pred: torch.Tensor, target: torch.Tensor, window_size: int = 7) -> torch.Tensor:
    """Differentiable SSIM averaged over RGB images in [0, 1]."""
    pred_nchw = _image_nchw(pred.float().clamp(0.0, 1.0))
    target_nchw = _image_nchw(target.float().clamp(0.0, 1.0))
    channels = pred_nchw.shape[1]
    kernel = torch.ones(
        channels,
        1,
        window_size,
        window_size,
        dtype=pred_nchw.dtype,
        device=pred_nchw.device,
    ) / float(window_size * window_size)
    padding = window_size // 2
    mu_x = F.conv2d(pred_nchw, kernel, padding=padding, groups=channels)
    mu_y = F.conv2d(target_nchw, kernel, padding=padding, groups=channels)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sigma_x2 = F.conv2d(pred_nchw * pred_nchw, kernel, padding=padding, groups=channels) - mu_x2
    sigma_y2 = F.conv2d(target_nchw * target_nchw, kernel, padding=padding, groups=channels) - mu_y2
    sigma_xy = F.conv2d(pred_nchw * target_nchw, kernel, padding=padding, groups=channels) - mu_xy
    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    )
    return ssim_map.mean().clamp(0.0, 1.0)


def dssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (1.0 - ssim_from_images(pred, target)) * 0.5


def full_view_images(rgb: torch.Tensor, image_size: int) -> torch.Tensor:
    if rgb.shape[0] % (image_size * image_size) != 0:
        raise ValueError(
            f"Expected a whole number of {image_size}x{image_size} views, got {rgb.shape[0]} rays"
        )
    return rgb.reshape(-1, image_size, image_size, 3)
