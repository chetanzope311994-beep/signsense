"""Training augmentation, and the simulated road conditions used for testing.

The two sets are written separately. Fog, motion blur and low resolution never
appear in training, so results on them show how the model copes with conditions
it was not prepared for. Darkness and stickers resemble the brightness changes
and grey patches used in training, and the report says so.

All functions take and return float RGB batches in [0, 1], shape (N, 3, H, W).
"""

from collections.abc import Callable

import torch
from torch import Tensor
from torch.nn import functional as F


def _uniform(n: int, low: float, high: float, g: torch.Generator | None) -> Tensor:
    return torch.rand(n, 1, 1, 1, generator=g) * (high - low) + low


def shift_and_turn(x: Tensor, g: torch.Generator | None = None) -> Tensor:
    """Small rotation, zoom and shift. Never mirrored: that turns "left" into "right"."""
    n = len(x)
    angle = _uniform(n, -0.22, 0.22, g).view(n)
    zoom = _uniform(n, 0.85, 1.15, g).view(n)
    dx, dy = _uniform(n, -0.12, 0.12, g).view(n), _uniform(n, -0.12, 0.12, g).view(n)
    cos, sin = angle.cos() * zoom, angle.sin() * zoom
    theta = torch.stack([torch.stack([cos, -sin, dx], 1), torch.stack([sin, cos, dy], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


def augment(x: Tensor, g: torch.Generator | None = None) -> Tensor:
    """Geometry plus lighting, noise and a grey patch, each on about half the images."""
    n, _, height, width = x.shape
    x = shift_and_turn(x, g)

    contrast, brightness = _uniform(n, 0.4, 1.4, g), _uniform(n, 0.3, 1.5, g)
    mean = x.mean((1, 2, 3), keepdim=True)
    jittered = ((x - mean) * contrast + mean) * brightness
    x = torch.where(torch.rand(n, 1, 1, 1, generator=g) < 0.5, jittered, x)

    noise = torch.randn(x.shape, generator=g) * _uniform(n, 0.0, 0.08, g)
    x = torch.where(torch.rand(n, 1, 1, 1, generator=g) < 0.5, x + noise, x)

    size = _uniform(n, 0.15, 0.4, g)
    top, left = _uniform(n, 0, 1, g) * (1 - size), _uniform(n, 0, 1, g) * (1 - size)
    rows = (torch.arange(height) / height).view(1, 1, -1, 1)
    cols = (torch.arange(width) / width).view(1, 1, 1, -1)
    patch = (rows >= top) & (rows < top + size) & (cols >= left) & (cols < left + size)
    patch &= torch.rand(n, 1, 1, 1, generator=g) < 0.5
    return torch.where(patch, _uniform(n, 0, 1, g), x).clamp(0, 1)


# --- simulated road conditions ------------------------------------------------
# Severity runs from 0 (no change) to 1 (strongest).


def fog(x: Tensor, severity: float, g: torch.Generator | None = None) -> Tensor:
    patches = F.interpolate(torch.rand(len(x), 1, 4, 4, generator=g), x.shape[2:], mode="bicubic").clamp(0, 1)
    haze = severity * (0.65 + 0.3 * patches)
    return x * (1 - haze) + 0.85 * haze


def motion_blur(x: Tensor, severity: float, g: torch.Generator | None = None) -> Tensor:
    length = 1 + 2 * round(severity * 7)
    kernel = torch.full((3, 1, 1, length), 1 / length)
    return F.conv2d(F.pad(x, (length // 2, length // 2, 0, 0), mode="replicate"), kernel, groups=3)


def darkness(x: Tensor, severity: float, g: torch.Generator | None = None) -> Tensor:
    """Less light, with the sensor noise that comes with it."""
    noise = torch.randn(x.shape, generator=g) * 0.03 * severity
    return (x * (1 - 0.92 * severity) + noise).clamp(0, 1)


def stickers(x: Tensor, severity: float, g: torch.Generator | None = None) -> Tensor:
    """Three coloured squares near the middle, where the symbol is."""
    n, _, height, width = x.shape
    side = 0.3 * severity
    rows = (torch.arange(height) / height).view(1, 1, -1, 1)
    cols = (torch.arange(width) / width).view(1, 1, 1, -1)
    for _ in range(3):
        top, left = _uniform(n, 0.2, 0.8, g) - side / 2, _uniform(n, 0.2, 0.8, g) - side / 2
        inside = (rows >= top) & (rows < top + side) & (cols >= left) & (cols < left + side)
        x = torch.where(inside, torch.rand(n, 3, 1, 1, generator=g), x)
    return x


def low_resolution(x: Tensor, severity: float, g: torch.Generator | None = None) -> Tensor:
    size = round(x.shape[2] * (1 - 0.8 * severity))
    small = F.interpolate(x, size=(size, size), mode="area")
    return F.interpolate(small, x.shape[2:], mode="bilinear", align_corners=False)


CONDITIONS: dict[str, Callable[..., Tensor]] = {
    "fog": fog,
    "motion_blur": motion_blur,
    "low_resolution": low_resolution,
    "darkness": darkness,
    "stickers": stickers,
}
SEEN_IN_TRAINING = {"darkness", "stickers"}
