"""Training-time colour augmentations that work on single images or whole batches.

Both transforms draw independent random parameters for every image in a
batch, so they can run on the GPU inside the training loop.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn

from .shift import apply_stain_shift

Range = Tuple[float, float]


def _uniform(n: int, lo: float, hi: float, generator: Optional[torch.Generator]) -> torch.Tensor:
    return torch.rand(n, generator=generator) * (hi - lo) + lo


def _as_batch(x: torch.Tensor):
    return (x, True) if x.dim() == 4 else (x.unsqueeze(0), False)


class RandomStainShift(nn.Module):
    """Random H&E stain jitter (HED augmentation, as in Tellez et al. 2019).

    For each image: ``h_scale, e_scale ~ U(scale)`` and ``h_bias, e_bias ~ U(bias)``.

    Args:
        scale: range for the multiplicative stain factors.
        bias: range for the additive stain offsets.
        p: probability of shifting each image.
        generator: optional CPU ``torch.Generator`` for reproducibility.

    Input: float tensor in [0, 1], shape (3, H, W) or (N, 3, H, W).
    """

    def __init__(self, scale: Range = (0.7, 1.3), bias: Range = (-0.02, 0.02),
                 p: float = 1.0, generator: Optional[torch.Generator] = None):
        super().__init__()
        self.scale, self.bias, self.p, self.generator = scale, bias, p, generator

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, batched = _as_batch(x)
        n, g = x.shape[0], self.generator
        hs, es = _uniform(n, *self.scale, g), _uniform(n, *self.scale, g)
        hb, eb = _uniform(n, *self.bias, g), _uniform(n, *self.bias, g)
        if self.p < 1.0:
            keep = torch.rand(n, generator=g) >= self.p
            hs[keep], es[keep], hb[keep], eb[keep] = 1.0, 1.0, 0.0, 0.0
        out = apply_stain_shift(x, hs, es, hb, eb)
        return out if batched else out[0]

    def extra_repr(self) -> str:
        return f"scale={self.scale}, bias={self.bias}, p={self.p}"


def _gray(x: torch.Tensor) -> torch.Tensor:
    # Same luma weights as torchvision.transforms.functional.rgb_to_grayscale.
    return (0.2989 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)


def _blend(a: torch.Tensor, b: torch.Tensor, ratio: torch.Tensor) -> torch.Tensor:
    r = ratio.view(-1, 1, 1, 1)
    return (r * a + (1 - r) * b).clamp(0, 1)


def _rgb_to_hsv(x: torch.Tensor) -> torch.Tensor:
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    maxc, _ = x.max(dim=1)
    minc, _ = x.min(dim=1)
    delta = maxc - minc
    s = torch.where(maxc > 0, delta / maxc.clamp_min(1e-8), torch.zeros_like(maxc))
    d = delta.clamp_min(1e-8)
    h = torch.where(maxc == r, ((g - b) / d) % 6,
        torch.where(maxc == g, (b - r) / d + 2, (r - g) / d + 4))
    h = torch.where(delta > 0, h / 6.0, torch.zeros_like(h))
    return torch.stack([h, s, maxc], dim=1)


def _hsv_to_rgb(x: torch.Tensor) -> torch.Tensor:
    h, s, v = x[:, 0], x[:, 1], x[:, 2]
    k = lambda n: (n + h * 6) % 6  # noqa: E731
    f = lambda n: v - v * s * torch.clamp(torch.minimum(k(n), 4 - k(n)), 0, 1)  # noqa: E731
    return torch.stack([f(5), f(3), f(1)], dim=1)


def adjust_brightness(x: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
    return _blend(x, torch.zeros_like(x), factor)


def adjust_contrast(x: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
    mean = _gray(x).mean(dim=(1, 2, 3), keepdim=True)
    return _blend(x, mean.expand_as(x), factor)


def adjust_saturation(x: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
    return _blend(x, _gray(x).expand_as(x), factor)


def adjust_hue(x: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    hsv = _rgb_to_hsv(x)
    hue = (hsv[:, 0] + shift.view(-1, 1, 1)) % 1.0
    return _hsv_to_rgb(torch.stack([hue, hsv[:, 1], hsv[:, 2]], dim=1))


class BatchColorJitter(nn.Module):
    """Per-image ColorJitter for batches (same maths as torchvision's ColorJitter).

    torchvision's ColorJitter draws one set of factors per call, so applying it
    to a batch gives every image the same jitter. This version draws factors
    per image. Brightness, contrast, saturation and hue are applied in a random
    order per batch.
    """

    def __init__(self, brightness: float = 0.3, contrast: float = 0.3,
                 saturation: float = 0.3, hue: float = 0.05,
                 generator: Optional[torch.Generator] = None):
        super().__init__()
        self.b, self.c, self.s, self.h = brightness, contrast, saturation, hue
        self.generator = generator

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, batched = _as_batch(x)
        n, g, dev = x.shape[0], self.generator, x.device
        ops = [
            (adjust_brightness, _uniform(n, 1 - self.b, 1 + self.b, g)),
            (adjust_contrast, _uniform(n, 1 - self.c, 1 + self.c, g)),
            (adjust_saturation, _uniform(n, 1 - self.s, 1 + self.s, g)),
            (adjust_hue, _uniform(n, -self.h, self.h, g)),
        ]
        for i in torch.randperm(4, generator=g).tolist():
            fn, factor = ops[i]
            x = fn(x, factor.to(dev))
        return x if batched else x[0]
