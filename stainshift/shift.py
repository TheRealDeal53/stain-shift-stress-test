"""Stain shifts in Hematoxylin-Eosin-DAB (HED) colour space.

An RGB image is converted to optical density and unmixed into three stain
channels with the Ruifrok & Johnston colour-deconvolution matrix (the same
one scikit-image uses in ``skimage.color.rgb2hed``):

    H = hematoxylin (nuclei), E = eosin (cytoplasm, stroma), D = residual

A stain shift rescales and offsets H and E, then converts back to RGB:

    H' = H * h_scale + h_bias
    E' = E * e_scale + e_bias

Unlike ``skimage.color.rgb2hed`` we do not clip negative stain values before
shifting. Clipping makes the round trip lossy, so ``h_scale=e_scale=1`` with
zero bias would not return the input. Without clipping the transform is an
exact linear map in optical-density space and the identity is preserved.
"""
from __future__ import annotations

from typing import Union

import numpy as np
import torch

# Identical to skimage.color.rgb_from_hed / hed_from_rgb.
RGB_FROM_HED = np.array(
    [[0.65, 0.70, 0.29],
     [0.07, 0.99, 0.11],
     [0.27, 0.57, 0.78]]
)
HED_FROM_RGB = np.linalg.inv(RGB_FROM_HED)

_EPS = 1e-6
_LOG_EPS = float(np.log(_EPS))  # skimage's log_adjust

Param = Union[float, torch.Tensor]


def _matrix(m: np.ndarray, like: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(m, dtype=like.dtype, device=like.device)


def rgb_to_hed(rgb: torch.Tensor) -> torch.Tensor:
    """RGB in [0, 1], shape (..., 3, H, W) -> stain concentrations (..., 3, H, W)."""
    od = torch.log(rgb.clamp_min(_EPS)) / _LOG_EPS
    return torch.einsum("...chw,cd->...dhw", od, _matrix(HED_FROM_RGB, rgb))


def hed_to_rgb(hed: torch.Tensor) -> torch.Tensor:
    """Stain concentrations (..., 3, H, W) -> RGB in [0, 1]."""
    od = torch.einsum("...dhw,dc->...chw", hed, _matrix(RGB_FROM_HED, hed))
    return torch.exp(od * _LOG_EPS).clamp(0.0, 1.0)


def _per_sample(v: Param, x: torch.Tensor) -> Param:
    """Scalars pass through; a (N,) tensor broadcasts over (N, H, W)."""
    if isinstance(v, torch.Tensor):
        v = v.to(device=x.device, dtype=x.dtype)
        if v.dim() == 1:
            v = v.view(-1, 1, 1)
    return v


def _shift_tensor(x, h_scale, e_scale, h_bias, e_bias):
    hed = rgb_to_hed(x)
    h = hed[..., 0, :, :] * _per_sample(h_scale, x) + _per_sample(h_bias, x)
    e = hed[..., 1, :, :] * _per_sample(e_scale, x) + _per_sample(e_bias, x)
    return hed_to_rgb(torch.stack([h, e, hed[..., 2, :, :]], dim=-3))


def apply_stain_shift(
    image,
    h_scale: Param = 1.0,
    e_scale: Param = 1.0,
    h_bias: Param = 0.0,
    e_bias: Param = 0.0,
):
    """Simulate a different H&E staining protocol.

    Args:
        image: one of
            * ``np.ndarray`` of shape (H, W, 3), uint8 in [0, 255] or float in [0, 1];
            * ``torch.Tensor`` of shape (3, H, W) or (N, 3, H, W), float in [0, 1].
        h_scale, e_scale: multiply the hematoxylin / eosin concentration.
            ``0.5`` = half as much stain, ``1.5`` = 50% more.
        h_bias, e_bias: added to the hematoxylin / eosin concentration.
            Typical stain concentrations are around 0-0.15, so keep biases small.
        For a batch, each parameter may also be a tensor of shape (N,) to give
        every image its own shift.

    Returns:
        The shifted image, same type and shape as the input. NumPy input
        returns float32 in [0, 1]; tensors stay float in [0, 1].
    """
    if isinstance(image, np.ndarray):
        arr = image.astype(np.float32)
        if image.dtype == np.uint8:
            arr /= 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1)
        out = _shift_tensor(x, h_scale, e_scale, h_bias, e_bias)
        return out.permute(1, 2, 0).numpy()
    if not torch.is_floating_point(image):
        raise TypeError("tensor input must be float in [0, 1]; divide uint8 by 255 first")
    return _shift_tensor(image, h_scale, e_scale, h_bias, e_bias)
