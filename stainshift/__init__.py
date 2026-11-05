"""Stain Shift Stress Test: measure how pathology classifiers break under H&E stain variation."""
from .augment import BatchColorJitter, RandomStainShift
from .evaluate import (ShiftSpec, apply_shift, breaking_point, color_shift_magnitude,
                       evaluate_under_shift, make_grid, summarize)
from .shift import apply_stain_shift, hed_to_rgb, rgb_to_hed

__version__ = "0.1.0"

__all__ = [
    "apply_stain_shift", "rgb_to_hed", "hed_to_rgb",
    "RandomStainShift", "BatchColorJitter",
    "ShiftSpec", "make_grid", "apply_shift", "evaluate_under_shift",
    "summarize", "breaking_point", "color_shift_magnitude",
]
