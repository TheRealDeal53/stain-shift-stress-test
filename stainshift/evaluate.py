"""Evaluate any image classifier over a grid of stain and colour shifts."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
import torch

from .metrics import expected_calibration_error, macro_f1, per_class_recall
from .shift import apply_stain_shift

STAIN_FAMILIES = ("hematoxylin", "eosin", "joint")
CONTROL_FAMILIES = ("brightness", "contrast")
SPEC_COLUMNS = ["family", "h_scale", "e_scale", "h_bias", "e_bias", "factor"]


@dataclass(frozen=True)
class ShiftSpec:
    """One perturbation. ``family`` says which parameters are in play.

    * ``clean``: no change
    * ``hematoxylin`` / ``eosin`` / ``joint``: stain shift with the given scales and biases
    * ``brightness`` / ``contrast``: ordinary colour change with strength ``factor``
    """

    family: str = "clean"
    h_scale: float = 1.0
    e_scale: float = 1.0
    h_bias: float = 0.0
    e_bias: float = 0.0
    factor: float = 1.0

    @property
    def label(self) -> str:
        if self.family == "clean":
            return "clean"
        if self.family in CONTROL_FAMILIES:
            return f"{self.family} x{self.factor:g}"
        parts = [f"H x{self.h_scale:g}", f"E x{self.e_scale:g}"]
        if self.h_bias or self.e_bias:
            parts += [f"H{self.h_bias:+g}", f"E{self.e_bias:+g}"]
        return ", ".join(parts)


def _steps(lo: float, hi: float, step: float) -> List[float]:
    return [round(float(v), 4) for v in np.arange(lo, hi + step / 2, step)]


def make_grid(name: str = "default") -> List[ShiftSpec]:
    """Named shift grids.

    * ``default``: clean; H-only and E-only scales 0.5-1.5 (step 0.1); joint
      5 x 5 grid 0.5-1.5 (step 0.25); brightness and contrast controls 0.5-1.5.
    * ``stain``: ``default`` without the brightness/contrast controls.
    * ``quick``: a coarse 15-point grid for smoke tests.
    """
    specs = [ShiftSpec()]
    if name == "quick":
        for a in (0.5, 0.7, 1.3, 1.5):
            specs += [ShiftSpec("hematoxylin", h_scale=a), ShiftSpec("eosin", e_scale=a)]
        specs += [ShiftSpec("joint", h_scale=a, e_scale=b)
                  for a in (0.5, 1.0, 1.5) for b in (0.5, 1.0, 1.5)]
        return specs
    if name not in ("default", "stain"):
        raise ValueError(f"unknown grid {name!r}; use 'default', 'stain', 'quick' or a list of ShiftSpec")
    for a in _steps(0.5, 1.5, 0.1):
        if a != 1.0:
            specs += [ShiftSpec("hematoxylin", h_scale=a), ShiftSpec("eosin", e_scale=a)]
    specs += [ShiftSpec("joint", h_scale=a, e_scale=b)
              for a in _steps(0.5, 1.5, 0.25) for b in _steps(0.5, 1.5, 0.25)]
    if name == "default":
        for f in _steps(0.5, 1.5, 0.1):
            if f != 1.0:
                specs += [ShiftSpec("brightness", factor=f), ShiftSpec("contrast", factor=f)]
    return specs


def apply_shift(x: torch.Tensor, spec: ShiftSpec) -> torch.Tensor:
    """Apply ``spec`` to float images in [0, 1], shape (N, 3, H, W)."""
    if spec.family == "clean":
        return x
    if spec.family in STAIN_FAMILIES:
        return apply_stain_shift(x, spec.h_scale, spec.e_scale, spec.h_bias, spec.e_bias)
    if spec.family == "brightness":
        return (x * spec.factor).clamp(0, 1)
    if spec.family == "contrast":
        gray = 0.2989 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
        mean = gray.mean(dim=(1, 2)).view(-1, 1, 1, 1)
        return ((x - mean) * spec.factor + mean).clamp(0, 1)
    raise ValueError(f"unknown shift family {spec.family!r}")


class ShiftAccumulator:
    """Running confusion matrix, calibration bins and NLL for one shift."""

    def __init__(self, k: int, n_bins: int = 15, device="cpu"):
        self.k, self.n_bins = k, n_bins
        self.confusion = torch.zeros(k * k, dtype=torch.long, device=device)
        self.bin_count = torch.zeros(n_bins, device=device)
        self.bin_conf = torch.zeros(n_bins, device=device)
        self.bin_correct = torch.zeros(n_bins, device=device)
        self.nll = torch.zeros((), device=device)
        self.confident_wrong = torch.zeros((), device=device)

    def update(self, y: torch.Tensor, probs: torch.Tensor):
        conf, pred = probs.max(dim=1)
        correct = (pred == y).float()
        self.confusion += torch.bincount(y * self.k + pred, minlength=self.k * self.k)
        b = (conf * self.n_bins).long().clamp(max=self.n_bins - 1)
        self.bin_count += torch.bincount(b, minlength=self.n_bins).float()
        self.bin_conf.index_add_(0, b, conf)
        self.bin_correct.index_add_(0, b, correct)
        self.nll -= probs.gather(1, y[:, None]).clamp_min(1e-12).log().sum()
        self.confident_wrong += ((conf > 0.9) & (pred != y)).float().sum()

    def finish(self) -> Dict[str, np.ndarray]:
        return {
            "confusion": self.confusion.view(self.k, self.k).cpu().numpy(),
            "bin_count": self.bin_count.cpu().numpy(),
            "bin_conf": self.bin_conf.cpu().numpy(),
            "bin_correct": self.bin_correct.cpu().numpy(),
            "nll": float(self.nll.cpu()),
            "confident_wrong": float(self.confident_wrong.cpu()),
        }


def _to_float(x: torch.Tensor) -> torch.Tensor:
    return x.float() / 255.0 if x.dtype == torch.uint8 else x.float()


@torch.no_grad()
def evaluate_under_shift(
    model: torch.nn.Module,
    dataloader: Iterable,
    grid: Union[str, Sequence[ShiftSpec]] = "default",
    preprocess: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    device: Optional[Union[str, torch.device]] = None,
    class_names: Optional[Sequence[str]] = None,
    n_bins: int = 15,
    return_details: bool = False,
    progress: bool = False,
):
    """Run ``model`` on every batch under every shift in ``grid``.

    Args:
        model: any classifier returning logits of shape (N, K).
        dataloader: yields ``(images, labels)``. Images must be RGB in [0, 1]
            (float) or [0, 255] (uint8), shape (N, 3, H, W), **not** normalised:
            the shift happens first, then ``preprocess``.
        grid: ``"default"``, ``"stain"``, ``"quick"``, or a list of ``ShiftSpec``.
        preprocess: applied after the shift, e.g. mean/std normalisation.
        device: defaults to the model's device.
        class_names: names for the per-class recall columns.
        return_details: also return confusion matrices and calibration bins.

    Returns:
        A DataFrame with one row per shift: accuracy, macro-F1, ECE, NLL,
        confident-error rate (confidence > 0.9 and wrong) and per-class recall.
        With ``return_details=True``, ``(df, details)`` where ``details[i]``
        holds the raw counts for row ``i``.
    """
    specs = make_grid(grid) if isinstance(grid, str) else list(grid)
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    accs: Optional[List[ShiftAccumulator]] = None
    batches = dataloader
    if progress:
        from tqdm.auto import tqdm
        batches = tqdm(dataloader, desc="evaluate_under_shift")

    for x, y in batches:
        x = _to_float(x).to(device)
        y = y.view(-1).long().to(device)
        for i, spec in enumerate(specs):
            xs = apply_shift(x, spec)
            logits = model(preprocess(xs) if preprocess else xs)
            probs = logits.float().softmax(dim=1)
            if accs is None:
                accs = [ShiftAccumulator(probs.shape[1], n_bins, device) for _ in specs]
            accs[i].update(y, probs)

    if accs is None:
        raise ValueError("dataloader produced no batches")
    details = [a.finish() for a in accs]
    df = results_frame(specs, details, class_names)
    return (df, details) if return_details else df


def results_frame(specs: Sequence[ShiftSpec], details: Sequence[Dict],
                  class_names: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Turn accumulated counts (one ``details`` dict per spec) into a results table."""
    k = details[0]["confusion"].shape[0]
    names = list(class_names) if class_names is not None else [str(c) for c in range(k)]
    rows = []
    for spec, d in zip(specs, details):
        cm = d["confusion"]
        n = cm.sum()
        row = asdict(spec)
        row.update(
            label=spec.label,
            n=int(n),
            accuracy=float(np.trace(cm) / n),
            macro_f1=macro_f1(cm),
            ece=expected_calibration_error(d["bin_count"], d["bin_conf"], d["bin_correct"]),
            mean_confidence=float(d["bin_conf"].sum() / n),
            nll=d["nll"] / n,
            confident_error_rate=d["confident_wrong"] / n,
        )
        row.update({f"recall_{c}": r for c, r in zip(names, per_class_recall(cm))})
        rows.append(row)
    return pd.DataFrame(rows)


_PARAM = {"hematoxylin": "h_scale", "eosin": "e_scale",
          "brightness": "factor", "contrast": "factor"}


def breaking_point(df: pd.DataFrame, family: str, side: str = "low",
                   threshold: float = 0.9) -> float:
    """The shift closest to 1 where accuracy falls below ``threshold`` x clean.

    ``side="low"`` searches factors below 1, ``"high"`` above 1. Returns NaN if
    accuracy never falls that far inside the grid.
    """
    clean = float(df.loc[df.family == "clean", "accuracy"].iloc[0])
    col = _PARAM[family]
    rows = df[df.family == family]
    rows = rows[rows[col] < 1] if side == "low" else rows[rows[col] > 1]
    for _, r in rows.assign(dist=(rows[col] - 1).abs()).sort_values("dist").iterrows():
        if r.accuracy < threshold * clean:
            return float(r[col])
    return float("nan")


def summarize(df: pd.DataFrame) -> Dict[str, object]:
    """Headline numbers for one model's ``evaluate_under_shift`` results."""
    clean = float(df.loc[df.family == "clean", "accuracy"].iloc[0])
    out: Dict[str, object] = {"clean_accuracy": clean}
    joint = df[df.family == "joint"]
    if len(joint):
        out["robustness_score"] = float(joint.accuracy.mean())
        out["relative_robustness"] = out["robustness_score"] / clean
        recalls = joint.filter(like="recall_").mean()
        out["worst_class"] = recalls.idxmin().removeprefix("recall_")
        out["worst_class_recall"] = float(recalls.min())
    for fam in ("hematoxylin", "eosin", "brightness", "contrast"):
        if (df.family == fam).any():
            out[f"{fam}_mean_accuracy"] = float(df.loc[df.family == fam, "accuracy"].mean())
            out[f"{fam}_break_low"] = breaking_point(df, fam, "low")
            out[f"{fam}_break_high"] = breaking_point(df, fam, "high")
    return out


def color_shift_magnitude(images: torch.Tensor,
                          grid: Union[str, Sequence[ShiftSpec]] = "default") -> pd.DataFrame:
    """Mean CIE76 colour difference (ΔE) between original and shifted images.

    Use this to compare stain shifts with brightness/contrast shifts of the same
    perceptual size. ``images``: float (N, 3, H, W) in [0, 1]; a few hundred is plenty.
    """
    from skimage.color import rgb2lab

    specs = make_grid(grid) if isinstance(grid, str) else list(grid)
    x = _to_float(images).cpu()
    lab0 = rgb2lab(x.permute(0, 2, 3, 1).numpy())
    rows = []
    for spec in specs:
        lab1 = rgb2lab(apply_shift(x, spec).permute(0, 2, 3, 1).numpy())
        de = np.sqrt(((lab1 - lab0) ** 2).sum(axis=-1)).mean()
        rows.append({**asdict(spec), "delta_e": float(de)})
    return pd.DataFrame(rows)
