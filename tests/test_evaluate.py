import math

import numpy as np
import pandas as pd
import torch
from torch import nn

from stainshift import (ShiftSpec, apply_shift, breaking_point, color_shift_magnitude,
                        evaluate_under_shift, make_grid, summarize)
from stainshift.data import TensorLoader


class MeanColorModel(nn.Module):
    """Tiny deterministic classifier: a linear layer on the mean RGB colour."""

    def __init__(self, k=3):
        super().__init__()
        torch.manual_seed(0)
        self.fc = nn.Linear(3, k)

    def forward(self, x):
        return self.fc(x.mean(dim=(2, 3)) * 10)


def toy_data(n=60, k=3):
    g = torch.Generator().manual_seed(0)
    x = (torch.rand(n, 3, 8, 8, generator=g) * 255).to(torch.uint8)
    y = torch.randint(0, k, (n,), generator=g)
    return x, y


def test_grid_sizes():
    assert len(make_grid("default")) == 1 + 10 + 10 + 25 + 10 + 10
    assert len(make_grid("stain")) == 1 + 10 + 10 + 25
    assert make_grid("quick")[0] == ShiftSpec()


def test_unit_factors_are_identity():
    x = torch.rand(2, 3, 8, 8)
    for spec in [ShiftSpec(), ShiftSpec("brightness", factor=1.0), ShiftSpec("contrast", factor=1.0)]:
        torch.testing.assert_close(apply_shift(x, spec), x)
    torch.testing.assert_close(apply_shift(x.clamp(0.05, 1), ShiftSpec("joint")), x.clamp(0.05, 1),
                               atol=1e-5, rtol=0)


def test_evaluate_under_shift_matches_manual_clean_accuracy():
    model = MeanColorModel()
    x, y = toy_data()
    df = evaluate_under_shift(model, TensorLoader(x, y, batch_size=16), grid="quick",
                              class_names=["a", "b", "c"])
    assert len(df) == len(make_grid("quick"))
    with torch.no_grad():
        manual = (model(x.float() / 255).argmax(1) == y).float().mean().item()
    assert math.isclose(df.loc[df.family == "clean", "accuracy"].item(), manual, abs_tol=1e-6)
    assert {"recall_a", "recall_b", "recall_c", "ece", "macro_f1"} <= set(df.columns)
    assert df.accuracy.between(0, 1).all() and df.ece.between(0, 1).all()


def test_batch_size_does_not_change_results():
    model = MeanColorModel()
    x, y = toy_data()
    a = evaluate_under_shift(model, TensorLoader(x, y, batch_size=7), grid="quick")
    b = evaluate_under_shift(model, TensorLoader(x, y, batch_size=60), grid="quick")
    pd.testing.assert_frame_equal(a, b, atol=1e-5)


def test_return_details_has_confusion_matrices():
    x, y = toy_data()
    df, details = evaluate_under_shift(MeanColorModel(), TensorLoader(x, y), grid="quick",
                                       return_details=True)
    assert len(details) == len(df)
    assert details[0]["confusion"].sum() == len(y)


def test_preprocess_is_applied_after_shift():
    seen = {}

    class Spy(MeanColorModel):
        def forward(self, x):
            seen["max"] = max(seen.get("max", 0), float(x.max()))
            return super().forward(x)

    x, y = toy_data()
    evaluate_under_shift(Spy(), TensorLoader(x, y), grid=[ShiftSpec()], preprocess=lambda t: t * 100)
    assert seen["max"] > 50


def test_breaking_point_and_summary():
    rows = [{"family": "clean", "h_scale": 1, "e_scale": 1, "factor": 1, "accuracy": 0.9}]
    for a, acc in [(0.9, 0.88), (0.8, 0.85), (0.7, 0.70), (1.1, 0.89), (1.2, 0.88)]:
        rows.append({"family": "hematoxylin", "h_scale": a, "e_scale": 1, "factor": 1, "accuracy": acc})
    df = pd.DataFrame(rows)
    assert breaking_point(df, "hematoxylin", "low") == 0.7
    assert np.isnan(breaking_point(df, "hematoxylin", "high"))
    s = summarize(df)
    assert s["clean_accuracy"] == 0.9 and s["hematoxylin_break_low"] == 0.7


def test_color_shift_magnitude_is_zero_for_clean_and_grows():
    x = torch.rand(4, 3, 8, 8) * 0.8 + 0.1
    grid = [ShiftSpec(), ShiftSpec("hematoxylin", h_scale=0.8), ShiftSpec("hematoxylin", h_scale=0.5)]
    de = color_shift_magnitude(x, grid).delta_e.tolist()
    assert de[0] < 1e-3 and de[1] < de[2]
