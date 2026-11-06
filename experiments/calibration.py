"""E5: calibration under stain shift, with and without temperature scaling.

For every trained CNN: fit a single temperature T on clean validation logits,
then measure ECE on the test set under the stain grid with raw and with
temperature-scaled outputs. If ECE still rises under shift after scaling,
clean-data calibration does not protect against stain shift.

Also exports reliability-diagram tables (clean vs. strong shift) from the E2 details.
"""
from __future__ import annotations

import pickle

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from common import CLASS_NAMES, CSV, get_device, load_data, load_trained, normalizer, trained_runs
from stainshift import ShiftSpec, evaluate_under_shift, make_grid
from stainshift.data import TensorLoader
from stainshift.metrics import reliability_table

RELIABILITY_SHIFTS = {
    "clean": ShiftSpec(),
    "H x0.5": ShiftSpec("hematoxylin", h_scale=0.5),
    "H x1.5": ShiftSpec("hematoxylin", h_scale=1.5),
    "joint x0.5": ShiftSpec("joint", h_scale=0.5, e_scale=0.5),
}


class Scaled(nn.Module):
    def __init__(self, model, temperature: float):
        super().__init__()
        self.model, self.t = model, temperature

    def forward(self, x):
        return self.model(x) / self.t


@torch.no_grad()
def logits_of(model, loader, norm):
    out, ys = [], []
    for x, y in loader:
        out.append(model(norm(x)).float())
        ys.append(y)
    return torch.cat(out), torch.cat(ys)


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    logits, y = logits.cpu(), y.cpu()
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return log_t.detach().exp().item()


def reliability_tables():
    rows = []
    for path in sorted((CSV / "details").glob("*.pkl")):
        d = pickle.load(open(path, "rb"))
        for sname, spec in RELIABILITY_SHIFTS.items():
            if spec not in d["specs"]:
                continue
            det = d["details"][d["specs"].index(spec)]
            t = reliability_table(det["bin_count"], det["bin_conf"], det["bin_correct"])
            rows.append(t.assign(run=path.stem, shift=sname))
    if rows:
        pd.concat(rows).to_csv(CSV / "reliability.csv", index=False)


def main():
    device = get_device()
    data = load_data()
    norm = normalizer(device)
    val = TensorLoader(*data["val"], batch_size=1024, device=device)
    test = TensorLoader(*data["test"], batch_size=1024, device=device)
    specs = make_grid("stain")
    frames = []
    for name in trained_runs():
        model = load_trained(name, device)
        t = fit_temperature(*logits_of(model, val, norm))
        raw = evaluate_under_shift(model, test, specs, preprocess=norm, class_names=CLASS_NAMES)
        scaled = evaluate_under_shift(Scaled(model, t), test, specs, preprocess=norm,
                                      class_names=CLASS_NAMES)
        df = raw[["family", "h_scale", "e_scale", "accuracy", "ece", "confident_error_rate",
                  "mean_confidence"]].copy()
        df["ece_ts"] = scaled.ece
        df["confident_error_rate_ts"] = scaled.confident_error_rate
        df.insert(0, "temperature", t)
        df.insert(0, "run", name)
        frames.append(df)
        print(f"{name}: T={t:.3f}  clean ECE {df.ece.iloc[0]:.4f} -> {df.ece_ts.iloc[0]:.4f}", flush=True)
    pd.concat(frames).to_csv(CSV / "calibration.csv", index=False)
    reliability_tables()


if __name__ == "__main__":
    main()
