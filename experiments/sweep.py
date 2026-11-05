"""E2: evaluate every trained CNN over the full shift grid on the test set.

Writes results/csv/sweeps/<run>.csv (one row per shift) and
results/csv/details/<run>.npz (confusion matrices + calibration bins), plus
results/csv/shift_magnitude.csv (ΔE of every shift, for the control comparison).
"""
from __future__ import annotations

import argparse
import pickle

import torch

from common import CLASS_NAMES, CSV, get_device, load_data, load_trained, normalizer, trained_runs
from stainshift import color_shift_magnitude, evaluate_under_shift, make_grid
from stainshift.data import TensorLoader

SWEEPS = CSV / "sweeps"
DETAILS = CSV / "details"


def save_details(name, specs, details):
    DETAILS.mkdir(parents=True, exist_ok=True)
    with open(DETAILS / f"{name}.pkl", "wb") as f:
        pickle.dump({"specs": specs, "details": details}, f)


def shift_magnitude(test_x):
    path = CSV / "shift_magnitude.csv"
    if path.exists():
        return
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(test_x), generator=g)[:500]
    df = color_shift_magnitude(test_x[idx].float() / 255, "default")
    df.to_csv(path, index=False)
    print(f"wrote {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", help="default: every trained run")
    p.add_argument("--grid", default="default")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    device = get_device()
    test_x, test_y = load_data()["test"]
    shift_magnitude(test_x)
    loader = TensorLoader(test_x, test_y, batch_size=1024, device=device)
    norm = normalizer(device)
    SWEEPS.mkdir(parents=True, exist_ok=True)
    specs = make_grid(args.grid)

    for name in args.runs or trained_runs():
        out = SWEEPS / f"{name}.csv"
        if out.exists() and not args.force:
            print(f"{name}: sweep exists, skipping")
            continue
        model = load_trained(name, device)
        df, details = evaluate_under_shift(model, loader, specs, preprocess=norm,
                                           class_names=CLASS_NAMES, return_details=True)
        df.insert(0, "run", name)
        df.to_csv(out, index=False)
        save_details(name, specs, details)
        clean = df.loc[df.family == "clean", "accuracy"].item()
        joint = df.loc[df.family == "joint", "accuracy"].mean()
        print(f"{name}: clean {clean:.4f}  robustness {joint:.4f}", flush=True)


if __name__ == "__main__":
    main()
