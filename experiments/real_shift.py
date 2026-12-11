"""E7: does simulated stain robustness predict robustness to real stain variation?

1. Resize check: which resampling reproduces MedMNIST's 64 px PathMNIST test
   images from the original CRC-VAL-HE-7K files (so external data is resized
   the same way).
2. Kather 2016 (independent cohort): accuracy of every model, with the class
   mapping in external_data.KATHER2016_MAP. Two variants: plain resize to
   64 px (≈1.5x zoomed in relative to PathMNIST) and a scale-matched 43 px.
3. NONORM (if downloaded): accuracy on the 100K training patches *without*
   colour normalisation vs. the same patches normalised (PathMNIST train+val).
   The models saw the normalised versions in training, so absolute numbers are
   inflated; the gap isolates the effect of real stain colour.
4. Correlation between each model's simulated robustness score and its
   real-shift accuracy.
"""
from __future__ import annotations

import zipfile

import pandas as pd
import torch

from common import (CKPT, CLASS_NAMES, CSV, SEEDS, get_device, load_data, load_trained,
                    normalizer, parse_run, trained_runs)
from external_data import (CRCVAL_ZIP, KATHER2016_MAP, NCT_CODES, NONORM_ZIP, RESAMPLE,
                           kather2016, nct_labels, read_zip)
from stainshift.data import TensorLoader


@torch.no_grad()
def predict(model, x_uint8, device, preprocess=None, batch=512):
    preds = []
    for xb, _ in TensorLoader(x_uint8, torch.zeros(len(x_uint8), dtype=torch.long),
                              batch_size=batch, device=device):
        preds.append(model(preprocess(xb) if preprocess else xb).argmax(1).cpu())
    return torch.cat(preds)


def _matched_error(ours, our_y, theirs, their_y):
    """MAE after pairing each MedMNIST image with its nearest resized image of the same class.

    Used when the zip's file order doesn't match PathMNIST's order. Pairs are
    found on 8 x 8 thumbnails, then the error is measured at full 64 px.
    """
    errs, exact = [], []
    for c in their_y.unique():
        a, b = ours[our_y == c].float(), theirs[their_y == c].float()
        ta = torch.nn.functional.avg_pool2d(a, 8).flatten(1)
        tb = torch.nn.functional.avg_pool2d(b, 8).flatten(1)
        nn = torch.cdist(tb, ta).argmin(1)
        errs.append((a[nn] - b).abs().mean(dim=(1, 2, 3)))
        exact.append((a[nn] == b).float().mean(dim=(1, 2, 3)))
    return torch.cat(errs).mean().item(), torch.cat(exact).mean().item()


def resize_check():
    """Mean absolute pixel difference between our resize and MedMNIST's, per method."""
    if not CRCVAL_ZIP.exists():
        print("CRC-VAL-HE-7K.zip missing: skipping resize check, using bicubic")
        return "bicubic"
    test_x, test_y = load_data()["test"]
    rows = []
    for method in RESAMPLE:
        x, folders, _ = read_zip(CRCVAL_ZIP, 64, method)
        labels = nct_labels(folders)
        same_order = len(x) == len(test_x) and torch.equal(labels, test_y)
        if same_order:
            mae = (x.float() - test_x.float()).abs().mean().item()
            exact = (x == test_x).float().mean().item()
        else:
            mae, exact = _matched_error(x, labels, test_x, test_y)
        rows.append({"method": method, "same_order": same_order, "mae": mae, "exact_pixels": exact})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(CSV / "resize_check.csv", index=False)
    best = df.dropna().sort_values("mae")
    return best.method.iloc[0] if len(best) else "bicubic"


def models(device):
    """Yield (run name, model, preprocess) for every trained model, CNNs and probes."""
    norm = normalizer(device)
    for name in trained_runs():
        yield name, load_trained(name, device), norm
    probes = [f"phikon_{a}_s{s}" for a in ("none", "stain") for s in SEEDS]
    if any((CKPT / f"{p}.pt").exists() for p in probes):
        from foundation import encoder_on
        from stainshift.models import FoundationProbe, ProbeHead

        enc = encoder_on(device)
        for p in probes:
            if (CKPT / f"{p}.pt").exists():
                head = ProbeHead(torch.zeros(768), torch.ones(768))
                head.load_state_dict(torch.load(CKPT / f"{p}.pt", map_location="cpu"))
                yield p, FoundationProbe(enc, head.to(device)).eval(), None


def main():
    device = get_device()
    method = resize_check()
    print(f"resizing external data with: {method}")

    datasets = {}
    k64, accept64, cls64 = kather2016(64, method)
    datasets["kather2016_64px"] = (k64, accept64, cls64)
    k43, accept43, cls43 = kather2016(43, method)
    datasets["kather2016_scale_matched"] = (k43, accept43, cls43)
    if zipfile.is_zipfile(NONORM_ZIP):  # False if missing or only partly downloaded
        nx, folders, _ = read_zip(NONORM_ZIP, 64, method)
        ny = nct_labels(folders)
        datasets["nonorm"] = (nx, torch.nn.functional.one_hot(ny, 9).bool(), [NCT_CODES[i] for i in ny])
        d = load_data()
        nx_norm = torch.cat([d["train"][0], d["val"][0]])
        ny_norm = torch.cat([d["train"][1], d["val"][1]])
        datasets["nonorm_reference_normalized"] = (
            nx_norm, torch.nn.functional.one_hot(ny_norm, 9).bool(), [NCT_CODES[i] for i in ny_norm])
    else:
        print("NONORM zip missing or incomplete: skipping the paired real-stain test")

    rows = []
    for name, model, pre in models(device):
        for dname, (x, accept, cls) in datasets.items():
            pred = predict(model, x, device, pre)
            ok = accept[torch.arange(len(pred)), pred]
            row = {"run": name, "dataset": dname, "n": len(pred), "accuracy": ok.float().mean().item()}
            for c in sorted(set(cls)):
                mask = torch.tensor([ci == c for ci in cls])
                row[f"recall_{c}"] = ok[mask].float().mean().item()
            rows.append(row)
        print(f"{name}: " + ", ".join(f"{r['dataset']} {r['accuracy']:.3f}"
                                      for r in rows if r["run"] == name), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(CSV / "real_shift.csv", index=False)

    # Correlate with the simulated robustness score from the E2 sweeps.
    scores = []
    for name in df.run.unique():
        path = CSV / "sweeps" / f"{name}.csv"
        if path.exists():
            s = pd.read_csv(path)
            scores.append({"run": name, "robustness_score": s[s.family == "joint"].accuracy.mean(),
                           "clean_accuracy": s[s.family == "clean"].accuracy.item()})
    if scores:
        merged = df.merge(pd.DataFrame(scores), on="run")
        merged.to_csv(CSV / "real_vs_simulated.csv", index=False)
        for dname, g in merged.groupby("dataset"):
            r = g[["robustness_score", "accuracy"]].corr(method="spearman").iloc[0, 1]
            rc = g[["clean_accuracy", "accuracy"]].corr(method="spearman").iloc[0, 1]
            print(f"{dname}: Spearman(robustness, real acc) = {r:.3f}; "
                  f"Spearman(clean acc, real acc) = {rc:.3f}  (n={len(g)})")


if __name__ == "__main__":
    main()
