"""Collect every result into summary tables and score the pre-registered hypotheses.

Writes results/csv/summary_runs.csv (one row per trained model),
results/csv/summary.csv (mean ± std over seeds) and results/RESULTS.md.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import CKPT, CSV, DISPLAY, RESULTS
from stainshift import summarize

METRICS = ["clean_accuracy", "clean_macro_f1", "robustness_score", "relative_robustness",
           "hematoxylin_mean_accuracy", "eosin_mean_accuracy", "brightness_mean_accuracy",
           "contrast_mean_accuracy", "hematoxylin_break_low", "hematoxylin_break_high",
           "eosin_break_low", "eosin_break_high", "worst_class_recall", "clean_ece", "strong_shift_ece"]


def per_run() -> pd.DataFrame:
    rows = []
    for path in sorted((CSV / "sweeps").glob("*.csv")):
        df = pd.read_csv(path)
        arch, aug, seed = path.stem.rsplit("_", 2)
        s = summarize(df)
        clean = df[df.family == "clean"].iloc[0]
        strong = df[(df.family == "joint") & (df.h_scale == 0.5) & (df.e_scale == 0.5)]
        s.update(run=path.stem, arch=arch, aug=aug, seed=int(seed[1:]),
                 clean_macro_f1=clean.macro_f1, clean_ece=clean.ece,
                 strong_shift_ece=strong.ece.item() if len(strong) else np.nan)
        meta = CKPT / f"{path.stem}.json"
        if meta.exists():
            m = json.loads(meta.read_text())
            s.update(best_val_acc=m.get("best_val_acc"), train_time_s=m.get("train_time_s"))
        rows.append(s)
    return pd.DataFrame(rows)


def fmt(m, s, pct=True):
    if np.isnan(m):
        return "n/a"
    if np.isnan(s):  # a single seed
        return f"{100 * m:.1f}" if pct else f"{m:.2f}"
    return f"{100 * m:.1f} ± {100 * s:.1f}" if pct else f"{m:.2f} ± {s:.2f}"


def hypotheses(runs: pd.DataFrame) -> list:
    out = []
    g = lambda arch, aug: runs[(runs.arch == arch) & (runs.aug == aug)]  # noqa: E731

    # H1: breaking point within 0.7-1.3 for un-augmented CNNs.
    lines = []
    for arch in ("smallcnn", "resnet18"):
        r = g(arch, "none")
        if len(r):
            bl = r.hematoxylin_break_low.mean(); bh = r.hematoxylin_break_high.mean()
            el = r.eosin_break_low.mean(); eh = r.eosin_break_high.mean()
            lines.append(f"{DISPLAY[arch]}: H breaks at {bl:.2f} / {bh:.2f}, E at {el:.2f} / {eh:.2f} "
                         "(mean over seeds; NaN = never within 0.5-1.5)")
    # Pre-registered test: the breaking point lies within 0.7-1.3. Each (model, stain, side)
    # mean breaking point counts; NaN (never breaks inside the grid) counts as outside.
    points = [g(arch, "none")[f"{stain}_break_{side}"].mean()
              for arch in ("smallcnn", "resnet18") if len(g(arch, "none"))
              for stain in ("hematoxylin", "eosin") for side in ("low", "high")]
    inside = [0.7 <= p <= 1.3 for p in points if not np.isnan(p)]
    share = sum(inside) / len(points) if points else 0
    lines.append(f"{sum(inside)} of {len(points)} breaking points fall within α = 0.7–1.3")
    out.append(("H1", "Sharp drop beyond ±30%",
                "supported" if share > 0.5 else ("mixed" if share > 0 else "not supported"), lines))

    # H2: H hurts more than E.
    lines, verdicts = [], []
    for arch in ("smallcnn", "resnet18", "phikon"):
        r = g(arch, "none")
        if len(r):
            d = r.eosin_mean_accuracy - r.hematoxylin_mean_accuracy
            sig = d.mean() > 2 * max(d.std(ddof=1) if len(d) > 1 else 0, 1e-9)
            verdicts.append(sig)
            lines.append(f"{DISPLAY[arch]}: mean acc over H sweep {100 * r.hematoxylin_mean_accuracy.mean():.1f}%, "
                         f"over E sweep {100 * r.eosin_mean_accuracy.mean():.1f}% (E − H = {100 * d.mean():+.1f} ± {100 * d.std(ddof=1):.1f} pts)")
    out.append(("H2", "Hematoxylin shifts hurt more than eosin",
                "supported" if verdicts and all(verdicts) else
                ("mixed" if any(verdicts) else "not supported"), lines))

    # H3: stain augmentation improves robustness by >= 10 pts with <= 1 pt clean loss.
    lines, verdicts = [], []
    for arch in ("smallcnn", "resnet18", "phikon"):
        a, b = g(arch, "none"), g(arch, "stain")
        if len(a) and len(b):
            dr = b.robustness_score.mean() - a.robustness_score.mean()
            dc = b.clean_accuracy.mean() - a.clean_accuracy.mean()
            verdicts.append(dr >= 0.10 and dc >= -0.01)
            lines.append(f"{DISPLAY[arch]}: robustness {100 * a.robustness_score.mean():.1f} → "
                         f"{100 * b.robustness_score.mean():.1f} ({100 * dr:+.1f} pts), clean {100 * dc:+.1f} pts")
    out.append(("H3", "Stain augmentation substantially reduces the drop",
                "supported" if verdicts and all(verdicts) else ("mixed" if any(verdicts) else "not supported"),
                lines))

    # H4: ResNet more robust than SmallCNN, non-overlapping seeds.
    a, b = g("smallcnn", "none"), g("resnet18", "none")
    if len(a) and len(b):
        ok = b.robustness_score.min() > a.robustness_score.max()
        out.append(("H4", "Pretrained ResNet-18 is more robust than SmallCNN",
                    "supported" if ok else "not supported",
                    [f"robustness SmallCNN {fmt(a.robustness_score.mean(), a.robustness_score.std())}, "
                     f"ResNet-18 {fmt(b.robustness_score.mean(), b.robustness_score.std())}"]))

    # H5: calibration.
    cal_path = CSV / "calibration.csv"
    if cal_path.exists():
        cal = pd.read_csv(cal_path)
        cal = cal[cal.run.str.contains("_none_")]
        rho = cal.groupby("run").apply(lambda d: d[["accuracy", "ece"]].corr(method="spearman").iloc[0, 1])
        strong = cal[(cal.family == "joint") & (cal.h_scale == 0.5) & (cal.e_scale == 0.5)]
        clean = cal[cal.family == "clean"]
        ts_ratio = strong.ece_ts.mean() / max(clean.ece_ts.mean(), 1e-9)
        ok = rho.mean() < -0.5 and ts_ratio > 2
        out.append(("H5", "Models stay confidently wrong under shift", "supported" if ok else "not supported",
                    [f"Spearman(accuracy, ECE) across shifts: {rho.mean():.2f} (mean over un-augmented CNN runs)",
                     f"ECE clean {100 * clean.ece.mean():.1f}% → strong shift {100 * strong.ece.mean():.1f}% raw; "
                     f"{100 * clean.ece_ts.mean():.1f}% → {100 * strong.ece_ts.mean():.1f}% after temperature scaling",
                     f"confidently wrong (conf > 0.9) at strong shift: {100 * strong.confident_error_rate.mean():.1f}% of all images"]))

    # H6: foundation model more robust than both CNNs.
    p = g("phikon", "none")
    if len(p):
        best_cnn = max(g("smallcnn", "none").robustness_score.mean(), g("resnet18", "none").robustness_score.mean())
        out.append(("H6", "Frozen pathology foundation model is more robust",
                    "supported" if p.robustness_score.mean() > best_cnn else "not supported",
                    [f"Phikon robustness {fmt(p.robustness_score.mean(), p.robustness_score.std())} vs best CNN {100 * best_cnn:.1f}"]))

    # H7: simulated robustness predicts real-shift accuracy.
    rv = CSV / "real_vs_simulated.csv"
    if rv.exists():
        m = pd.read_csv(rv)
        lines, rhos = [], {}
        for dname, d in m.groupby("dataset"):
            rhos[dname] = d[["robustness_score", "accuracy"]].corr(method="spearman").iloc[0, 1]
            rc = d[["clean_accuracy", "accuracy"]].corr(method="spearman").iloc[0, 1]
            lines.append(f"{dname}: Spearman ρ(robustness score, real accuracy) = {rhos[dname]:.2f}; "
                         f"ρ(clean accuracy, real accuracy) = {rc:.2f} (n = {len(d)} models)")
        key = rhos.get("kather2016_64px", np.nan)
        out.append(("H7", "Simulated robustness predicts real-world robustness",
                    "supported" if key > 0.3 else "not supported", lines))
    return out


def main():
    runs = per_run()
    if runs.empty:
        print("no sweeps found")
        return
    runs.to_csv(CSV / "summary_runs.csv", index=False)
    cols = [c for c in METRICS if c in runs]
    agg = runs.groupby(["arch", "aug"])[cols].agg(["mean", "std"])
    agg.to_csv(CSV / "summary.csv")

    order = [(a, g) for a in ("smallcnn", "resnet18", "phikon") for g in ("none", "colorjitter", "stain", "combined")]
    lines = ["# Results", "",
             "Generated by `experiments/summarize.py`. Mean ± std over seeds 0, 1, 2. "
             "Accuracies in %.", "",
             "| Model | Training | Clean acc | Macro-F1 | Robustness score | H-sweep acc | E-sweep acc | Worst class (grid) |",
             "|---|---|---|---|---|---|---|---|"]
    for a, g in order:
        r = runs[(runs.arch == a) & (runs.aug == g)]
        if r.empty:
            continue
        worst = r.worst_class.mode().iloc[0] if "worst_class" in r else ""
        lines.append(f"| {DISPLAY[a]} | {DISPLAY[g]} | {fmt(r.clean_accuracy.mean(), r.clean_accuracy.std())} | "
                     f"{fmt(r.clean_macro_f1.mean(), r.clean_macro_f1.std())} | "
                     f"{fmt(r.robustness_score.mean(), r.robustness_score.std())} | "
                     f"{fmt(r.hematoxylin_mean_accuracy.mean(), r.hematoxylin_mean_accuracy.std())} | "
                     f"{fmt(r.eosin_mean_accuracy.mean(), r.eosin_mean_accuracy.std())} | "
                     f"{worst} ({100 * r.worst_class_recall.mean():.0f}%) |")
    if (runs.aug == "combined").any():
        lines += ["", "*Stain + ColorJitter* was added on 2026-11-08, after the results above were seen. "
                  "It is exploratory, not part of the pre-registered study."]
    lines += ["", "## Pre-registered hypotheses", ""]
    for hid, text, verdict, detail in hypotheses(runs):
        lines.append(f"**{hid}: {text}.** Verdict: **{verdict}**.")
        lines += [f"- {d}" for d in detail] + [""]
    rs = CSV / "real_shift.csv"
    if rs.exists():
        real = pd.read_csv(rs)
        real["arch"] = real.run.str.rsplit("_", n=2).str[0]
        real["aug"] = real.run.str.rsplit("_", n=2).str[1]
        piv = real.groupby(["arch", "aug", "dataset"]).accuracy.agg(["mean", "std"]).reset_index()
        lines += ["## Real stain variation", "", "| Model | Training | Dataset | Accuracy |", "|---|---|---|---|"]
        for _, r in piv.iterrows():
            lines.append(f"| {DISPLAY.get(r.arch, r.arch)} | {DISPLAY.get(r.aug, r.aug)} | {r.dataset} | {fmt(r['mean'], r['std'])} |")
    (RESULTS / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
