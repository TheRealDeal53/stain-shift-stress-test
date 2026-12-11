"""Build every figure in results/figures from the CSVs (run after the experiments)."""
from __future__ import annotations

import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import AUGS, CLASS_NAMES, CSV, DISPLAY, FIG, SEEDS, load_data  # noqa: E402
from stainshift import ShiftSpec, apply_shift  # noqa: E402
from stainshift.plots import (AXIS, INK_2, MARKERS, MUTED, SERIES, plot_confusion,  # noqa: E402
                              plot_reliability, plot_robustness_curve, plot_shift_heatmap,
                              use_style)

ARCH_COLOR = {"smallcnn": SERIES[0], "resnet18": SERIES[1], "phikon": SERIES[2]}
AUG_COLOR = {"none": SERIES[0], "colorjitter": SERIES[1], "stain": SERIES[2], "combined": SERIES[3]}


def sweeps(arch, aug):
    frames = [pd.read_csv(p) for s in SEEDS
              if (p := CSV / "sweeps" / f"{arch}_{aug}_s{s}.csv").exists()]
    return frames


def available_archs():
    return [a for a in ("smallcnn", "resnet18", "phikon") if sweeps(a, "none")]


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print(f"wrote {name}")


def fig_examples():
    x, y = load_data()["test"]
    idx = [int(torch.nonzero(y == c)[3]) for c in range(len(CLASS_NAMES))]
    imgs = x[idx].float() / 255
    levels = [0.5, 0.75, 1.0, 1.25, 1.5]
    fig, axes = plt.subplots(len(idx), 2 * len(levels) + 1, figsize=(11, 9.6),
                             gridspec_kw={"width_ratios": [1] * len(levels) + [0.25] + [1] * len(levels)})
    for r in range(len(idx)):
        for j, a in enumerate(levels):
            for block, spec in ((0, ShiftSpec("hematoxylin", h_scale=a)), (1, ShiftSpec("eosin", e_scale=a))):
                ax = axes[r, j + block * (len(levels) + 1)]
                ax.imshow(apply_shift(imgs[r:r + 1], spec)[0].permute(1, 2, 0).numpy())
                if r == 0:
                    ax.set_title(f"{'α_H' if block == 0 else 'α_E'} = {a:g}", fontsize=8)
        axes[r, 0].set_ylabel(CLASS_NAMES[r], rotation=0, ha="right", va="center", fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.text(0.29, 0.995, "Hematoxylin only", ha="center", fontsize=10, weight="bold")
    fig.text(0.74, 0.995, "Eosin only", ha="center", fontsize=10, weight="bold")
    fig.tight_layout(pad=0.4)
    save(fig, "fig1_examples.png")


def fig_robustness_curves():
    archs = available_archs()
    if not archs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, fam in zip(axes, ("hematoxylin", "eosin")):
        plot_robustness_curve(ax, {DISPLAY[a]: sweeps(a, "none") for a in archs}, fam,
                              colors={DISPLAY[a]: ARCH_COLOR[a] for a in archs})
        ax.set_title(f"{fam.capitalize()} shift")
    axes[1].set_ylabel("")
    axes[0].set_ylim(0, 1)
    axes[0].legend(loc="lower center")
    fig.suptitle("Accuracy under single-stain shifts (no augmentation, ±1 std over 3 seeds)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "fig2_robustness_curves.png")


def fig_heatmaps():
    archs = available_archs()
    if not archs:
        return
    fig, axes = plt.subplots(1, len(archs), figsize=(4.2 * len(archs), 4.2))
    axes = np.atleast_1d(axes)
    for i, (ax, a) in enumerate(zip(axes, archs)):
        im = plot_shift_heatmap(ax, sweeps(a, "none"))
        ax.set_title(DISPLAY[a])
        if i:
            ax.set_ylabel("")
    fig.colorbar(im, ax=axes, shrink=0.8, label="Accuracy")
    fig.suptitle("Accuracy over the joint α_H × α_E grid (no augmentation, mean of 3 seeds)",
                 x=0.01, ha="left", fontsize=11)
    save(fig, "fig3_heatmaps.png")


def fig_augmentation():
    archs = available_archs()
    if not archs:
        return
    fig, axes = plt.subplots(len(archs), 2, figsize=(10, 3.4 * len(archs)), sharey=True, squeeze=False)
    for r, a in enumerate(archs):
        res = {DISPLAY[g]: sweeps(a, g) for g in AUGS if sweeps(a, g)}
        for c, fam in enumerate(("hematoxylin", "eosin")):
            ax = axes[r, c]
            plot_robustness_curve(ax, res, fam, colors={DISPLAY[g]: AUG_COLOR[g] for g in AUG_COLOR})
            ax.set_title(f"{DISPLAY[a]}: {fam} shift")
            ax.set_ylim(0, 1)
            if c:
                ax.set_ylabel("")
        axes[r, 0].legend(loc="lower center")
    fig.suptitle("Does augmentation fix it? (±1 std over 3 seeds)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "fig4_augmentation.png")


def fig_per_class():
    arch = "resnet18" if sweeps("resnet18", "none") else (available_archs() or [None])[0]
    if arch is None:
        return
    shifts = {"Pale slide (α_H = α_E = 0.5)": (0.5, 0.5), "Dark slide (α_H = α_E = 1.5)": (1.5, 1.5)}
    rcols = [f"recall_{c}" for c in CLASS_NAMES]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (title, (h, e)) in zip(axes, shifts.items()):
        series = {"Clean (no augmentation)": [f[f.family == "clean"][rcols].iloc[0] for f in sweeps(arch, "none")]}
        for g in ("none", "stain"):
            series[f"Shifted, {DISPLAY[g].lower()}"] = [
                f[(f.family == "joint") & (f.h_scale == h) & (f.e_scale == e)][rcols].iloc[0] for f in sweeps(arch, g)]
        y = np.arange(len(CLASS_NAMES))
        hgt = 0.26
        for i, (name, vals) in enumerate(series.items()):
            m = np.mean(vals, axis=0); s = np.std(vals, axis=0)
            ax.barh(y + (i - 1) * hgt, m, height=hgt * 0.9, xerr=s, color=[MUTED, SERIES[0], SERIES[2]][i],
                    label=name, error_kw={"ecolor": INK_2, "elinewidth": 0.8})
        ax.set_yticks(y, CLASS_NAMES)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("Recall")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[1].legend(loc="lower right", fontsize=8)
    fig.suptitle(f"Which tissue breaks first? {DISPLAY[arch]}, mean ± std over 3 seeds",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "fig5_per_class.png")


def fig_confusion():
    path = CSV / "details" / "resnet18_none_s0.pkl"
    if not path.exists():
        return
    d = pickle.load(open(path, "rb"))
    get = lambda spec: d["details"][d["specs"].index(spec)]["confusion"]  # noqa: E731
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    plot_confusion(axes[0], get(ShiftSpec()), CLASS_NAMES)
    axes[0].set_title("Clean")
    plot_confusion(axes[1], get(ShiftSpec("joint", h_scale=0.5, e_scale=0.5)), CLASS_NAMES)
    axes[1].set_title("Pale slide (α_H = α_E = 0.5)")
    fig.suptitle("ResNet-18 (no augmentation, seed 0): row-normalised confusion matrices",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "fig6_confusion.png")


def fig_calibration():
    rel_path, cal_path = CSV / "reliability.csv", CSV / "calibration.csv"
    if not rel_path.exists() or not cal_path.exists():
        return
    rel, cal = pd.read_csv(rel_path), pd.read_csv(cal_path)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    run = "resnet18_none_s0"
    tables = {s: rel[(rel.run == run) & (rel["shift"] == s)] for s in ("clean", "H x0.5", "joint x0.5")}
    plot_reliability(axes[0], tables)
    axes[0].set_title("Reliability: ResNet-18, no augmentation")
    axes[0].legend(loc="upper left", fontsize=8)

    ax = axes[1]
    for i, a in enumerate(a for a in ("smallcnn", "resnet18") if (cal.run.str.startswith(a + "_none")).any()):
        d = cal[cal.run.str.startswith(f"{a}_none") & cal.family.isin(["hematoxylin", "clean"])]
        g = d.groupby("h_scale")[["ece", "ece_ts"]].mean().reset_index()
        ax.plot(g.h_scale, g.ece, color=ARCH_COLOR[a], marker=MARKERS[i], label=f"{DISPLAY[a]}, raw")
        ax.plot(g.h_scale, g.ece_ts, color=ARCH_COLOR[a], marker=MARKERS[i], linestyle="--",
                label=f"{DISPLAY[a]}, temperature-scaled")
    ax.axvline(1.0, color=AXIS, linewidth=1, zorder=0)
    ax.set_xlabel("Hematoxylin scale α_H")
    ax.set_ylabel("Expected calibration error")
    ax.set_title("Calibration error vs. hematoxylin shift")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "fig8_calibration.png")


def fig_control():
    mag_path = CSV / "shift_magnitude.csv"
    archs = [a for a in ("resnet18", "smallcnn") if sweeps(a, "none")]
    if not mag_path.exists() or not archs:
        return
    mag = pd.read_csv(mag_path)
    keys = ["family", "h_scale", "e_scale", "h_bias", "e_bias", "factor"]
    fig, axes = plt.subplots(1, len(archs), figsize=(5.2 * len(archs), 4.2), sharey=True, squeeze=False)
    fams = ["hematoxylin", "eosin", "brightness", "contrast"]
    for ax, a in zip(axes[0], archs):
        acc = pd.concat(sweeps(a, "none")).groupby(keys, as_index=False).accuracy.mean()
        m = acc.merge(mag, on=keys)
        for i, fam in enumerate(fams):
            d = m[m.family == fam].copy()
            col = {"hematoxylin": "h_scale", "eosin": "e_scale"}.get(fam, "factor")
            for side, ls in ((d[col] < 1, "-"), (d[col] > 1, ":")):
                dd = pd.concat([d[side], m[m.family == "clean"]]).sort_values("delta_e")
                ax.plot(dd.delta_e, dd.accuracy, color=SERIES[i], marker=MARKERS[i], linestyle=ls,
                        label=fam if ls == "-" else None)
        ax.set_xlabel("Mean colour change ΔE (CIE76)")
        ax.set_title(DISPLAY[a])
        ax.set_ylim(0, 1)
    axes[0, 0].set_ylabel("Accuracy")
    axes[0, 0].legend(title="solid: factor < 1, dotted: > 1", fontsize=8, title_fontsize=7)
    fig.suptitle("Stain shift vs. ordinary colour change of the same size", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "fig9_control.png")


def fig_real_vs_simulated():
    path = CSV / "real_vs_simulated.csv"
    if not path.exists():
        return
    m = pd.read_csv(path)
    datasets = [d for d in ("kather2016_64px", "nonorm") if (m.dataset == d).any()]
    titles = {"kather2016_64px": "Kather 2016 (independent cohort)", "nonorm": "NCT-100K un-normalised"}
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.4 * len(datasets), 4.4), squeeze=False)
    for ax, dname in zip(axes[0], datasets):
        d = m[m.dataset == dname].copy()
        d["arch"] = d.run.str.rsplit("_", n=2).str[0]
        d["aug"] = d.run.str.rsplit("_", n=2).str[1]
        for a in ("smallcnn", "resnet18", "phikon"):
            for j, g in enumerate(AUGS):
                dd = d[(d.arch == a) & (d.aug == g)]
                if len(dd):
                    ax.scatter(dd.robustness_score, dd.accuracy, s=46, color=ARCH_COLOR[a], marker=MARKERS[j],
                               edgecolor="#fcfcfb", linewidth=1.5, label=f"{DISPLAY[a]}, {DISPLAY[g].lower()}")
        rho = d[["robustness_score", "accuracy"]].corr(method="spearman").iloc[0, 1]
        ax.set_title(f"{titles[dname]}: Spearman ρ = {rho:.2f}")
        ax.set_xlabel("Simulated robustness score")
        ax.set_ylabel("Accuracy on real stain variation")
        ax.margins(y=0.08)  # keep the top markers inside the frame
    axes[0, -1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, "fig10_real_vs_simulated.png")


def fig_training_curves():
    import json

    from common import CKPT
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, a in zip(axes, ("smallcnn", "resnet18")):
        for g in AUGS:
            for s in SEEDS:
                p = CKPT / f"{a}_{g}_s{s}.json"
                if p.exists():
                    h = pd.DataFrame(json.loads(p.read_text())["history"])
                    ax.plot(h.epoch, h.val_acc, color=AUG_COLOR[g], alpha=0.8,
                            label=DISPLAY[g] if s == 0 else None)
        ax.set_title(DISPLAY[a])
        ax.set_xlabel("Epoch")
    axes[0].set_ylabel("Validation accuracy")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "fig0_training_curves.png")


def main():
    use_style()
    for f in (fig_examples, fig_training_curves, fig_robustness_curves, fig_heatmaps, fig_augmentation,
              fig_per_class, fig_confusion, fig_calibration, fig_control, fig_real_vs_simulated):
        try:
            f()
        except Exception as e:  # keep going so one missing input doesn't block the rest
            print(f"{f.__name__} failed: {e!r}")


if __name__ == "__main__":
    main()
