"""E4: Grad-CAM under stain shift.

Qualitative: heatmaps for 3 test images per class at clean, mild (α=0.7) and
strong (α=0.5) joint stain shifts, for each architecture with and without
stain augmentation (seed 0).

Quantitative (50 images per class):
  * stability: Pearson correlation between the clean and the shifted heatmap,
    split by whether the prediction flipped;
  * nuclei focus: share of heatmap mass on hematoxylin-rich pixels (top 25%
    of the clean image's H concentration).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from pytorch_grad_cam import GradCAM
from torch import nn

from common import CLASS_NAMES, CSV, DISPLAY, FIG, get_device, load_data, load_trained, normalizer
from stainshift import ShiftSpec, apply_shift, rgb_to_hed
from stainshift.plots import INK_2, use_style

SHIFTS = {
    "clean": ShiftSpec(),
    "mild (α=0.7)": ShiftSpec("joint", h_scale=0.7, e_scale=0.7),
    "strong (α=0.5)": ShiftSpec("joint", h_scale=0.5, e_scale=0.5),
}
EXTRA = {"H only α=0.5": ShiftSpec("hematoxylin", h_scale=0.5),
         "E only α=0.5": ShiftSpec("eosin", e_scale=0.5)}
MODELS = [("resnet18", "none"), ("resnet18", "stain"), ("smallcnn", "none"), ("smallcnn", "stain")]


def pick(labels: torch.Tensor, per_class: int, offset: int = 0) -> torch.Tensor:
    return torch.cat([torch.nonzero(labels == c).view(-1)[offset:offset + per_class]
                      for c in range(len(CLASS_NAMES))])


def cams(cam: GradCAM, wrapped: nn.Module, x: torch.Tensor, batch: int = 64):
    heat, preds = [], []
    for xb in x.split(batch):
        with torch.no_grad():
            preds.append(wrapped(xb).argmax(1).cpu())
        heat.append(cam(input_tensor=xb, targets=None))
    return np.concatenate(heat), torch.cat(preds).numpy()


def overlay(img: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    import matplotlib

    colored = matplotlib.colormaps["magma"](heat)[..., :3]
    return np.clip((1 - alpha) * img + alpha * colored, 0, 1)


def panel(x, y, results, title, path, per_class):
    import matplotlib.pyplot as plt

    use_style()
    n_rows, names = len(x), list(results)
    fig, axes = plt.subplots(n_rows, 2 * len(names), figsize=(2 * len(names) * 1.1, n_rows * 1.15))
    for r in range(n_rows):
        for j, sname in enumerate(names):
            img, heat, pred = results[sname]
            a0, a1 = axes[r, 2 * j], axes[r, 2 * j + 1]
            a0.imshow(img[r])
            a1.imshow(overlay(img[r], heat[r]))
            ok = pred[r] == y[r]
            a1.set_title(CLASS_NAMES[pred[r]] + ("" if ok else " (wrong)"), fontsize=6,
                         color=INK_2 if ok else "#d03b3b", pad=2)
            if r == 0:
                a0.set_title(sname, fontsize=7, pad=12, loc="left")
            for a in (a0, a1):
                a.set_xticks([])
                a.set_yticks([])
                a.grid(False)
                for s in a.spines.values():
                    s.set_visible(False)
        if r % per_class == 0:
            axes[r, 0].set_ylabel(CLASS_NAMES[y[r]], fontsize=7, rotation=0, ha="right", va="center")
    fig.suptitle(title + "  (left: shifted image, right: Grad-CAM overlay and prediction)",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 1 - 0.5 / (n_rows * 1.15)))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    device = get_device()
    test_x, test_y = load_data()["test"]
    norm = normalizer(device)
    rows = []
    for arch, aug in MODELS:
        name = f"{arch}_{aug}_s0"
        model = load_trained(name, device)
        wrapped = nn.Sequential(norm, model).eval()
        cam = GradCAM(model=wrapped, target_layers=[model.gradcam_layer])

        # Qualitative panels: 3 per class, and 1 per class for the README.
        for per_class, suffix in ((3, "all"), (1, "main")):
            idx = pick(test_y, per_class)
            x = test_x[idx].float().div(255).to(device)
            res = {}
            for sname, spec in SHIFTS.items():
                xs = apply_shift(x, spec)
                heat, pred = cams(cam, wrapped, xs)
                res[sname] = (xs.permute(0, 2, 3, 1).cpu().numpy(), heat, pred)
            panel(x, test_y[idx].numpy(), res, f"Grad-CAM: {DISPLAY[arch]}, {DISPLAY[aug].lower()}",
                  FIG / f"gradcam_{arch}_{aug}_{suffix}.png", per_class)

        # Quantitative: 50 per class, disjoint from nothing in particular (first 50).
        idx = pick(test_y, 50)
        x = test_x[idx].float().div(255).to(device)
        y = test_y[idx].numpy()
        h = rgb_to_hed(x)[:, 0].cpu().numpy()
        nuclei = h >= np.quantile(h.reshape(len(h), -1), 0.75, axis=1)[:, None, None]
        base_heat, base_pred = cams(cam, wrapped, x)
        for sname, spec in {**SHIFTS, **EXTRA}.items():
            heat, pred = cams(cam, wrapped, apply_shift(x, spec))
            a = base_heat.reshape(len(x), -1)
            b = heat.reshape(len(x), -1)
            a_c, b_c = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
            corr = (a_c * b_c).sum(1) / np.sqrt((a_c ** 2).sum(1) * (b_c ** 2).sum(1) + 1e-12)
            focus = (heat * nuclei).reshape(len(x), -1).sum(1) / (b.sum(1) + 1e-12)
            for i in range(len(x)):
                rows.append({"run": name, "arch": arch, "aug": aug, "shift": sname,
                             "label": CLASS_NAMES[y[i]], "correct_clean": base_pred[i] == y[i],
                             "correct_shifted": pred[i] == y[i], "flipped": pred[i] != base_pred[i],
                             "cam_corr": corr[i], "nuclei_focus": focus[i]})
        print(f"{name}: Grad-CAM done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(CSV / "gradcam_per_image.csv", index=False)
    summary = (df.groupby(["run", "shift", "flipped"])
                 .agg(n=("cam_corr", "size"), cam_corr=("cam_corr", "mean"),
                      nuclei_focus=("nuclei_focus", "mean"))
                 .reset_index())
    summary.to_csv(CSV / "gradcam_summary.csv", index=False)
    print(summary.to_string())


if __name__ == "__main__":
    main()
