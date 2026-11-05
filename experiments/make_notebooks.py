"""Generate the two demo notebooks in notebooks/ (then execute them with nbconvert)."""
from __future__ import annotations

import nbformat as nbf

from common import ROOT

SETUP = """import sys, pathlib
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np, torch, matplotlib.pyplot as plt
from stainshift import apply_stain_shift, rgb_to_hed, ShiftSpec, apply_shift
from stainshift.data import load_pathmnist, CLASS_NAMES
from stainshift.plots import use_style
use_style()
data = load_pathmnist(str(ROOT / "data/raw"), 64)"""


def explore():
    nb = nbf.v4.new_notebook()
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb.cells = [
        md("# 01: Exploring PathMNIST and stain space\n\n"
           "What the data looks like, how many images per class, and what the "
           "hematoxylin / eosin channels of an image actually contain."),
        code(SETUP),
        md("## Class balance"),
        code("""for split, (x, y) in data.items():
    counts = torch.bincount(y, minlength=9).tolist()
    print(f"{split:5s} n={len(y):6d}  " + "  ".join(f"{c[:5]}:{n}" for c, n in zip(CLASS_NAMES, counts)))"""),
        md("## One example per class"),
        code("""x, y = data["train"]
fig, axes = plt.subplots(1, 9, figsize=(14, 2))
for c, ax in enumerate(axes):
    i = int(torch.nonzero(y == c)[0])
    ax.imshow(x[i].permute(1, 2, 0)); ax.set_title(CLASS_NAMES[c], fontsize=8); ax.axis("off")"""),
        md("## Splitting an image into stains\n\n"
           "`rgb_to_hed` unmixes each pixel into hematoxylin (H), eosin (E) and a residual (D). "
           "Nuclei light up in H; cytoplasm and stroma in E."),
        code("""img = x[int(torch.nonzero(y == 8)[0])].float() / 255   # a tumour patch
hed = rgb_to_hed(img[None])[0]
fig, axes = plt.subplots(1, 4, figsize=(12, 3))
axes[0].imshow(img.permute(1, 2, 0)); axes[0].set_title("RGB")
for ax, ch, name in zip(axes[1:], hed, ["Hematoxylin", "Eosin", "Residual (D)"]):
    im = ax.imshow(ch, cmap="Blues"); ax.set_title(name); fig.colorbar(im, ax=ax, shrink=0.8)
for ax in axes: ax.axis("off")"""),
        md("## Typical stain concentrations\n\n"
           "This tells us how big a *bias* (offset) is relative to the signal. "
           "The pre-registered augmentation uses biases in ±0.05."),
        code("""sample = x[torch.randperm(len(x))[:2000]].float() / 255
h = rgb_to_hed(sample)
for i, name in enumerate(["H", "E", "D"]):
    v = h[:, i].flatten()
    print(f"{name}: mean {v.mean():.3f}  std {v.std():.3f}  1st pct {v.quantile(0.01):.3f}  99th pct {v.quantile(0.99):.3f}")"""),
        md("## What a shift does"),
        code("""fig, axes = plt.subplots(2, 5, figsize=(11, 4.6))
for j, a in enumerate([0.5, 0.75, 1.0, 1.25, 1.5]):
    axes[0, j].imshow(apply_stain_shift(img, h_scale=a).permute(1, 2, 0)); axes[0, j].set_title(f"H x{a}")
    axes[1, j].imshow(apply_stain_shift(img, e_scale=a).permute(1, 2, 0)); axes[1, j].set_title(f"E x{a}")
for ax in axes.ravel(): ax.axis("off")"""),
    ]
    return nb


def gradcam_demo():
    nb = nbf.v4.new_notebook()
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb.cells = [
        md("# 02: Grad-CAM under stain shift\n\n"
           "Where does the model look, and does that change when the stain changes? "
           "Requires the trained checkpoints (`experiments/run_all.sh`)."),
        code(SETUP + """
from torch import nn
from pytorch_grad_cam import GradCAM
from common import load_trained, normalizer, get_device
device = get_device()"""),
        code("""model = load_trained("resnet18_none_s0", device)
wrapped = nn.Sequential(normalizer(device), model).eval()
cam = GradCAM(model=wrapped, target_layers=[model.gradcam_layer])
x, y = data["test"]
idx = [int(torch.nonzero(y == c)[5]) for c in (3, 7, 8)]   # lymphocytes, stroma, tumour
imgs = x[idx].float().div(255).to(device)"""),
        code("""shifts = {"clean": ShiftSpec(), "H x0.5": ShiftSpec("hematoxylin", h_scale=0.5),
          "E x0.5": ShiftSpec("eosin", e_scale=0.5), "both x0.5": ShiftSpec("joint", h_scale=0.5, e_scale=0.5)}
fig, axes = plt.subplots(len(idx), len(shifts), figsize=(10, 7.5))
for j, (name, spec) in enumerate(shifts.items()):
    xs = apply_shift(imgs, spec)
    heat = cam(input_tensor=xs)
    with torch.no_grad():
        pred = wrapped(xs).argmax(1).cpu()
    for i in range(len(idx)):
        axes[i, j].imshow(xs[i].permute(1, 2, 0).cpu())
        axes[i, j].imshow(heat[i], cmap="magma", alpha=0.45)
        axes[i, j].set_title(f"{name}\\npred: {CLASS_NAMES[pred[i]]}", fontsize=8)
        axes[i, j].axis("off")
plt.tight_layout()"""),
        md("## Summary statistics\n\n`experiments/gradcam.py` computes these over 450 test images."),
        code("""import pandas as pd
s = pd.read_csv(ROOT / "results/csv/gradcam_summary.csv")
s[s.run == "resnet18_none_s0"]"""),
    ]
    return nb


def main():
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    nbf.write(explore(), out / "01_explore_data.ipynb")
    nbf.write(gradcam_demo(), out / "02_gradcam_demo.ipynb")
    print("notebooks written")


if __name__ == "__main__":
    main()
