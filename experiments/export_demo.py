"""Copy the demo's model weights and example images into app/ (run after training)."""
from __future__ import annotations

import shutil

import torch
from PIL import Image

from common import CKPT, CLASS_NAMES, RESULTS, ROOT, load_data, norm_stats

APP = ROOT / "app"


def main():
    (APP / "models").mkdir(exist_ok=True)
    (APP / "examples").mkdir(exist_ok=True)
    for name in ("resnet18_none_s0", "resnet18_stain_s0"):
        shutil.copy(CKPT / f"{name}.pt", APP / "models" / f"{name}.pt")
    norm_stats()
    shutil.copy(RESULTS / "norm_stats.json", APP / "models" / "norm_stats.json")
    x, y = load_data()["test"]
    for c, cname in enumerate(CLASS_NAMES):
        i = int(torch.nonzero(y == c)[0])
        Image.fromarray(x[i].permute(1, 2, 0).numpy()).save(APP / "examples" / f"{c}_{cname.replace(' ', '_')}.png")
    # Spaces needs the package next to app.py.
    shutil.copytree(ROOT / "stainshift", APP / "stainshift", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    print(f"demo assets written to {APP}")


if __name__ == "__main__":
    main()
