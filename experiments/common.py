"""Shared paths, settings and helpers for the experiment scripts."""
from __future__ import annotations

import json
import os
import random
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stainshift.data import CLASS_NAMES, Normalize, channel_stats, load_pathmnist  # noqa: E402
from stainshift.models import build_model  # noqa: E402

# Overridable so smoke tests can run on synthetic data without touching real results.
DATA = Path(os.environ.get("STAINSHIFT_DATA", ROOT / "data" / "raw"))
RESULTS = Path(os.environ.get("STAINSHIFT_RESULTS", ROOT / "results"))
CKPT = RESULTS / "checkpoints"
CSV = RESULTS / "csv"
FIG = RESULTS / "figures"
for d in (CKPT, CSV, FIG):
    d.mkdir(parents=True, exist_ok=True)

SIZE = 64
ARCHS = ("smallcnn", "resnet18")
AUGS = ("none", "colorjitter", "stain", "combined")
SEEDS = (0, 1, 2)
LR = {"smallcnn": 1e-3, "resnet18": 1e-4}
DISPLAY = {"smallcnn": "SmallCNN", "resnet18": "ResNet-18", "phikon": "Phikon (frozen)",
           "none": "No augmentation", "colorjitter": "ColorJitter", "stain": "Stain augmentation",
           "combined": "Stain + ColorJitter"}
# Bias ±0.02 (not ±0.05): matches ColorJitter's mean ΔE; see HYPOTHESES.md, amendment 1.
STAIN_AUG = dict(scale=(0.7, 1.3), bias=(-0.02, 0.02))
JITTER_AUG = dict(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_name(arch: str, aug: str, seed: int) -> str:
    return f"{arch}_{aug}_s{seed}"


def parse_run(name: str):
    arch, aug, s = name.rsplit("_", 2)
    return arch, aug, int(s[1:])


@lru_cache(maxsize=1)
def load_data():
    return load_pathmnist(str(DATA), SIZE)


def norm_stats():
    """Training-set channel mean/std, cached in results/norm_stats.json."""
    path = RESULTS / "norm_stats.json"
    if path.exists():
        d = json.loads(path.read_text())
        return tuple(d["mean"]), tuple(d["std"])
    mean, std = channel_stats(load_data()["train"][0])
    path.write_text(json.dumps({"mean": mean, "std": std}, indent=2))
    return mean, std


def normalizer(device) -> Normalize:
    return Normalize(*norm_stats()).to(device)


def load_trained(name: str, device) -> torch.nn.Module:
    arch, _, _ = parse_run(name)
    model = build_model(arch)
    model.load_state_dict(torch.load(CKPT / f"{name}.pt", map_location="cpu"))
    return model.to(device).eval()


def trained_runs():
    """Names of all trained CNN runs, in a stable order."""
    return [run_name(a, g, s) for a in ARCHS for g in AUGS for s in SEEDS
            if (CKPT / f"{run_name(a, g, s)}.pt").exists()]


def random_flips(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Independent random horizontal and vertical flips per image (tissue has no 'up')."""
    n = x.shape[0]
    h = (torch.rand(n, generator=g) < 0.5).to(x.device).view(-1, 1, 1, 1)
    v = (torch.rand(n, generator=g) < 0.5).to(x.device).view(-1, 1, 1, 1)
    x = torch.where(h, x.flip(3), x)
    return torch.where(v, x.flip(2), x)


__all__ = ["CLASS_NAMES"]
