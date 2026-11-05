"""PathMNIST loading and a fast in-memory batch loader."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

import numpy as np
import torch

# PathMNIST label order (NCT-CRC-HE-100K folder codes, alphabetical).
CLASS_CODES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
CLASS_NAMES = ["adipose", "background", "debris", "lymphocytes", "mucus",
               "smooth muscle", "normal mucosa", "stroma", "tumor"]


def load_pathmnist(root: str = "data/raw", size: int = 64,
                   download: bool = True) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """Return ``{split: (images uint8 (N, 3, H, W), labels int64 (N,))}``."""
    path = Path(root) / (f"pathmnist_{size}.npz" if size != 28 else "pathmnist.npz")
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        import medmnist

        path.parent.mkdir(parents=True, exist_ok=True)
        medmnist.PathMNIST(split="train", size=size, download=True, root=str(path.parent))
    npz = np.load(path)
    out = {}
    for split in ("train", "val", "test"):
        x = torch.from_numpy(npz[f"{split}_images"]).permute(0, 3, 1, 2).contiguous()
        y = torch.from_numpy(npz[f"{split}_labels"]).view(-1).long()
        out[split] = (x, y)
    return out


def channel_stats(images: torch.Tensor) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Per-channel mean and std of uint8 images (N, 3, H, W), in [0, 1] units."""
    x = images.float().div_(255)
    return (tuple(x.mean(dim=(0, 2, 3)).tolist()), tuple(x.std(dim=(0, 2, 3)).tolist()))


class Normalize(torch.nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean.to(x.device)) / self.std.to(x.device)


class TensorLoader:
    """Iterate over in-memory uint8 images in batches of float [0, 1] tensors.

    Much faster than a DataLoader for small images that fit in memory: the
    whole dataset can live on the GPU and batches are just slices.
    """

    def __init__(self, images: torch.Tensor, labels: torch.Tensor, batch_size: int = 256,
                 shuffle: bool = False, device: Optional[torch.device] = None,
                 generator: Optional[torch.Generator] = None, drop_last: bool = False):
        self.images = images.to(device) if device is not None else images
        self.labels = labels.to(self.images.device)
        self.batch_size, self.shuffle = batch_size, shuffle
        self.generator, self.drop_last = generator, drop_last

    def __len__(self) -> int:
        n = len(self.labels)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        n = len(self.labels)
        order = (torch.randperm(n, generator=self.generator) if self.shuffle
                 else torch.arange(n)).to(self.images.device)
        for i in range(len(self)):
            idx = order[i * self.batch_size:(i + 1) * self.batch_size]
            yield self.images[idx].float().div_(255), self.labels[idx]
