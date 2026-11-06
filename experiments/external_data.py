"""Readers for the external Zenodo datasets (read straight from the zip files).

* CRC-VAL-HE-7K (Kather et al. 2019): the original 224 px images behind the
  PathMNIST test split. Used to check our resizing reproduces MedMNIST's.
* NCT-CRC-HE-100K-NONORM (Kather et al. 2019): the PathMNIST training images
  *before* Macenko colour normalisation, i.e. with their real stain variation.
* Kather 2016 texture tiles: 5,000 colorectal patches (150 px) from a
  different cohort and an earlier, independent scanning/staining process.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from common import DATA

PROCESSED = DATA.parent / "processed"
RESAMPLE = {"bicubic": Image.BICUBIC, "bilinear": Image.BILINEAR, "lanczos": Image.LANCZOS,
            "box": Image.BOX, "nearest": Image.NEAREST, "hamming": Image.HAMMING}

KATHER2016_ZIP = DATA / "Kather_texture_2016_image_tiles_5000.zip"
CRCVAL_ZIP = DATA / "CRC-VAL-HE-7K.zip"
NONORM_ZIP = DATA / "NCT-CRC-HE-100K-NONORM.zip"
NCT_CODES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]

# Kather 2016 class -> PathMNIST classes that count as correct.
# "Stroma" in 2016 includes smooth muscle; "debris" includes mucus (per the 2016 paper).
KATHER2016_MAP: Dict[str, Optional[List[str]]] = {
    "TUMOR": ["TUM"], "STROMA": ["STR", "MUS"], "COMPLEX": None, "LYMPHO": ["LYM"],
    "DEBRIS": ["DEB", "MUC"], "MUCOSA": ["NORM"], "ADIPOSE": ["ADI"], "EMPTY": ["BACK"],
}


def _members(zf: zipfile.ZipFile) -> List[str]:
    return sorted(n for n in zf.namelist()
                  if n.lower().endswith((".tif", ".tiff", ".png", ".jpg")) and "__MACOSX" not in n)


def _folder(name: str) -> str:
    return Path(name).parent.name


def read_zip(path: Path, size: int, method: str = "bicubic", limit: Optional[int] = None
             ) -> Tuple[torch.Tensor, List[str], List[str]]:
    """Return (uint8 images (N, 3, size, size), folder name per image, file names)."""
    cache = PROCESSED / f"{path.stem}_{size}_{method}{'_' + str(limit) if limit else ''}.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        x = torch.from_numpy(d["x"]).permute(0, 3, 1, 2).contiguous()
        return x, [str(f) for f in d["folders"]], [str(n) for n in d["names"]]
    PROCESSED.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as zf:
        names = _members(zf)
        if limit:
            names = names[:limit]
        imgs = np.empty((len(names), size, size, 3), dtype=np.uint8)
        for i, n in enumerate(names):
            with Image.open(io.BytesIO(zf.read(n))) as im:
                imgs[i] = np.asarray(im.convert("RGB").resize((size, size), RESAMPLE[method]))
            if i % 10000 == 0:
                print(f"  {path.name}: {i}/{len(names)}", flush=True)
    folders = [_folder(n) for n in names]
    np.savez(cache, x=imgs, folders=np.array(folders), names=np.array(names))
    return torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous(), folders, names


def kather2016(size: int = 64, method: str = "bicubic"):
    """Images, PathMNIST accept-sets per image, and the 2016 class name per image."""
    x, folders, _ = read_zip(KATHER2016_ZIP, size, method)
    cls = [f.split("_", 1)[1] for f in folders]  # "01_TUMOR" -> "TUMOR"
    keep = [i for i, c in enumerate(cls) if KATHER2016_MAP[c] is not None]
    accept = torch.zeros(len(keep), len(NCT_CODES), dtype=torch.bool)
    for j, i in enumerate(keep):
        for code in KATHER2016_MAP[cls[i]]:
            accept[j, NCT_CODES.index(code)] = True
    return x[keep], accept, [cls[i] for i in keep]


def nct_labels(folders: List[str]) -> torch.Tensor:
    return torch.tensor([NCT_CODES.index(f) for f in folders])
