"""Download every dataset into data/raw/, resuming partial downloads.

    python experiments/download_data.py              # everything (~13.8 GB)
    python experiments/download_data.py --skip-nonorm  # without the 11.7 GB NONORM set
"""
from __future__ import annotations

import argparse
import subprocess

from common import DATA

FILES = {
    "pathmnist_64.npz": ("https://zenodo.org/records/10519652/files/pathmnist_64.npz", 1_069_422_170),
    "Kather_texture_2016_image_tiles_5000.zip": (
        "https://zenodo.org/records/53169/files/Kather_texture_2016_image_tiles_5000.zip", 258_098_431),
    "CRC-VAL-HE-7K.zip": ("https://zenodo.org/records/1214456/files/CRC-VAL-HE-7K.zip", 800_276_929),
    "NCT-CRC-HE-100K-NONORM.zip": (
        "https://zenodo.org/records/1214456/files/NCT-CRC-HE-100K-NONORM.zip", 11_726_652_899),
}


def fetch(name: str, url: str, size: int, attempts: int = 50):
    path = DATA / name
    for i in range(attempts):
        if path.exists() and path.stat().st_size == size:
            print(f"ok      {name}")
            return
        print(f"fetch   {name} ({path.stat().st_size if path.exists() else 0:,} / {size:,} bytes)", flush=True)
        subprocess.run(["curl", "-fL", "--retry", "10", "--retry-delay", "5", "-C", "-",
                        "-o", str(path), url], check=False)
    raise RuntimeError(f"could not download {name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-nonorm", action="store_true")
    args = p.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    for name, (url, size) in FILES.items():
        if args.skip_nonorm and "NONORM" in name:
            continue
        fetch(name, url, size)


if __name__ == "__main__":
    main()
