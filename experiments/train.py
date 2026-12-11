"""E1 / E3: train one model on PathMNIST.

    python experiments/train.py --arch resnet18 --aug stain --seed 0

--aug none         flips only (E1 baseline)
--aug colorjitter  flips + per-image ColorJitter (E3 comparison)
--aug stain        flips + random H&E stain shift (E3 fix)
--aug combined     flips + stain shift, then ColorJitter (exploratory, added after the results)
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn.functional as F

from common import (CKPT, JITTER_AUG, LR, STAIN_AUG, get_device, load_data, normalizer,
                    random_flips, run_name, seed_everything)
from stainshift import BatchColorJitter, RandomStainShift
from stainshift.data import TensorLoader
from stainshift.models import build_model


@torch.no_grad()
def accuracy(model, loader, norm) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        correct += (model(norm(x)).argmax(1) == y).sum().item()
        total += len(y)
    return correct / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["smallcnn", "resnet18"], required=True)
    p.add_argument("--aug", choices=["none", "colorjitter", "stain", "combined"], default="none")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-batches", type=int, default=None, help="smoke-test limit per epoch")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    name = run_name(args.arch, args.aug, args.seed)
    if (CKPT / f"{name}.json").exists() and not args.force:
        print(f"{name}: already trained, skipping (use --force to retrain)")
        return

    seed_everything(args.seed)
    device = get_device()
    data = load_data()
    g = torch.Generator().manual_seed(args.seed)
    train = TensorLoader(*data["train"], batch_size=args.batch_size, shuffle=True,
                         device=device, generator=g, drop_last=True)
    val = TensorLoader(*data["val"], batch_size=1024, device=device)
    norm = normalizer(device)
    aug = {"none": None,
           "colorjitter": BatchColorJitter(**JITTER_AUG, generator=g),
           "stain": RandomStainShift(**STAIN_AUG, generator=g),
           # Dye changes first, then scanner-like brightness/contrast/saturation/hue changes.
           "combined": torch.nn.Sequential(RandomStainShift(**STAIN_AUG, generator=g),
                                           BatchColorJitter(**JITTER_AUG, generator=g))}[args.aug]

    model = build_model(args.arch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR[args.arch])

    best, best_epoch, bad, history = -1.0, -1, 0, []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for i, (x, y) in enumerate(train):
            if args.max_batches and i >= args.max_batches:
                break
            x = random_flips(x, g)
            if aug is not None:
                x = aug(x)
            loss = F.cross_entropy(model(norm(x)), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += loss.item() * len(y)
            seen += len(y)
        val_acc = accuracy(model, val, norm)
        history.append({"epoch": epoch, "train_loss": running / seen, "val_acc": val_acc,
                        "elapsed_s": round(time.time() - t0, 1)})
        print(f"{name} epoch {epoch}: loss {running / seen:.4f}  val acc {val_acc:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        if val_acc > best:
            best, best_epoch, bad = val_acc, epoch, 0
            torch.save(model.state_dict(), CKPT / f"{name}.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"{name}: early stop at epoch {epoch}")
                break

    meta = {"run": name, "arch": args.arch, "aug": args.aug, "seed": args.seed,
            "best_epoch": best_epoch, "best_val_acc": best, "train_time_s": round(time.time() - t0, 1),
            "lr": LR[args.arch], "batch_size": args.batch_size, "device": str(device),
            "history": history}
    (CKPT / f"{name}.json").write_text(json.dumps(meta, indent=2))
    print(f"{name}: best val acc {best:.4f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
