"""Extension: a frozen pathology foundation model (Phikon) with a linear probe.

Phikon (Owkin, ViT-B/16 trained with iBOT on 40M TCGA tiles) is frozen. Only a
linear head is trained, on clean features ("none") or on features of
stain-shifted training images ("stain"). The expensive encoder pass is shared
by every head during the sweep.

    python experiments/foundation.py            # features -> probes -> sweep
"""
from __future__ import annotations

import argparse
import json
import pickle
import time

import torch
import torch.nn.functional as F

from common import (CKPT, CLASS_NAMES, CSV, RESULTS, SEEDS, STAIN_AUG, get_device, load_data,
                    random_flips, seed_everything)
from stainshift import RandomStainShift, apply_shift, make_grid
from stainshift.data import TensorLoader
from stainshift.evaluate import ShiftAccumulator, results_frame
from stainshift.models import PhikonEncoder, ProbeHead

FEATS = RESULTS / "features"
PROBE_AUGS = ("none", "stain")


def encoder_on(device) -> PhikonEncoder:
    enc = PhikonEncoder().to(device)
    if device.type in ("mps", "cuda"):
        enc.vit.half()
    return enc


@torch.no_grad()
def extract(enc, x, y, tag, device, batch=256, aug_seed=None):
    path = FEATS / f"{tag}.pt"
    if path.exists():
        return torch.load(path)
    FEATS.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(aug_seed) if aug_seed is not None else None
    aug = RandomStainShift(**STAIN_AUG, generator=g) if g is not None else None
    out, t0 = [], time.time()
    for i, (xb, _) in enumerate(TensorLoader(x, y, batch_size=batch, device=device)):
        if aug is not None:
            xb = aug(random_flips(xb, g))
        out.append(enc(xb).half().cpu())
        if i % 50 == 0:
            print(f"  {tag}: {i * batch}/{len(y)} ({time.time() - t0:.0f}s)", flush=True)
    feats = torch.cat(out)
    torch.save(feats, path)
    return feats


def train_probe(train_f, train_y, val_f, val_y, seed, device, epochs=40, patience=5):
    seed_everything(seed)
    mean, std = train_f.float().mean(0), train_f.float().std(0)
    head = ProbeHead(mean, std).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    tf, ty = train_f.float().to(device), train_y.to(device)
    vf, vy = val_f.float().to(device), val_y.to(device)
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(1, epochs + 1):
        head.train()
        for idx in torch.randperm(len(ty), generator=g).to(device).split(1024):
            loss = F.cross_entropy(head(tf[idx]), ty[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            acc = (head(vf).argmax(1) == vy).float().mean().item()
        history.append({"epoch": epoch, "val_acc": acc})
        if acc > best:
            best, bad = acc, 0
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    head.load_state_dict(best_state)
    return head.eval(), best, history


@torch.no_grad()
def sweep(enc, heads, device, grid="default", batch=256):
    test_x, test_y = load_data()["test"]
    specs = make_grid(grid)
    accs = {n: [ShiftAccumulator(len(CLASS_NAMES), 15, device) for _ in specs] for n in heads}
    t0 = time.time()
    loader = TensorLoader(test_x, test_y, batch_size=batch, device=device)
    for b, (x, y) in enumerate(loader):
        for i, spec in enumerate(specs):
            f = enc(apply_shift(x, spec))
            for n, head in heads.items():
                accs[n][i].update(y, head(f).softmax(1))
        print(f"  sweep batch {b + 1}/{len(loader)} ({time.time() - t0:.0f}s)", flush=True)
    out = {}
    for n in heads:
        details = [a.finish() for a in accs[n]]
        df = results_frame(specs, details, CLASS_NAMES)
        df.insert(0, "run", n)
        (CSV / "sweeps").mkdir(parents=True, exist_ok=True)
        df.to_csv(CSV / "sweeps" / f"{n}.csv", index=False)
        (CSV / "details").mkdir(parents=True, exist_ok=True)
        with open(CSV / "details" / f"{n}.pkl", "wb") as fh:
            pickle.dump({"specs": specs, "details": details}, fh)
        out[n] = df
    return out


def stratified_subset(y: torch.Tensor, n: int, seed: int = 0) -> torch.Tensor:
    """Indices of ~n examples with the same class proportions as y."""
    g = torch.Generator().manual_seed(seed)
    idx = []
    for c in y.unique():
        members = torch.nonzero(y == c).view(-1)
        k = round(n * len(members) / len(y))
        idx.append(members[torch.randperm(len(members), generator=g)[:k]])
    return torch.cat(idx).sort().values


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aug-views", type=int, default=2,
                   help="stain-shifted copies of the training subset for the 'stain' probe")
    p.add_argument("--train-subset", type=int, default=20000,
                   help="stratified training images for the linear probes (0 = all ~90k)")
    p.add_argument("--grid", default="stain",
                   help="shift grid for the sweep; 'stain' skips the brightness/contrast controls")
    p.add_argument("--skip-sweep", action="store_true")
    args = p.parse_args()

    device = get_device()
    data = load_data()
    enc = encoder_on(device)
    (tx, ty), (vx, vy) = data["train"], data["val"]
    if args.train_subset and args.train_subset < len(ty):
        keep = stratified_subset(ty, args.train_subset)
        tx, ty = tx[keep], ty[keep]
        print(f"linear probes use a stratified subset of {len(ty)} training images")
    tag = f"train{len(ty)}"  # cache key includes the subset size
    feats = {"train": extract(enc, tx, ty, f"{tag}_clean", device),
             "val": extract(enc, vx, vy, "val_clean", device)}
    views = [extract(enc, tx, ty, f"{tag}_stain_v{k}", device, aug_seed=100 + k)
             for k in range(args.aug_views)]

    heads = {}
    for aug in PROBE_AUGS:
        f_train = feats["train"] if aug == "none" else torch.cat(views)
        y_train = ty if aug == "none" else ty.repeat(len(views))
        for seed in SEEDS:
            name = f"phikon_{aug}_s{seed}"
            head, best, history = train_probe(f_train, y_train, feats["val"], vy, seed, device)
            torch.save(head.state_dict(), CKPT / f"{name}.pt")
            (CKPT / f"{name}.json").write_text(json.dumps(
                {"run": name, "arch": "phikon", "aug": aug, "seed": seed,
                 "best_val_acc": best, "history": history}, indent=2))
            print(f"{name}: val acc {best:.4f}", flush=True)
            heads[name] = head

    if not args.skip_sweep:
        for name, df in sweep(enc, heads, device, args.grid).items():
            clean = df.loc[df.family == "clean", "accuracy"].item()
            print(f"{name}: clean {clean:.4f}  robustness {df[df.family == 'joint'].accuracy.mean():.4f}")


if __name__ == "__main__":
    main()
