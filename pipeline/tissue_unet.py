"""Pixel-level tissue segmentation: a U-Net trained on BCSS, applied to BreakHis.

tissue_seg.py gives one label per 112 x 112 px cell (a UNI linear probe). This
script gives one label per pixel, with the same 7 compartments, so boundaries,
thin structures and "which compartment is this nucleus in" become usable.

BreakHis has no pixel labels, so all pixel supervision comes from BCSS. The
model is made robust to BreakHis at training time:
  * scale: every crop is resampled to one of BreakHis's pixel sizes
    (400x 0.25 | 200x 0.5 | 100x 1.0 | 40x 2.5 um/px, +-20%), so one model
    reads every magnification at its native resolution;
  * colour: strong stain (HED) jitter, brightness/contrast jitter and blur
    during training; BreakHis is Macenko-normalised to a BCSS reference at
    prediction time;
  * optional fine-tuning on a few hand-labelled BreakHis images (QuPath export,
    see TissueUNet_Colab.ipynb), mixed with BCSS so the model does not forget.

Validation holds out whole BCSS institutions (TCGA tissue-source sites), which
measures robustness to an unseen lab/scanner. Dice/IoU are per compartment,
accumulated over all held-out pixels, at each magnification's pixel size.

Subcommands:
  prep     BCSS (or hand-labelled BreakHis) PNGs -> memory-mappable .npy cache
  train    U-Net training with institution-held-out validation
  predict  every BreakHis image -> pixel masks + per-cell maps that
           tissue_analysis.py reads (--maps results/tissue_unet/maps_unet.npz)
  score    Dice of a checkpoint on any prep cache, e.g. hand-labelled BreakHis

Usage (Colab):
  python pipeline/tissue_unet.py prep --bcss /content/bcss --cache /content/bcss_npy
  python pipeline/tissue_unet.py train --cache /content/bcss_npy --fold 0      # validation run
  python pipeline/tissue_unet.py train --cache /content/bcss_npy --fold -1     # final model, all data
  python pipeline/tissue_unet.py predict --ckpt results/tissue_unet/unet_all.pt
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from tissue_seg import BCSS_MPP, CELL, COMPARTMENTS, MPP, cell_tissue, find_pairs, group_mask, institution

Image.MAX_IMAGE_PIXELS = None
C = len(COMPARTMENTS)
IGNORE = 255
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
COLORS = np.array([[214, 39, 40], [247, 182, 210], [31, 119, 180], [127, 127, 127],
                   [255, 221, 87], [44, 160, 44], [148, 103, 189]], np.uint8)


# ---------------------------------------------------------------- prep

def prep(args):
    """Write each image/mask as .npy (memory-mapped during training) plus a table
    of pixel coordinates per class, so crops can be sampled class-balanced."""
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.bcss:
        pairs, base = find_pairs(args.bcss), None
    else:  # hand-labelled BreakHis: images/ + masks/ with compartment indices 0..6, 255 = unlabelled
        pairs = find_pairs(args.breakhis_labels)
        base = "breakhis"
    if args.limit:
        pairs = pairs[: args.limit]
    norm = None
    if base and args.reference:   # same colour normalisation that predict applies to BreakHis
        from preprocess import RobustMacenko
        norm = RobustMacenko(np.array(Image.open(args.reference).convert("RGB")))
    elif base:
        print("warning: no --reference; hand-labelled images are NOT colour-normalised, unlike predict")
    meta, coords, totals = [], {}, np.zeros(C, np.int64)
    rng = np.random.default_rng(0)
    for i, (ip, mp) in enumerate(pairs):
        rgb = np.array(Image.open(ip).convert("RGB"))
        raw = np.array(Image.open(mp))
        raw = raw[..., 0] if raw.ndim == 3 else raw
        mask = group_mask(raw) if base is None else np.where(raw < C, raw, IGNORE).astype(np.uint8)
        if rgb.shape[:2] != mask.shape:
            rgb = cv2.resize(rgb, mask.shape[::-1], interpolation=cv2.INTER_LINEAR)
        if norm is not None:
            rgb = norm(rgb)[0]
        stem = ip.stem
        np.save(args.cache / f"{stem}_img.npy", rgb)
        np.save(args.cache / f"{stem}_mask.npy", mask)
        counts = np.bincount(mask[mask != IGNORE].ravel(), minlength=C)[:C]
        totals += counts
        small = mask[::8, ::8]
        for c in range(C):
            ys, xs = np.nonzero(small == c)
            if len(ys):
                keep = rng.choice(len(ys), min(len(ys), 3000), replace=False)
                coords[f"{i}_{c}"] = np.stack([ys[keep] * 8, xs[keep] * 8], 1).astype(np.int32)
        if base is None:
            mpp = BCSS_MPP
        else:
            m = re.search(r"-(40|100|200|400)-", ip.name)
            if not m:
                raise SystemExit(f"cannot read the magnification from {ip.name} (expected BreakHis naming)")
            mpp = MPP[int(m.group(1))]
        meta.append({"stem": stem, "inst": institution(stem) if base is None else "breakhis",
                     "shape": list(mask.shape), "mpp": mpp, "counts": counts.tolist(), "source": base or "bcss"})
        print(f"  {i + 1}/{len(pairs)} {stem[:40]} {mask.shape}")
    np.savez(args.cache / "coords.npz", **coords)
    (args.cache / "meta.json").write_text(json.dumps(meta, indent=1))
    if base is None:  # colour reference for BreakHis: a tissue-rich central crop of one BCSS image
        best = max(range(len(meta)), key=lambda k: meta[k]["counts"][0] + meta[k]["counts"][1])
        img = np.load(args.cache / f"{meta[best]['stem']}_img.npy", mmap_mode="r")
        h, w = img.shape[:2]
        s = min(2000, h, w)
        Image.fromarray(np.array(img[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2])).save(args.cache / "reference.png")
    print("labelled pixels per compartment:")
    for c in range(C):
        print(f"  {COMPARTMENTS[c]:14s} {totals[c] / totals.sum():6.2%}")
    print(f"wrote {args.cache}  ({len(meta)} images)")


# ---------------------------------------------------------------- data

def augment(img: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Colour/blur augmentation only (geometry is done jointly with the mask)."""
    from skimage.color import hed2rgb, rgb2hed
    x = img.astype(np.float32) / 255
    if rng.random() < 0.8:  # stain jitter: rescale and shift hematoxylin / eosin / DAB amounts
        hed = rgb2hed(x)
        a = rng.uniform(1 - 0.3 * strength, 1 + 0.3 * strength, 3)
        b = rng.uniform(-0.01, 0.01, 3) * strength
        x = np.clip(hed2rgb(hed * a + b), 0, 1).astype(np.float32)
    if rng.random() < 0.8:  # brightness / contrast / saturation
        x = (x - x.mean()) * rng.uniform(0.8, 1.2) + x.mean() + rng.uniform(-0.08, 0.08)
        g = x.mean(2, keepdims=True)
        x = g + (x - g) * rng.uniform(0.7, 1.3)
    if rng.random() < 0.3:  # BreakHis images are often softer than TCGA scans
        k = rng.uniform(0.5, 1.5)
        x = cv2.GaussianBlur(x, (0, 0), k)
    if rng.random() < 0.2:
        x = x + rng.normal(0, 0.02, x.shape).astype(np.float32)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def to_input(img: np.ndarray) -> torch.Tensor:
    x = (img.astype(np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


class Crops(Dataset):
    """Random class-balanced crops, each resampled to a BreakHis pixel size."""

    def __init__(self, caches, items, n, size, mpps, aug=True, mix=None, class_power=0.5):
        self.caches, self.items, self.n, self.size, self.mpps, self.aug = caches, items, n, size, mpps, aug
        self.coords = {c: dict(np.load(c / "coords.npz")) for c in set(caches)}   # plain arrays: picklable for workers
        self.mm = {}
        srcs = sorted(set(it["source"] for it in items))
        self.mix = mix or {s: 1 / len(srcs) for s in srcs}
        self.by_source = {s: [k for k, it in enumerate(items) if it["source"] == s] for s in srcs}
        tot = np.zeros(C)
        for it in items:
            tot += it["counts"]
        w = np.where(tot > 0, (tot / tot.sum()) ** class_power, 0)   # flatten the class imbalance
        self.class_p = w / w.sum()

    def __len__(self):
        return self.n

    def array(self, k, kind):
        key = (k, kind)
        if key not in self.mm:
            self.mm[key] = np.load(self.caches[k] / f"{self.items[k]['stem']}_{kind}.npy", mmap_mode="r")
        return self.mm[key]

    def __getitem__(self, j):
        rng = np.random.default_rng([torch.initial_seed() % 2 ** 31, j])
        src = rng.choice(list(self.mix), p=np.array(list(self.mix.values())) / sum(self.mix.values()))
        pool = self.by_source[src]
        for _ in range(20):
            c = rng.choice(C, p=self.class_p)
            cand = [k for k in pool if self.items[k]["counts"][c] > 0]
            if cand:
                break
        else:
            cand = pool
        wts = np.sqrt([max(self.items[k]["counts"][c], 1) for k in cand])
        k = cand[rng.choice(len(cand), p=wts / wts.sum())]
        key = f"{self.items[k]['idx']}_{c}"
        pts = self.coords[self.caches[k]]
        cy, cx = pts[key][rng.integers(len(pts[key]))] if key in pts else (
            rng.integers(self.items[k]["shape"][0]), rng.integers(self.items[k]["shape"][1]))
        base = self.items[k]["mpp"]
        target = base * rng.uniform(0.85, 1.15) if self.items[k]["source"] != "bcss" else \
            rng.choice(self.mpps) * math.exp(rng.uniform(-0.2, 0.2))
        src_px = max(int(round(self.size * target / base)), 16)
        cy += int(rng.integers(-src_px // 3, src_px // 3 + 1))
        cx += int(rng.integers(-src_px // 3, src_px // 3 + 1))
        step = max(1, src_px // (2 * self.size))   # 40x crops span ~4000 px: read every n-th pixel
        img = crop(self.array(k, "img"), cy, cx, src_px, 255, step)
        mask = crop(self.array(k, "mask"), cy, cx, src_px, IGNORE, step)
        interp = cv2.INTER_AREA if img.shape[0] > self.size else cv2.INTER_LINEAR
        img = cv2.resize(img, (self.size, self.size), interpolation=interp)
        mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        if self.aug:
            r = int(rng.integers(4))
            img, mask = np.rot90(img, r), np.rot90(mask, r)
            if rng.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            img = augment(np.ascontiguousarray(img), rng)
        return to_input(img), torch.from_numpy(np.ascontiguousarray(mask).astype(np.int64))


def crop(arr, cy, cx, s, fill, step=1):
    """s x s crop centred on (cy, cx), sampled every `step` pixels; out-of-image parts filled."""
    h, w = arr.shape[:2]
    y0, x0 = cy - s // 2, cx - s // 2
    n = -(-s // step)
    out = np.full((n, n) + arr.shape[2:], fill, arr.dtype)
    # first in-image sample on the step grid, and how many samples fit
    oy, ox = max(0, -(-(-y0) // step)), max(0, -(-(-x0) // step))
    ey, ex = min(n, -(-(h - y0) // step)), min(n, -(-(w - x0) // step))
    if ey > oy and ex > ox:
        out[oy:ey, ox:ex] = arr[y0 + oy * step:y0 + ey * step:step, x0 + ox * step:x0 + ex * step:step][:ey - oy, :ex - ox]
    return out


def load_items(caches):
    items, owner = [], []
    for c in caches:
        for i, it in enumerate(json.loads((c / "meta.json").read_text())):
            items.append({**it, "idx": i})
            owner.append(c)
    return items, owner


def split(items, fold, folds, seed=0, val_insts=None):
    """Institution-held-out split of the BCSS items; hand-labelled BreakHis items always train.
    val_insts (a set of institution codes) overrides fold/folds."""
    insts = sorted({it["inst"] for it in items if it["source"] == "bcss"})
    if val_insts:
        va = [k for k, it in enumerate(items) if it["source"] == "bcss" and it["inst"] in val_insts]
        return [k for k in range(len(items)) if k not in set(va)], va
    if fold < 0:
        return list(range(len(items))), []
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(insts))
    val_insts = set(order[fold::folds])
    tr = [k for k, it in enumerate(items) if it["source"] != "bcss" or it["inst"] not in val_insts]
    va = [k for k, it in enumerate(items) if it["source"] == "bcss" and it["inst"] in val_insts]
    return tr, va


# ---------------------------------------------------------------- model

class TinyUNet(nn.Module):
    """Small dependency-free U-Net, for smoke tests without segmentation_models_pytorch."""

    def __init__(self, classes, w=16):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        ch = [w, 2 * w, 4 * w, 8 * w, 16 * w]
        self.down = nn.ModuleList([block(3, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(4)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(4))])
        self.dec = nn.ModuleList([block(2 * ch[i], ch[i]) for i in reversed(range(4))])
        self.head = nn.Conv2d(ch[0], classes, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        return self.head(x)


def build(arch, encoder, pretrained=True):
    if arch == "tiny":
        return TinyUNet(C)
    import segmentation_models_pytorch as smp
    cls = {"unet": smp.Unet, "unetpp": smp.UnetPlusPlus, "fpn": smp.FPN}[arch]
    return cls(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None, classes=C)


def loss_fn(logits, y, w_dice=0.5):
    ce = F.cross_entropy(logits, y, ignore_index=IGNORE)
    valid = (y != IGNORE)
    p = logits.float().softmax(1) * valid[:, None]
    oh = F.one_hot(torch.where(valid, y, 0), C).permute(0, 3, 1, 2).float() * valid[:, None]
    inter, den = (p * oh).sum((0, 2, 3)), (p + oh).sum((0, 2, 3))
    present = oh.sum((0, 2, 3)) > 0
    dice = 1 - ((2 * inter + 1) / (den + 1))[present].mean() if present.any() else logits.sum() * 0
    return ce + w_dice * dice


# ---------------------------------------------------------------- inference

@torch.no_grad()
def predict_probs(model, img, device, tile=1024, overlap=128, tta=False):
    """Softmax probabilities (C, H, W) for an RGB image of any size (sliding window)."""
    h, w = img.shape[:2]
    m = 32
    H, W = max(-(-h // m) * m, m), max(-(-w // m) * m, m)
    pad = np.pad(img, ((0, H - h), (0, W - w), (0, 0)), mode="reflect" if min(h, w) > 1 else "edge")
    out = torch.zeros(C, H, W, device=device)
    cnt = torch.zeros(1, H, W, device=device)
    t = min(tile, max(H, W))
    step = max(t - overlap, m)
    ys = list(range(0, max(H - t, 0) + 1, step)) or [0]
    xs = list(range(0, max(W - t, 0) + 1, step)) or [0]
    if ys[-1] + t < H:
        ys.append(H - t)
    if xs[-1] + t < W:
        xs.append(W - t)
    for y in ys:
        for x in xs:
            patch = pad[y:y + t, x:x + t]
            xin = to_input(patch)[None].to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                p = model(xin).float().softmax(1)
                if tta:
                    p = p + model(xin.flip(3)).float().softmax(1).flip(3)
                    p = p + model(xin.flip(2)).float().softmax(1).flip(2)
                    p = p / 3
            out[:, y:y + patch.shape[0], x:x + patch.shape[1]] += p[0]
            cnt[:, y:y + patch.shape[0], x:x + patch.shape[1]] += 1
    return (out / cnt.clamp(min=1))[:, :h, :w]


def evaluate(model, items, owner, val, mpps, device, tile):
    """Confusion matrix per magnification over whole held-out BCSS images."""
    model.eval()
    res = {}
    for mpp in mpps:
        cm = np.zeros((C, C), np.int64)
        for k in val:
            img = np.load(owner[k] / f"{items[k]['stem']}_img.npy", mmap_mode="r")
            mask = np.load(owner[k] / f"{items[k]['stem']}_mask.npy", mmap_mode="r")
            f = items[k]["mpp"] / (items[k]["mpp"] if mpp is None else mpp)
            h, w = mask.shape
            sh, sw = max(int(h * f), 32), max(int(w * f), 32)
            im = cv2.resize(np.asarray(img), (sw, sh), interpolation=cv2.INTER_AREA) if f < 1 else np.asarray(img)
            ms = cv2.resize(np.asarray(mask), (sw, sh), interpolation=cv2.INTER_NEAREST) if f < 1 else np.asarray(mask)
            pred = predict_probs(model, im, device, tile).argmax(0).cpu().numpy()
            v = ms != IGNORE
            cm += np.bincount(ms[v].astype(np.int64) * C + pred[v], minlength=C * C).reshape(C, C)
        res[mpp] = cm
    model.train()
    return res


def score(args):
    """Dice of a checkpoint on a prep cache at each image's own pixel size: use it on a held-out set of
    hand-labelled BreakHis images to measure BCSS -> BreakHis transfer, before and after fine-tuning."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build(st["arch"], st["encoder"], pretrained=False)
    model.load_state_dict(st["model"])
    model.to(device)
    items, owner = load_items(args.cache)
    cm = evaluate(model, items, owner, list(range(len(items))), [None], device, args.tile)[None]
    s = scores(cm)
    print(f"{args.ckpt.name} on {len(items)} images: mean Dice {np.nanmean(list(s['dice'].values())):.3f}, "
          f"pixel acc {s['pixel_acc']:.3f}")
    for c in COMPARTMENTS:
        print(f"  {c:14s} Dice {s['dice'][c]:.3f}  pixels {s['support'][c]}")
    out = args.ckpt.with_name(f"{args.ckpt.stem}_score_{args.cache[0].name}.json")
    out.write_text(json.dumps(s, indent=1, default=float))
    print(f"wrote {out}")


def scores(cm):
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    dice = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)
    iou = np.where(tp + fp + fn > 0, tp / np.maximum(tp + fp + fn, 1), np.nan)
    return {"dice": dict(zip(COMPARTMENTS, dice.round(4).tolist())),
            "iou": dict(zip(COMPARTMENTS, iou.round(4).tolist())),
            "pixel_acc": float(tp.sum() / max(cm.sum(), 1)),
            "support": dict(zip(COMPARTMENTS, cm.sum(1).tolist()))}


# ---------------------------------------------------------------- train

def train(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items, owner = load_items(args.cache)
    vi = set(args.val_insts.split(",")) if args.val_insts else None
    tr, va = split(items, args.fold, args.folds, val_insts=vi)
    if (args.fold >= 0 or vi) and not va:
        raise SystemExit("validation split is empty: too few institutions for this many folds")
    tag = "all" if args.fold < 0 else f"fold{args.fold}"
    tag = args.tag or tag
    print(f"{len(items)} images ({sum(it['source'] == 'bcss' for it in items)} BCSS); train {len(tr)}, "
          f"validation {len(va)} from institutions {sorted({items[k]['inst'] for k in va})}")
    mix = None
    if any(it["source"] != "bcss" for it in items):
        mix = {"bcss": 1 - args.breakhis_frac, "breakhis": args.breakhis_frac}
    ds = Crops([owner[k] for k in tr], [items[k] for k in tr], args.iters * args.batch, args.size,
               [MPP[m] for m in args.mags], mix=mix)
    dl = DataLoader(ds, batch_size=args.batch, num_workers=args.workers, pin_memory=device.type == "cuda",
                    persistent_workers=args.workers > 0, drop_last=True)
    model = build(args.arch, args.encoder, not args.no_pretrained).to(device)
    if args.init:
        state = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        print(f"initialised from {args.init}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = min(300, args.iters // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(args.iters - warm, 1))))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    log, hist, t0, run = [], [], time.time(), 0.0
    model.train()
    for step, (x, y) in enumerate(dl, 1):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x)
        loss = loss_fn(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 50 == 0 or step == args.iters:
            print(f"  step {step}/{args.iters}  loss {run:.3f}  lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s")
            log.append({"step": step, "loss": run})
        if va and (step % args.eval_every == 0 or step == args.iters):
            mpps = [MPP[m] for m in (args.mags if step == args.iters else [200])]
            res = evaluate(model, items, owner, va, mpps, device, args.tile)
            for mpp, cm in res.items():
                s = scores(cm)
                mean = np.nanmean([v for v in s["dice"].values()])
                print(f"  [val {mpp} um/px] mean Dice {mean:.3f}  " +
                      "  ".join(f"{k[:6]} {v:.2f}" for k, v in s["dice"].items() if not np.isnan(v)))
                hist.append({"step": step, "mpp": mpp, "mean_dice": mean, **s})
    ckpt = args.out_dir / f"unet_{tag}.pt"
    torch.save({"model": model.state_dict(), "arch": args.arch, "encoder": args.encoder, "size": args.size,
                "compartments": COMPARTMENTS, "fold": args.fold, "reference": str(args.cache[0] / "reference.png"),
                "args": {k: str(v) for k, v in vars(args).items()}}, ckpt)
    (args.out_dir / f"unet_{tag}_log.json").write_text(json.dumps({"train": log, "val": hist}, indent=1, default=float))
    print(f"wrote {ckpt}")
    plot_log(log, hist, args.fig_dir / f"unet_{tag}_training.png")
    if va:
        final = [h for h in hist if h["step"] == args.iters]
        write_summary(final, args.out_dir / f"unet_{tag}_summary.md", tag, sorted({items[k]["inst"] for k in va}))
        plot_val_examples(model, items, owner, va, device, args.tile, args.fig_dir / f"unet_{tag}_val_examples.png")


def write_summary(final, path, tag, insts):
    md = [f"# U-Net tissue segmentation, {tag}", "",
          f"Held-out BCSS institutions: {', '.join(insts)}. Dice per compartment over all held-out pixels, "
          "with the ROI resampled to each BreakHis magnification's pixel size.", "",
          "| magnification (um/px) | " + " | ".join(COMPARTMENTS) + " | mean | pixel acc |",
          "|---|" + "---|" * (C + 2)]
    inv = {v: k for k, v in MPP.items()}
    for h in final:
        d = h["dice"]
        md.append(f"| {inv.get(h['mpp'], '?')}x ({h['mpp']}) | " + " | ".join(
            "-" if np.isnan(d[c]) else f"{d[c]:.3f}" for c in COMPARTMENTS) +
            f" | {h['mean_dice']:.3f} | {h['pixel_acc']:.3f} |")
    path.write_text("\n".join(md) + "\n")
    print("\n".join(md))


def plot_log(log, hist, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot([l["step"] for l in log], [l["loss"] for l in log])
    ax[0].set_xlabel("step"), ax[0].set_ylabel("training loss (CE + 0.5 Dice)")
    h2 = [h for h in hist if h["mpp"] == MPP[200]]
    if h2:
        ax[1].plot([h["step"] for h in h2], [h["mean_dice"] for h in h2], "o-", label="mean")
        for c in COMPARTMENTS:
            ax[1].plot([h["step"] for h in h2], [h["dice"][c] for h in h2], lw=0.8, label=c)
        ax[1].set_xlabel("step"), ax[1].set_ylabel("held-out Dice at 200x pixel size"), ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def colorize(mask):
    out = np.full(mask.shape + (3,), 255, np.uint8)
    v = mask < C
    out[v] = COLORS[mask[v]]
    return out


def plot_val_examples(model, items, owner, va, device, tile, out, n=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    pick = sorted(va, key=lambda k: -len([c for c in items[k]["counts"] if c > 0]))[:n]
    fig, axes = plt.subplots(len(pick), 3, figsize=(15, 4.6 * len(pick)), squeeze=False)
    for ax, k in zip(axes, pick):
        img = np.load(owner[k] / f"{items[k]['stem']}_img.npy", mmap_mode="r")
        mask = np.load(owner[k] / f"{items[k]['stem']}_mask.npy", mmap_mode="r")
        f = BCSS_MPP / MPP[200]
        sh, sw = int(mask.shape[0] * f), int(mask.shape[1] * f)
        im = cv2.resize(np.asarray(img), (sw, sh), interpolation=cv2.INTER_AREA)
        ms = cv2.resize(np.asarray(mask), (sw, sh), interpolation=cv2.INTER_NEAREST)
        pred = predict_probs(model, im, device, tile).argmax(0).cpu().numpy().astype(np.uint8)
        pred_shown = np.where(ms == IGNORE, IGNORE, pred)
        for a, x, t in zip(ax, [im, colorize(ms), colorize(pred_shown)],
                           [items[k]["stem"][:23], "pathologist mask", "U-Net (held-out institution)"]):
            a.imshow(x), a.set_title(t, fontsize=10), a.axis("off")
    fig.legend(handles=[Patch(color=COLORS[c] / 255, label=COMPARTMENTS[c]) for c in range(C)],
               loc="lower center", ncol=C, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------- predict on BreakHis

class BreakHisImages(Dataset):
    def __init__(self, paths, normalizer):
        self.paths, self.norm = paths, normalizer

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        rgb = np.array(Image.open(self.paths[i]).convert("RGB"))
        x = self.norm(rgb)[0] if self.norm is not None else rgb
        return i, rgb, x


def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build(st["arch"], st["encoder"], pretrained=False)
    model.load_state_dict(st["model"])
    model.eval().to(device)
    df = pd.read_csv(args.index)
    if args.image_root:
        df["path"] = df.path.str.replace("/content/data", str(args.image_root), regex=False)
    if args.limit:
        df = df.head(args.limit)
    norm = None
    if not args.no_normalize:
        from preprocess import RobustMacenko
        ref = Path(args.reference or st["reference"])
        norm = RobustMacenko(np.array(Image.open(ref).convert("RGB")))
        print(f"Macenko-normalising BreakHis to the BCSS reference {ref}")
    dl = DataLoader(BreakHisImages(df.path.tolist(), norm), batch_size=None, num_workers=args.workers)
    grids, probs, tissue, masks, fracs = [], [], [], {}, []
    gmax = (0, 0)
    t0 = time.time()
    for i, rgb, x in dl:
        rgb, x = np.asarray(rgb), np.asarray(x)
        p = predict_probs(model, x, device, args.tile, tta=args.tta)            # (C, h, w)
        h, w = rgb.shape[:2]
        gh, gw = -(-h // CELL), -(-w // CELL)
        pp = F.pad(p[None], (0, gw * CELL - w, 0, gh * CELL - h))[0]
        valid = F.pad(torch.ones(1, 1, h, w, device=device), (0, gw * CELL - w, 0, gh * CELL - h))[0]
        cellp = (F.avg_pool2d(pp[None], CELL)[0] / F.avg_pool2d(valid[None], CELL)[0].clamp(min=1e-6))
        probs.append(cellp.permute(1, 2, 0).cpu().numpy().astype(np.float16))
        tissue.append(cell_tissue(rgb, (gh, gw)).astype(np.float16))
        grids.append((gh, gw))
        gmax = (max(gmax[0], gh), max(gmax[1], gw))
        lab = p.argmax(0).cpu().numpy().astype(np.uint8)
        mag = int(df.magnification.iloc[i])
        masks.setdefault(mag, []).append((i, lab))
        fr = np.bincount(lab.ravel(), minlength=C)[:C] / lab.size
        fracs.append({"image_idx": int(i), "patient": df.patient.iloc[i], "label": int(df.label.iloc[i]),
                      "subtype": df.subtype.iloc[i], "magnification": mag,
                      **{COMPARTMENTS[c]: float(fr[c]) for c in range(C)}})
        if (i + 1) % 250 == 0 or i + 1 == len(df):
            print(f"  {i + 1}/{len(df)} images  {time.time() - t0:.0f}s")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    P = np.zeros((len(df), *gmax, C), np.float16)
    T = np.zeros((len(df), *gmax), np.float16)
    for i, (p, t) in enumerate(zip(probs, tissue)):
        P[i, : p.shape[0], : p.shape[1]] = p
        T[i, : t.shape[0], : t.shape[1]] = t
    out = args.out_dir / "maps_unet.npz"   # same layout as tissue_seg.py apply -> tissue_analysis.py --maps
    np.savez_compressed(out, probs=P, tissue=T, grid=np.array(grids), paths=np.array(df.path.tolist()),
                        compartments=np.array(COMPARTMENTS), cell=CELL)
    for mag, lst in masks.items():   # full-resolution label masks, one file per magnification
        hmax = max(m.shape[0] for _, m in lst)
        wmax = max(m.shape[1] for _, m in lst)
        M = np.full((len(lst), hmax, wmax), IGNORE, np.uint8)
        for j, (_, m) in enumerate(lst):
            M[j, : m.shape[0], : m.shape[1]] = m
        np.savez_compressed(args.out_dir / f"masks_{mag}x.npz", masks=M, image_idx=np.array([i for i, _ in lst]),
                            compartments=np.array(COMPARTMENTS))
    pd.DataFrame(fracs).to_csv(args.out_dir / "pixel_fractions.csv", index=False)
    print(f"wrote {out}, masks_*x.npz and pixel_fractions.csv to {args.out_dir}")
    overlays(df, masks, norm, args.fig_dir)


def overlays(df, masks, norm, fig_dir, per_subtype=2, mag=200):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig_dir.mkdir(parents=True, exist_ok=True)
    lst = dict(masks.get(mag, []))
    if not lst:
        return
    sub = df.loc[list(lst)]
    picks = [i for _, g in sub.groupby("subtype") for i in g.drop_duplicates("patient").index[:per_subtype]]
    fig, axes = plt.subplots(len(picks), 2, figsize=(11, 3.7 * len(picks)), squeeze=False)
    for ax, i in zip(axes, picks):
        rgb = np.array(Image.open(df.path[i]).convert("RGB"))
        ov = (0.55 * rgb + 0.45 * colorize(lst[i])).astype(np.uint8)
        ax[0].imshow(rgb), ax[0].set_title(f"{df.subtype[i]}  ({df.patient[i]}, {mag}x)", fontsize=9)
        ax[1].imshow(ov), ax[1].set_title("U-Net compartments", fontsize=9)
        for a in ax:
            a.axis("off")
    fig.legend(handles=[Patch(color=COLORS[c] / 255, label=COMPARTMENTS[c]) for c in range(C)],
               loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    out = fig_dir / f"overlays_{mag}x.png"
    fig.savefig(out, dpi=80)
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--bcss", type=Path, help="BCSS folder (masks/ + rgbs_colorNormalized/)")
    g.add_argument("--breakhis-labels", type=Path, help="hand-labelled BreakHis: images/ + masks/ (indices 0-6)")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--reference", type=Path, help="with --breakhis-labels: BCSS colour reference "
                   "(<bcss cache>/reference.png), so labelled images match what predict sees")
    p.add_argument("--limit", type=int)
    t = sub.add_parser("train")
    t.add_argument("--cache", type=Path, nargs="+", required=True, help="one or more prep caches")
    t.add_argument("--fold", type=int, default=0, help="-1 trains on everything (final model)")
    t.add_argument("--folds", type=int, default=5)
    t.add_argument("--val-insts", help="comma-separated BCSS institution codes to hold out (overrides --fold)")
    t.add_argument("--arch", default="unet", choices=["unet", "unetpp", "fpn", "tiny"])
    t.add_argument("--encoder", default="resnet34")
    t.add_argument("--no-pretrained", action="store_true")
    t.add_argument("--init", type=Path, help="start from this checkpoint (fine-tuning)")
    t.add_argument("--iters", type=int, default=8000)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--size", type=int, default=384)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--mags", type=int, nargs="+", default=[400, 200, 100, 40])
    t.add_argument("--breakhis-frac", type=float, default=0.3, help="share of crops from hand-labelled BreakHis")
    t.add_argument("--eval-every", type=int, default=2000)
    t.add_argument("--tile", type=int, default=1024)
    t.add_argument("--workers", type=int, default=6)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--tag")
    t.add_argument("--out-dir", type=Path, default=Path("results/tissue_unet"))
    t.add_argument("--fig-dir", type=Path, default=Path("figures/tissue_unet"))
    q = sub.add_parser("predict")
    q.add_argument("--ckpt", type=Path, default=Path("results/tissue_unet/unet_all.pt"))
    q.add_argument("--index", type=Path, default=Path("data/breakhis_index.csv"))
    q.add_argument("--image-root", type=Path)
    q.add_argument("--reference", type=Path, help="colour reference (default: the one saved by prep)")
    q.add_argument("--no-normalize", action="store_true")
    q.add_argument("--tta", action="store_true", help="average over flips (3x slower)")
    q.add_argument("--tile", type=int, default=1024)
    q.add_argument("--workers", type=int, default=4)
    q.add_argument("--limit", type=int)
    q.add_argument("--out-dir", type=Path, default=Path("results/tissue_unet"))
    q.add_argument("--fig-dir", type=Path, default=Path("figures/tissue_unet"))
    r = sub.add_parser("score")
    r.add_argument("--ckpt", type=Path, required=True)
    r.add_argument("--cache", type=Path, nargs="+", required=True)
    r.add_argument("--tile", type=int, default=1024)
    args = ap.parse_args()
    {"prep": prep, "train": train, "predict": predict, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
