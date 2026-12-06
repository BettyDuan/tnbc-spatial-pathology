"""Tissue-compartment segmentation of BreakHis with a UNI linear probe trained on BCSS.

BCSS (Amgad et al., Bioinformatics 2019; CC0) has pathologist-annotated breast
cancer regions from TCGA at 0.25 microns/pixel. We group its 21 labels into 7
compartments and train a logistic-regression "probe" on frozen UNI features of
labelled patches. The probe is then slid over every BreakHis image, giving a
coarse tissue map (one label per 112 x 112 px cell, from a 224 px window
centred on it).

Compartments (BCSS GT codes): tumor (1 tumor, 19 angioinvasion, 20 DCIS) |
stroma (2) | inflammatory (3 lymphocytes, 10 plasma cells, 11 other immune) |
necrosis (4) | fat (9) | normal_glands (13 normal acinus or duct) | other
(5, 6, 8, 12, 14, 16, 17, 18, 21). Ignored: 0 outside ROI, 7 exclude, 15 undetermined.

Scale. BreakHis gives no pixel size. StarDist nuclei have a median diameter of
~34 px at 400x and ~16 px at 200x; breast nuclei are ~8 microns, so 400x is
~0.25 microns/px and each lower magnification scales with the objective:
    400x 0.25 | 200x 0.5 | 100x 1.0 | 40x 2.5   (microns/px, approximate)
BCSS patches are therefore cut at all four scales (the ROI is downsampled),
so the probe sees each magnification's field of view.

BreakHis has no tissue masks: maps there can only be checked by eye. The probe
is validated on BCSS with whole institutions held out (GroupKFold by TCGA
tissue-source site), which also measures robustness to a new lab/scanner.

Subcommands:
  patches   BCSS ROIs -> UNI features of labelled patches  (GPU)
  train     institution-held-out evaluation + final probe   (CPU)
  apply     probe over every BreakHis image -> maps          (GPU)
  (analysis of the maps: tissue_analysis.py)

Usage:
  python tissue_seg.py patches --bcss /content/drive/MyDrive/BCSS --backbone uni
  python tissue_seg.py train
  python tissue_seg.py apply --backbone uni
"""
import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

COMPARTMENTS = ["tumor", "stroma", "inflammatory", "necrosis", "fat", "normal_glands", "other"]
GROUPS = {1: 0, 19: 0, 20: 0, 2: 1, 3: 2, 10: 2, 11: 2, 4: 3, 9: 4, 13: 5,
          5: 6, 6: 6, 8: 6, 12: 6, 14: 6, 16: 6, 17: 6, 18: 6, 21: 6}  # others -> ignored (255)
MPP = {400: 0.25, 200: 0.5, 100: 1.0, 40: 2.5}
BCSS_MPP = 0.25
WIN, CELL = 224, 112


def group_mask(m: np.ndarray) -> np.ndarray:
    lut = np.full(256, 255, np.uint8)
    for code, g in GROUPS.items():
        lut[code] = g
    return lut[m]


def find_pairs(root: Path) -> list[tuple[Path, Path]]:
    """Match BCSS RGB images to masks by file name (masks live in a folder named *mask*)."""
    pngs = list(root.rglob("*.png"))
    masks = {p.stem: p for p in pngs if "mask" in str(p.parent).lower()}
    imgs = {p.stem: p for p in pngs if "mask" not in str(p.parent).lower()}
    pairs = [(imgs[k], masks[k]) for k in sorted(masks) if k in imgs]
    if not pairs:
        raise SystemExit(f"no image/mask pairs under {root} (expected a masks/ folder next to the images)")
    return pairs


def institution(name: str) -> str:
    m = re.match(r"TCGA-([A-Z0-9]{2})-", name)
    return m.group(1) if m else name.split("-")[1] if "-" in name else "unknown"


def make_normalizer(path: Path | None, index: Path):
    from preprocess import RobustMacenko
    if path is None:
        df = pd.read_csv(index)
        path = Path(df[df.label == 0].path.iloc[0])
    return RobustMacenko(np.array(Image.open(path).convert("RGB"))), str(path)


def embed(model, device, tiles: list[np.ndarray], batch: int = 64) -> np.ndarray:
    from extract_features import to_tensor
    out = []
    with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
        for s in range(0, len(tiles), batch):
            out.append(model(to_tensor(tiles[s:s + batch]).to(device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1))


# ---------------------------------------------------------------- patches

def patches(args):
    from extract_features import load_backbone, pick_device
    pairs = find_pairs(args.bcss)
    if args.limit:
        pairs = pairs[: args.limit]
    norm, ref = make_normalizer(args.reference, args.index) if args.macenko else (None, None)
    device = pick_device()
    model, dim = load_backbone(args.backbone)
    model.eval().to(device)
    rng = np.random.default_rng(args.seed)
    feats, rows, examples = [], [], {}
    print(f"{len(pairs)} BCSS ROIs, backbone {args.backbone} on {device}, macenko={args.macenko}")
    for i, (ip, mp) in enumerate(pairs):
        rgb_full = np.array(Image.open(ip).convert("RGB"))
        mask_full = group_mask(np.array(Image.open(mp)))
        if mask_full.ndim == 3:
            mask_full = mask_full[..., 0]
        h, w = mask_full.shape
        if rgb_full.shape[:2] != (h, w):  # masks and images should match; tolerate off-by-a-few
            rgb_full = np.array(Image.fromarray(rgb_full).resize((w, h), Image.BILINEAR))
        for mag, mpp in MPP.items():
            f = BCSS_MPP / mpp
            sh, sw = int(h * f), int(w * f)
            if min(sh, sw) < WIN:
                continue
            rgb = np.array(Image.fromarray(rgb_full).resize((sw, sh), Image.BILINEAR)) if f < 1 else rgb_full
            mask = np.array(Image.fromarray(mask_full).resize((sw, sh), Image.NEAREST)) if f < 1 else mask_full
            if norm is not None:
                rgb = norm(rgb)[0]
            cand = {}
            for y in range(0, sh - WIN + 1, args.stride):
                for x in range(0, sw - WIN + 1, args.stride):
                    c = mask[y + CELL // 2: y + CELL // 2 + CELL, x + CELL // 2: x + CELL // 2 + CELL]
                    valid = c != 255
                    if valid.mean() < 0.7:
                        continue
                    counts = np.bincount(c[valid], minlength=len(COMPARTMENTS))
                    k = counts.argmax()
                    if counts[k] / valid.sum() >= args.purity:
                        cand.setdefault(k, []).append((y, x, counts[k] / valid.sum()))
            for k, lst in cand.items():
                pick = rng.permutation(len(lst))[: args.per_class]
                tiles = [rgb[lst[j][0]:lst[j][0] + WIN, lst[j][1]:lst[j][1] + WIN] for j in pick]
                feats.append(embed(model, device, tiles))
                for j in pick:
                    rows.append({"roi": ip.stem, "institution": institution(ip.stem), "mag": mag,
                                 "label": int(k), "purity": lst[j][2], "y": lst[j][0], "x": lst[j][1]})
                ex = examples.setdefault((int(k), mag), [])
                if len(ex) < 6:
                    ex.extend(tiles[: 6 - len(ex)])
        if (i + 1) % 10 == 0 or i + 1 == len(pairs):
            print(f"  {i + 1}/{len(pairs)} ROIs, {len(rows)} patches")
    meta = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"features": torch.from_numpy(np.concatenate(feats)).half(), "meta": meta.to_dict("list"),
                "backbone": args.backbone, "macenko": args.macenko, "reference": ref,
                "compartments": COMPARTMENTS, "mpp": MPP}, args.out)
    np.savez_compressed(args.out.with_name(args.out.stem + "_examples.npz"),
                        **{f"{COMPARTMENTS[k]}_{m}": np.stack(v) for (k, m), v in examples.items()})
    print(f"wrote {args.out}")
    print(pd.crosstab(meta.label.map(dict(enumerate(COMPARTMENTS))), meta.mag))


# ---------------------------------------------------------------- train

def probe(C: float):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))


def train(args):
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
    from sklearn.model_selection import GroupKFold
    d = torch.load(args.patches, weights_only=False)
    X = d["features"].float().numpy()
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    meta = pd.DataFrame(d["meta"])
    y, g = meta.label.values, meta.institution.values
    n_inst = len(set(g))
    print(f"{len(X)} patches, {meta.roi.nunique()} ROIs, {n_inst} institutions")
    pred = np.full(len(y), -1)
    prob = np.zeros((len(y), len(COMPARTMENTS)))
    for f, (tr, te) in enumerate(GroupKFold(min(args.folds, n_inst)).split(X, y, g)):
        clf = probe(args.C).fit(X[tr], y[tr])
        p = np.zeros((len(te), len(COMPARTMENTS)))
        p[:, clf.classes_] = clf.predict_proba(X[te])
        prob[te], pred[te] = p, p.argmax(1)
        print(f"  fold {f}: {len(set(g[te]))} held-out institutions, "
              f"bal-acc {balanced_accuracy_score(y[te], pred[te]):.3f}")
    res = {"n_patches": int(len(X)), "n_rois": int(meta.roi.nunique()), "n_institutions": n_inst,
           "overall": {"bal_acc": balanced_accuracy_score(y, pred),
                       "macro_f1": f1_score(y, pred, average="macro")},
           "per_class": {}, "per_mag": {}}
    for k, c in enumerate(COMPARTMENTS):
        m = y == k
        res["per_class"][c] = {"n": int(m.sum()), "recall": float((pred[m] == k).mean()) if m.any() else None,
                               "f1": float(f1_score(y == k, pred == k)) if m.any() else None}
    for mag in sorted(meta.mag.unique()):
        m = meta.mag.values == mag
        res["per_mag"][f"{mag}x"] = {"n": int(m.sum()), "bal_acc": balanced_accuracy_score(y[m], pred[m])}
    cm = confusion_matrix(y, pred, labels=range(len(COMPARTMENTS)))
    res["confusion"] = cm.tolist()

    final = probe(args.C).fit(X, y)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "probe.pkl", "wb") as fh:
        pickle.dump({"model": final, "backbone": d["backbone"], "macenko": d["macenko"],
                     "reference": d["reference"], "compartments": COMPARTMENTS, "mpp": MPP}, fh)
    (args.out_dir / "probe_eval.json").write_text(json.dumps(res, indent=2, default=float))
    plot_confusion(cm, res, args.fig_dir / "bcss_probe_confusion.png")
    print(json.dumps({k: res[k] for k in ("overall", "per_mag")}, indent=1, default=float))
    for c, v in res["per_class"].items():
        print(f"  {c:14s} n={v['n']:6d} recall {v['recall'] if v['recall'] is not None else float('nan'):.2f} "
              f"F1 {v['f1'] if v['f1'] is not None else float('nan'):.2f}")


def plot_confusion(cm, res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.parent.mkdir(parents=True, exist_ok=True)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            if cmn[i, j] >= 0.03:
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="w" if cmn[i, j] > 0.5 else "k")
    ax.set_xticks(range(len(COMPARTMENTS)), COMPARTMENTS, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(COMPARTMENTS)), [f"{c} ({n})" for c, n in zip(COMPARTMENTS, cm.sum(1))], fontsize=8)
    ax.set_xlabel("predicted"), ax.set_ylabel("true (patches)")
    o = res["overall"]
    ax.set_title(f"BCSS, institutions held out: bal-acc {o['bal_acc']:.2f}, macro-F1 {o['macro_f1']:.2f}",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- apply

def windows(rgb: np.ndarray):
    """224-px windows centred on each 112-px cell (image reflect-padded); grid shape."""
    h, w = rgb.shape[:2]
    gh, gw = -(-h // CELL), -(-w // CELL)
    pad = np.pad(rgb, ((CELL // 2, gh * CELL - h + CELL // 2), (CELL // 2, gw * CELL - w + CELL // 2), (0, 0)),
                 mode="reflect")
    tiles = [pad[i * CELL: i * CELL + WIN, j * CELL: j * CELL + WIN] for i in range(gh) for j in range(gw)]
    return tiles, (gh, gw)


def cell_tissue(rgb: np.ndarray, grid) -> np.ndarray:
    from preprocess import tissue_mask
    gh, gw = grid
    m = np.zeros((gh * CELL, gw * CELL), np.float32)
    m[: rgb.shape[0], : rgb.shape[1]] = tissue_mask(rgb)
    return m.reshape(gh, CELL, gw, CELL).mean((1, 3))


def apply(args):
    from extract_features import load_backbone, pick_device
    with open(args.probe, "rb") as fh:
        pr = pickle.load(fh)
    if pr["backbone"] != args.backbone:
        raise SystemExit(f"probe was trained on {pr['backbone']} features, not {args.backbone}")
    df = pd.read_csv(args.index)
    if args.limit:
        df = df.head(args.limit)
    norm = make_normalizer(Path(pr["reference"]), args.index)[0] if pr["macenko"] else None
    device = pick_device()
    model, _ = load_backbone(args.backbone)
    model.eval().to(device)
    clf = pr["model"]
    C = len(COMPARTMENTS)
    probs, tissue, grids = [], [], []
    gmax = (0, 0)
    for i, path in enumerate(df.path):
        rgb = np.array(Image.open(path).convert("RGB"))
        tiles, grid = windows(norm(rgb)[0] if norm is not None else rgb)
        f = embed(model, device, tiles)
        f = f / np.linalg.norm(f, axis=1, keepdims=True)
        p = np.zeros((len(f), C), np.float32)
        p[:, clf.classes_] = clf.predict_proba(f)
        probs.append(p.reshape(*grid, C).astype(np.float16))
        tissue.append(cell_tissue(rgb, grid).astype(np.float16))
        grids.append(grid)
        gmax = (max(gmax[0], grid[0]), max(gmax[1], grid[1]))
        if (i + 1) % 250 == 0 or i + 1 == len(df):
            print(f"  {i + 1}/{len(df)} images")
    P = np.zeros((len(df), *gmax, C), np.float16)
    T = np.zeros((len(df), *gmax), np.float16)
    for i, (p, t) in enumerate(zip(probs, tissue)):
        P[i, : p.shape[0], : p.shape[1]] = p
        T[i, : t.shape[0], : t.shape[1]] = t
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"maps_{args.backbone}.npz"
    np.savez_compressed(out, probs=P, tissue=T, grid=np.array(grids), paths=np.array(df.path.tolist()),
                        compartments=np.array(COMPARTMENTS), cell=CELL)
    print(f"wrote {out}  ({len(df)} images, grid up to {gmax}, cell {CELL}px)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("patches")
    p.add_argument("--bcss", type=Path, required=True, help="folder with BCSS images + masks")
    p.add_argument("--backbone", default="uni", choices=["uni", "resnet50", "random"])
    p.add_argument("--no-macenko", dest="macenko", action="store_false",
                   help="skip normalising BCSS to the BreakHis Macenko reference")
    p.add_argument("--reference", type=Path)
    p.add_argument("--index", type=Path, default=Path("data/breakhis_index.csv"))
    p.add_argument("--stride", type=int, default=112)
    p.add_argument("--purity", type=float, default=0.6, help="min share of the majority class in the centre")
    p.add_argument("--per-class", type=int, default=25, help="max patches per class per ROI per scale")
    p.add_argument("--limit", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("features/bcss_patches_uni.pt"))
    t = sub.add_parser("train")
    t.add_argument("--patches", type=Path, default=Path("features/bcss_patches_uni.pt"))
    t.add_argument("--folds", type=int, default=5)
    t.add_argument("--C", type=float, default=0.1)
    t.add_argument("--out-dir", type=Path, default=Path("results/tissue"))
    t.add_argument("--fig-dir", type=Path, default=Path("figures/tissue"))
    a = sub.add_parser("apply")
    a.add_argument("--backbone", default="uni", choices=["uni", "resnet50", "random"])
    a.add_argument("--probe", type=Path, default=Path("results/tissue/probe.pkl"))
    a.add_argument("--index", type=Path, default=Path("data/breakhis_index.csv"))
    a.add_argument("--limit", type=int)
    a.add_argument("--out-dir", type=Path, default=Path("results/tissue"))
    args = ap.parse_args()
    {"patches": patches, "train": train, "apply": apply}[args.cmd](args)


if __name__ == "__main__":
    main()
