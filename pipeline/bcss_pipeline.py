"""BCSS / TCGA triple-negative cohort: the BreakHis layers (UNI, StarDist nuclei, U-Net tissue),
pooled into one model for PAM50 basal vs non-basal and overall survival.

Layers, all computed per BCSS ROI (151 ROIs, one per patient, 21 TCGA institutions):
  tissue   U-Net compartments, OUT-OF-FOLD: each ROI is segmented by the institution-held-out
           fold model that never saw its institution (tissue_unet.py train --fold 0..4).
           The pathologist masks are kept as a second source ("gt") = upper bound.
  nuclei   StarDist (2D_versatile_he) at the native 0.25 um/px, measured as for BreakHis.
           Each nucleus is typed tumour / stromal / lymphocyte by a small classifier trained on
           BCSS itself: weak labels = the pathologist compartment it sits in, cross-fitted by the
           same institution folds (no extra data; NuCLS could replace this later).
  uni      UNI tiles (224 px at 0.5 um/px), mean-pooled per ROI and also pooled per compartment
           (tumour tiles / stroma tiles / inflammatory tiles).
  features readable per-ROI features: tissue fractions, stromal and intratumoral TILs,
           TILs at the tumour margin, tumour nuclear morphology, necrosis.
  model    basal vs non-basal (logistic regression) and survival (penalised Cox), repeated
           institution-grouped CV, per feature family and fused; plus a classic biomarker
           analysis of stromal TILs (Cox adjusted for stage and age, Kaplan-Meier).

Usage (from the repository root; notebooks/02_bcss_pipeline_colab.ipynb runs the same steps):
  python pipeline/bcss_pipeline.py masks  --bcss /content/bcss --cache /content/bcss_npy
  python pipeline/bcss_pipeline.py nuclei --bcss /content/bcss
  python pipeline/bcss_pipeline.py uni    --bcss /content/bcss
  python pipeline/bcss_pipeline.py features
  python pipeline/bcss_pipeline.py model
  python pipeline/bcss_pipeline.py continuum   # PAM50 as positions in UNI / readable-feature space
Smoke test without GPU/StarDist/UNI: nuclei --segmenter threshold, uni --backbone random,
masks --gt-only.
"""
import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

warnings.filterwarnings("ignore")
Image.MAX_IMAGE_PIXELS = None

BCSS_MPP, WORK_MPP = 0.25, 0.5
F = int(WORK_MPP / BCSS_MPP)            # 2: native -> work-resolution factor
COMP = ["tumor", "stroma", "inflammatory", "necrosis", "fat", "normal_glands", "other"]
TUM, STR, INF, NEC, FAT, NG, OTH = range(7)
NUC_CLASSES = ["tumour", "stromal", "lymphocyte"]
OUT = Path("results/bcss")
FIG = Path("figures/bcss")
LABELS = Path("data/bcss_labels/bcss_tcga_labels.csv")
COLORS = np.array([[214, 39, 40], [247, 182, 210], [31, 119, 180], [127, 127, 127],
                   [255, 221, 87], [44, 160, 44], [148, 103, 189]], np.uint8)


# ---------------------------------------------------------------- io

def pairs(bcss):
    from tissue_seg import find_pairs
    return find_pairs(Path(bcss))


def load_rgb(path, mpp=WORK_MPP):
    im = Image.open(path).convert("RGB")
    if mpp != BCSS_MPP:
        f = BCSS_MPP / mpp
        im = im.resize((max(1, round(im.width * f)), max(1, round(im.height * f))), Image.BILINEAR)
    return np.asarray(im)


def load_gt(path, shape=None):
    """Grouped GT mask (0..6, 255 ignore) and ROI-valid mask, at work resolution."""
    from tissue_seg import group_mask
    raw = np.asarray(Image.open(path))
    raw = raw[..., 0] if raw.ndim == 3 else raw
    raw = raw[::F, ::F]
    if shape is not None:
        raw = raw[:shape[0], :shape[1]]
    return group_mask(raw), raw != 0


def stem_of(p):
    return Path(p).stem


# ---------------------------------------------------------------- masks (out-of-fold U-Net)

def masks(args):
    import cv2
    out = OUT / "masks"; (out / "unet").mkdir(parents=True, exist_ok=True); (out / "gt").mkdir(exist_ok=True)
    P = pairs(args.bcss)[: args.limit or None]
    for ip, mp in P:
        rgb = load_rgb(ip)
        gt, valid = load_gt(mp, rgb.shape[:2])
        if gt.shape != rgb.shape[:2]:
            gt = cv2.resize(gt, rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST)
            valid = cv2.resize(valid.astype(np.uint8), rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
        g = np.where(valid, gt, 254).astype(np.uint8)          # 254 = outside ROI, 255 = ignored inside
        Image.fromarray(g).save(out / "gt" / f"{ip.stem}.png")
    print(f"wrote {len(P)} GT masks at {WORK_MPP} um/px")
    if args.gt_only:
        return
    import torch
    from tissue_unet import build, predict_probs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plan = load_plan(args.cache, args.scheme, args.ckpt_dir)
    from tissue_seg import institution
    by = {ip.stem: ip for ip, _ in P}
    stats = []
    for k, g in enumerate(plan):
        ck = Path(g["ckpt"])
        if not ck.exists():
            raise SystemExit(f"missing {ck}: train it with  tissue_unet.py train --cache {args.cache} "
                             f"--val-insts {','.join(g['insts'])} --tag {g['tag']}")
        st = torch.load(ck, map_location="cpu", weights_only=False)
        model = build(st["arch"], st["encoder"], pretrained=False); model.load_state_dict(st["model"])
        model.to(device).eval()
        stems = sorted(s for s in by if institution(s) in g["insts"])
        dest = g.get("dest", "unet")
        (out / dest).mkdir(exist_ok=True)
        for s in stems:
            rgb = load_rgb(by[s])
            pred = predict_probs(model, rgb, device, tile=args.tile, tta=args.tta).argmax(0).cpu().numpy().astype(np.uint8)
            gt = np.asarray(Image.open(out / "gt" / f"{s}.png"))
            pred = np.where(gt == 254, 254, pred).astype(np.uint8)  # keep ROI outline only
            Image.fromarray(pred).save(out / dest / f"{s}.png")
            v = gt < 7
            stats.append({"stem": s, "model": g["tag"], "dest": dest, "pixel_acc": float((pred[v] == gt[v]).mean()) if v.any() else np.nan})
        how = "IN-SAMPLE (trained on these ROIs)" if g.get("in_sample") else f"never saw institutions {','.join(g['insts'])}"
        print(f"{g['tag']}: {len(stems)} ROIs -> masks/{dest} by {ck.name} ({how})")
    st = pd.DataFrame(stats)
    st.to_csv(out / "unet_oof_accuracy.csv", index=False)
    print("pixel accuracy vs pathologist:", st.groupby("dest").pixel_acc.mean().round(3).to_dict())
    (OUT / "mask_source.json").write_text(json.dumps(
        {"unet": "in-sample (unet_all.pt saw every ROI)" if any(g.get("in_sample") for g in plan) else "out-of-fold"}))


# ---------------------------------------------------------------- out-of-fold plan

def make_plan(cache, scheme="fast", ckpt_dir="results/tissue_unet"):
    """Which U-Net segments which institutions, so no ROI is segmented by a model that saw its hospital.
    five: the 5 institution folds of tissue_unet.py (fold0..fold4).
    fast: reuse fold0, and split the remaining institutions into two halves A/B (balanced by ROI
          count): 2 extra models instead of 4. Each extra model trains on ~60% of BCSS instead of 80%."""
    from tissue_unet import load_items, split
    items, _ = load_items([Path(cache)])
    groups = []
    for k in range(5):
        groups.append(sorted({items[j]["inst"] for j in split(items, k, 5)[1]}))
    if scheme == "five":
        plan = [{"tag": f"fold{k}", "insts": g} for k, g in enumerate(groups)]
    elif scheme == "reuse":
        # no training: the final model segments every ROI (in-sample), and fold 0 re-segments its 5 held-out
        # institutions out-of-fold, to measure how optimistic the in-sample masks and features are
        plan = [{"tag": "all", "insts": sorted({it["inst"] for it in items}), "in_sample": True},
                {"tag": "fold0", "insts": groups[0], "dest": "unet_check"}]
    else:
        rest = [i for g in groups[1:] for i in g]
        n = {i: sum(it["inst"] == i for it in items) for i in rest}
        A, B = [], []
        for i in sorted(rest, key=lambda i: (-n[i], i)):
            (A if sum(n[x] for x in A) <= sum(n[x] for x in B) else B).append(i)
        plan = [{"tag": "fold0", "insts": groups[0]}, {"tag": "oofA", "insts": sorted(A)}, {"tag": "oofB", "insts": sorted(B)}]
    for g in plan:
        g["scheme"] = scheme
        g["ckpt"] = str(Path(ckpt_dir) / f"unet_{g['tag']}.pt")
        g["n_rois"] = sum(it["inst"] in g["insts"] for it in items)
    return plan


def load_plan(cache, scheme="fast", ckpt_dir="results/tissue_unet"):
    p = OUT / "oof_plan.json"
    if p.exists():
        plan = json.loads(p.read_text())
        if all(g.get("scheme", "fast") == scheme for g in plan):
            return plan
        print(f"replacing the saved {plan[0].get('scheme', 'fast')!r} plan with {scheme!r}")
    plan = make_plan(cache, scheme, ckpt_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(plan, indent=1))
    return plan


def plan_cmd(args):
    p = OUT / "oof_plan.json"
    if p.exists() and args.overwrite:
        p.unlink()
    plan = load_plan(args.cache, args.scheme, args.ckpt_dir)
    for g in plan:
        print(f"{g['tag']:6s} {g['n_rois']:3d} ROIs  insts {','.join(g['insts'])}  -> {g['ckpt']}"
              f"{'  (exists)' if Path(g['ckpt']).exists() else ''}")


# ---------------------------------------------------------------- nuclei

def nuclei(args):
    from skimage.color import rgb2hed
    from segment_nuclei import ThresholdSeg, measure
    seg = None
    if args.segmenter == "stardist":
        import os
        os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
        from stardist.models import StarDist2D
        sd = StarDist2D.from_pretrained("2D_versatile_he")
    else:
        seg = ThresholdSeg()
    out = OUT / "nuclei"; out.mkdir(parents=True, exist_ok=True)
    P = pairs(args.bcss)[: args.limit or None]
    for n, (ip, mp) in enumerate(P):
        dest = out / f"{ip.stem}.parquet"
        if dest.exists() and not args.overwrite:
            continue
        rgb = load_rgb(ip, args.mpp)
        valid = np.asarray(Image.open(mp))
        valid = (valid[..., 0] if valid.ndim == 3 else valid) != 0
        if args.mpp != BCSS_MPP:
            valid = np.asarray(Image.fromarray(valid.astype(np.uint8)).resize(rgb.shape[1::-1], Image.NEAREST)) > 0
        elif rgb.shape[:2] != valid.shape:
            rgb = np.asarray(Image.fromarray(rgb).resize(valid.shape[::-1], Image.BILINEAR))
        lo, hi = np.percentile(rgb[::8, ::8][valid[::8, ::8]], (1, 99.8))
        H, W = rgb.shape[:2]
        T, M = args.tile, 64
        min_area = max(5, round(args.min_area * (BCSS_MPP / args.mpp) ** 2))
        rows = []
        for y0 in range(0, H, T):
            for x0 in range(0, W, T):
                if not valid[y0:y0 + T, x0:x0 + T].any():
                    continue
                ya, xa = max(0, y0 - M), max(0, x0 - M)
                yb, xb = min(H, y0 + T + M), min(W, x0 + T + M)
                tile = rgb[ya:yb, xa:xb]
                if args.segmenter == "stardist":
                    x = np.clip((tile.astype(np.float32) - lo) / max(hi - lo, 1e-3), 0, 1.2)
                    lab, _ = sd.predict_instances(x, prob_thresh=args.prob_thresh)
                else:
                    lab = seg(tile)
                if lab.max() == 0:
                    continue
                hed = rgb2hed(tile)
                df = measure(tile, lab, hed[..., 0], hed[..., 1], min_area=min_area)
                if df.empty:
                    continue
                df["y"] += ya; df["x"] += xa
                core = (df.y >= y0) & (df.y < y0 + T) & (df.x >= x0) & (df.x < x0 + T)
                rows.append(df[core])
        df = pd.concat(rows) if rows else pd.DataFrame()
        if not df.empty:
            yy, xx = df.y.astype(int).clip(0, H - 1), df.x.astype(int).clip(0, W - 1)
            df = df[valid[yy, xx]].copy()
            for c in ("diameter", "major_axis", "minor_axis"):
                df[c + "_um"] = df[c] * args.mpp
            df["area_um2"] = df.area * args.mpp ** 2
            r = args.mpp / BCSS_MPP          # store centres in native 0.25 um/px coordinates
            df["y"], df["x"] = df.y * r, df.x * r
        df.to_parquet(dest, index=False)
        print(f"  {n + 1}/{len(P)} {ip.stem[:28]}  {len(df)} nuclei")
    print(f"wrote {out}")


def nucleus_compartment(df, mask):
    """Compartment index (work resolution mask) under each nucleus centre."""
    yy = (df.y.values / F).astype(int).clip(0, mask.shape[0] - 1)
    xx = (df.x.values / F).astype(int).clip(0, mask.shape[1] - 1)
    return mask[yy, xx]


def local_density(df, r_um=25.0):
    from scipy.spatial import cKDTree
    P = df[["x", "y"]].values * BCSS_MPP
    if len(P) < 2:
        return np.zeros(len(P))
    t = cKDTree(P)
    return np.array([len(v) - 1 for v in t.query_ball_point(P, r_um)])


NUC_FEATS = ["diameter_um", "aspect", "circularity", "solidity", "h_mean", "h_std", "e_mean", "darkness", "local_n"]


def type_nuclei(stems, folds_of):
    """Weakly supervised nucleus typing, cross-fitted by institution fold."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    data = []
    for s in stems:
        p = OUT / "nuclei" / f"{s}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        if df.empty:
            continue
        gt = np.asarray(Image.open(OUT / "masks" / "gt" / f"{s}.png"))
        df["gt_comp"] = nucleus_compartment(df, gt)
        df["local_n"] = local_density(df)
        df["stem"], df["fold"] = s, folds_of[s]
        data.append(df)
    D = pd.concat(data, ignore_index=True)
    weak = D.gt_comp.map({TUM: 0, STR: 1, INF: 2}).fillna(-1).astype(int).values
    D["nuc_type"] = -1
    rng = np.random.default_rng(0)
    acc = []
    for k in sorted(D.fold.unique()):
        tr = np.where((D.fold != k).values & (weak >= 0))[0]
        tr = rng.choice(tr, min(len(tr), 300_000), replace=False)
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, class_weight="balanced", random_state=0)
        clf.fit(D[NUC_FEATS].values[tr], weak[tr])
        te = np.where((D.fold == k).values)[0]
        D.loc[D.index[te], "nuc_type"] = clf.predict(D[NUC_FEATS].values[te])
        m = weak[te] >= 0
        acc.append(pd.crosstab(weak[te][m], D.nuc_type.values[te][m]))
    cm = sum(acc).reindex(index=[0, 1, 2], columns=[0, 1, 2]).fillna(0)
    return D, cm


# ---------------------------------------------------------------- UNI

def uni(args):
    import torch
    from extract_features import load_backbone, pick_device
    device = pick_device()
    model, dim = load_backbone(args.backbone)
    model.to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    P = pairs(args.bcss)[: args.limit or None]
    feats, meta = [], []
    for n, (ip, mp) in enumerate(P):
        rgb = load_rgb(ip)
        _, valid = load_gt(mp, rgb.shape[:2])
        H, W = valid.shape
        S = 224
        tiles, pos = [], []
        for y in range(0, H - S + 1, S):
            for x in range(0, W - S + 1, S):
                t = rgb[y:y + S, x:x + S]
                if valid[y:y + S, x:x + S].mean() < 0.5 or (t.mean(-1) < 220).mean() < 0.5:
                    continue
                tiles.append(t); pos.append((y, x))
        for i in range(0, len(tiles), args.batch):
            x = torch.from_numpy(np.stack(tiles[i:i + args.batch])).permute(0, 3, 1, 2).float().to(device) / 255
            with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
                f = model((x - mean) / std).float()
            feats.append(f.cpu().numpy().astype(np.float16))
        meta += [(ip.stem, y, x) for y, x in pos]
        print(f"  {n + 1}/{len(P)} {ip.stem[:28]}  {len(tiles)} tiles")
    OUT.mkdir(parents=True, exist_ok=True)
    m = pd.DataFrame(meta, columns=["stem", "y", "x"])
    np.savez_compressed(OUT / f"uni_tiles_{args.backbone}.npz", features=np.concatenate(feats), stem=m.stem.values,
                        y=m.y.values, x=m.x.values, tile=224, mpp=WORK_MPP)
    print(f"wrote {OUT}/uni_tiles_{args.backbone}.npz  ({len(m)} tiles, dim {dim})")


# ---------------------------------------------------------------- features

def roi_features(mask, nuc, margin_um=100):
    """Readable features for one ROI from a compartment mask (work res) and typed nuclei."""
    from scipy import ndimage as ndi
    f = {}
    inside = mask < 7
    area = {c: (mask == i).sum() * WORK_MPP ** 2 / 1e6 for i, c in enumerate(COMP)}  # mm^2
    tot = sum(area[c] for c in COMP[:6]) + 1e-9
    for c in COMP[:6]:
        f[f"frac_{c}"] = area[c] / tot
    f["tumor_stroma_ratio"] = area["tumor"] / (area["tumor"] + area["stroma"] + 1e-9)
    f["inflammatory_in_stroma"] = area["inflammatory"] / (area["stroma"] + area["inflammatory"] + 1e-9)
    if nuc is not None and len(nuc):
        comp = nucleus_compartment(nuc, mask)
        typ = nuc.nuc_type.values
        lym = typ == 2
        f["nuclei_per_mm2"] = len(nuc) / max(inside.sum() * WORK_MPP ** 2 / 1e6, 1e-6)
        f["lymph_share"] = lym.mean()
        # stromal TILs: lymphocytes in stroma + inflammatory, per mm^2 of those compartments (TIL-WG style area)
        st_area = area["stroma"] + area["inflammatory"]
        f["sTIL_density"] = (lym & np.isin(comp, [STR, INF])).sum() / max(st_area, 1e-6)
        f["sTIL_area_pct"] = 100 * (area["inflammatory"] + (lym & (comp == STR)).sum() * 30e-6) / max(st_area, 1e-6)
        f["iTIL_density"] = (lym & (comp == TUM)).sum() / max(area["tumor"], 1e-6)
        f["iTIL_share"] = lym[comp == TUM].mean() if (comp == TUM).any() else np.nan
        # TILs within `margin_um` outside the tumour edge
        tum = mask == TUM
        if tum.any() and (~tum & inside).any():
            d = ndi.distance_transform_edt(~tum) * WORK_MPP
            band = (d > 0) & (d <= margin_um) & inside
            yy = (nuc.y.values / F).astype(int).clip(0, mask.shape[0] - 1)
            xx = (nuc.x.values / F).astype(int).clip(0, mask.shape[1] - 1)
            inb = band[yy, xx]
            f["margin_TIL_density"] = (lym & inb).sum() / max(band.sum() * WORK_MPP ** 2 / 1e6, 1e-6)
        t = nuc[(typ == 0) & (comp == TUM)]
        if len(t) >= 20:
            f["tumor_nuc_diam"] = t.diameter_um.median()
            f["tumor_nuc_diam_cv"] = t.diameter_um.std() / t.diameter_um.mean()
            f["tumor_nuc_h"] = t.h_mean.median()
            f["tumor_nuc_hstd"] = t.h_std.median()
            f["tumor_nuc_aspect"] = t.aspect.median()
            f["tumor_nuc_density"] = len(t) / max(area["tumor"], 1e-6)
    return f


TISSUE_F = ["frac_tumor", "frac_stroma", "frac_inflammatory", "frac_necrosis", "frac_fat", "tumor_stroma_ratio",
            "inflammatory_in_stroma"]
TIL_F = ["sTIL_density", "sTIL_area_pct", "iTIL_density", "iTIL_share", "margin_TIL_density", "lymph_share"]
NUCMORPH_F = ["tumor_nuc_diam", "tumor_nuc_diam_cv", "tumor_nuc_h", "tumor_nuc_hstd", "tumor_nuc_aspect",
              "tumor_nuc_density", "nuclei_per_mm2"]


def features(args):
    lab = pd.read_csv(LABELS)
    lab["stem"] = lab.file.str.replace(".png", "", regex=False)
    stems = [s for s in lab.stem if (OUT / "masks" / "gt" / f"{s}.png").exists()]
    from tissue_seg import institution
    insts = sorted({institution(s) for s in stems})
    # same institution folds as the U-Net when available, else a seeded institution split
    folds_of = {}
    if args.cache and (Path(args.cache) / "meta.json").exists():
        for k, g in enumerate(make_plan(args.cache, "five")):
            for s in stems:
                if institution(s) in g["insts"]:
                    folds_of[s] = k
    rng = np.random.default_rng(0)
    order = list(rng.permutation(insts))
    for s in stems:  # fallback when there is no plan (smoke tests)
        folds_of.setdefault(s, order.index(institution(s)) % args.folds)

    have_nuc = any((OUT / "nuclei" / f"{s}.parquet").exists() for s in stems)
    if have_nuc:
        D, cm = type_nuclei(stems, folds_of)
        cm.index = [f"weak:{NUC_CLASSES[i]}" for i in cm.index]; cm.columns = [f"pred:{NUC_CLASSES[i]}" for i in cm.columns]
        cm.to_csv(OUT / "nucleus_typing_confusion.csv")
        print("nucleus typing vs weak (pathologist-compartment) labels, out-of-fold:\n", cm.astype(int).to_string())
        nuc_by = {s: g for s, g in D.groupby("stem")}
        D[["stem", "x", "y", "nuc_type", "gt_comp"]].to_parquet(OUT / "nuclei_typed.parquet", index=False)
    else:
        print("no nuclei yet: nuclear features skipped")
        nuc_by = {}

    sources = ["gt"] + (["unet"] if (OUT / "masks" / "unet").exists() and any((OUT / "masks" / "unet").iterdir()) else [])
    rows = []
    for src in sources:
        for s in stems:
            p = OUT / "masks" / src / f"{s}.png"
            if not p.exists():
                continue
            mask = np.asarray(Image.open(p))
            mask = np.where(mask == 254, 255, mask)
            r = {"stem": s, "source": src, "fold": folds_of[s], **roi_features(mask, nuc_by.get(s))}
            rows.append(r)
    Fe = pd.DataFrame(rows)

    # UNI: mean-pooled and compartment-pooled (tile compartment = majority of the mask under it)
    uni_files = sorted(OUT.glob("uni_tiles_*.npz"))
    uni_tab = {}
    if uni_files:
        z = np.load(uni_files[0], allow_pickle=True)
        X, st, ty, tx, S = z["features"].astype(np.float32), z["stem"], z["y"], z["x"], int(z["tile"])
        for src in sources:
            pooled = {}
            for s in stems:
                idx = np.where(st == s)[0]
                if not len(idx):
                    continue
                mask = np.asarray(Image.open(OUT / "masks" / src / f"{s}.png"))
                comp = []
                for i in idx:
                    m = mask[ty[i]:ty[i] + S, tx[i]:tx[i] + S]
                    v = m[m < 7]
                    comp.append(np.bincount(v, minlength=7).argmax() if len(v) else 255)
                comp = np.array(comp)
                vec = {"all": X[idx].mean(0)}
                for c, name in [(TUM, "tumor"), (STR, "stroma"), (INF, "inflammatory")]:
                    vec[name] = X[idx[comp == c]].mean(0) if (comp == c).any() else X[idx].mean(0)
                pooled[s] = vec
            uni_tab[src] = pooled
        np.save(OUT / "uni_pooled.npy", uni_tab, allow_pickle=True)
        print(f"UNI pooled from {uni_files[0].name}: {len(X)} tiles")
    insample_check(stems, nuc_by)
    Fe = Fe.merge(lab.drop(columns=["file"]), on="stem", how="left")
    Fe.to_csv(OUT / "roi_features.csv", index=False)
    print(f"wrote {OUT}/roi_features.csv  ({len(Fe)} rows; sources {sources})")


def insample_check(stems, nuc_by):
    """When the U-Net masks are in-sample, compare them with fold-0 out-of-fold masks on fold 0's ROIs."""
    from scipy.stats import spearmanr
    chk = OUT / "masks" / "unet_check"
    if not chk.exists():
        return
    rows, pix = [], []
    for s in stems:
        if not (chk / f"{s}.png").exists():
            continue
        m = {src: np.asarray(Image.open(OUT / "masks" / d / f"{s}.png")) for src, d in
             [("gt", "gt"), ("in", "unet"), ("oof", "unet_check")]}
        v = m["gt"] < 7
        pix.append({"in_vs_gt": (m["in"][v] == m["gt"][v]).mean(), "oof_vs_gt": (m["oof"][v] == m["gt"][v]).mean()})
        for src in m:
            mk = np.where(m[src] == 254, 255, m[src])
            rows.append({"stem": s, "src": src, **roi_features(mk, nuc_by.get(s))})
    if not rows:
        return
    R = pd.DataFrame(rows)
    out = []
    for c in TISSUE_F + TIL_F + NUCMORPH_F:
        if c not in R:
            continue
        w = R.pivot(index="stem", columns="src", values=c).dropna()
        if len(w) < 8:
            continue
        out.append({"feature": c, "n": len(w),
                    "rho in-sample vs gt": spearmanr(w["in"], w["gt"])[0], "rho out-of-fold vs gt": spearmanr(w["oof"], w["gt"])[0],
                    "rho in-sample vs out-of-fold": spearmanr(w["in"], w["oof"])[0]})
    T = pd.DataFrame(out)
    P = pd.DataFrame(pix).mean()
    T.attrs["pix"] = P
    T.to_csv(OUT / "insample_vs_oof.csv", index=False)
    (OUT / "insample_vs_oof_pixel.json").write_text(json.dumps(P.to_dict()))
    print(f"in-sample check on {len(pix)} fold-0 ROIs: pixel acc in-sample {P.in_vs_gt:.3f} vs out-of-fold {P.oof_vs_gt:.3f}")


# ---------------------------------------------------------------- model

def cv_splits(y, groups, folds, seed, strat=None):
    from sklearn.model_selection import StratifiedGroupKFold
    s = y if strat is None else strat
    return list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(s)), s, groups))


def family_matrix(df, fam, uni_tab, src):
    if fam.startswith("UNI"):
        pool = uni_tab.get(src, {})
        dim = len(next(iter(pool.values()))["all"]) if pool else 1024
        keys = ["all"] if fam == "UNI mean" else ["tumor", "stroma", "inflammatory"]
        X = np.stack([np.concatenate([pool[s][k] for k in keys]) if s in pool else np.full(dim * len(keys), np.nan)
                      for s in df.stem])
        return X, "uni"
    cols = {"tissue": TISSUE_F, "TILs": TIL_F, "tumour nuclei": NUCMORPH_F,
            "readable (tissue+TILs+nuclei)": TISSUE_F + TIL_F + NUCMORPH_F}[fam]
    cols = [c for c in cols if c in df and df[c].notna().mean() > 0.5]
    return df[cols].values.astype(float), "hand"


def make_clf(kind, n):
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    steps = [SimpleImputer(strategy="median"), StandardScaler()]
    if kind == "uni":
        steps.append(PCA(min(16, n - 2), random_state=0))
    return make_pipeline(*steps, LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))


def cox_fit_predict(Xtr, ttr, etr, Xte, kind):
    from lifelines import CoxPHFitter
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    imp, sc = SimpleImputer(strategy="median").fit(Xtr), None
    A, B = imp.transform(Xtr), imp.transform(Xte)
    keep = A.std(0) > 1e-8                      # drop constant columns (they make Cox singular)
    if not keep.any():
        return np.zeros(len(Xte))
    A, B = A[:, keep], B[:, keep]
    sc = StandardScaler().fit(A); A, B = sc.transform(A), sc.transform(B)
    if kind == "uni" or A.shape[1] > 8:
        p = PCA(min(4 if kind == "uni" else 6, A.shape[1]), random_state=0).fit(A); A, B = p.transform(A), p.transform(B)
    cols = [f"x{i}" for i in range(A.shape[1])]
    d = pd.DataFrame(A, columns=cols); d["T"], d["E"] = ttr, etr
    try:
        m = CoxPHFitter(penalizer=1.0).fit(d, "T", "E")
    except Exception:                            # convergence failure -> uninformative risk for this fold
        return np.zeros(len(Xte))
    return m.predict_partial_hazard(pd.DataFrame(B, columns=cols)).values.ravel()


def model(args):
    from lifelines.utils import concordance_index
    from sklearn.metrics import roc_auc_score, roc_curve
    df_all = pd.read_csv(OUT / "roi_features.csv")
    up = OUT / "uni_pooled.npy"
    uni_tab = np.load(up, allow_pickle=True).item() if up.exists() else {}
    fams = ["tissue", "TILs", "tumour nuclei", "readable (tissue+TILs+nuclei)"]
    if uni_tab:
        fams = ["UNI mean", "UNI by compartment"] + fams
    res, rocs, km_data = [], {}, None
    md = ["# BCSS / TCGA triple-negative cohort: pooled layers", ""]
    for src in [x for x in ["gt", "unet"] if x in set(df_all.source)]:
        df = df_all[df_all.source == src].reset_index(drop=True)
        from tissue_seg import institution
        groups = df.stem.map(institution).values
        # ---- basal vs non-basal
        b = df.basal.notna().values
        yb = df.basal.values[b].astype(int)
        # ---- survival
        t = df.os_months.clip(lower=0.1).values; e = df.os_event.values.astype(int)
        late = {}
        for fam in fams:
            X, kind = family_matrix(df, fam, uni_tab, src)
            if X.shape[1] == 0 or np.isnan(X).all():
                continue
            aucs, cis, P_all, R_all = [], [], [], []
            for r in range(args.repeats):
                P = np.full(b.sum(), np.nan)
                for tr, te in cv_splits(yb, groups[b], args.folds, r):
                    P[te] = make_clf(kind, len(tr)).fit(X[b][tr], yb[tr]).predict_proba(X[b][te])[:, 1]
                aucs.append(roc_auc_score(yb, P)); P_all.append(P)
                R = np.zeros(len(df))
                for tr, te in cv_splits(e, groups, args.folds, 100 + r):
                    R[te] = cox_fit_predict(X[tr], t[tr], e[tr], X[te], kind)
                cis.append(concordance_index(t, -R, e)); R_all.append(R)
            late[fam] = (np.mean(P_all, 0), np.mean([pd.Series(x).rank().values for x in R_all], 0))
            rocs[(src, fam)] = roc_curve(yb, np.mean(P_all, 0))
            res.append({"masks": src, "features": fam, "n_feats": X.shape[1],
                        "basal_AUC": np.mean(aucs), "basal_AUC_sd": np.std(aucs),
                        "OS_cindex": np.mean(cis), "OS_cindex_sd": np.std(cis)})
        # ---- late fusion: average probability / risk rank of UNI and readable families
        if "UNI by compartment" in late and "readable (tissue+TILs+nuclei)" in late:
            pb = (late["UNI by compartment"][0] + late["readable (tissue+TILs+nuclei)"][0]) / 2
            rr = (late["UNI by compartment"][1] + late["readable (tissue+TILs+nuclei)"][1]) / 2
            rocs[(src, "fused")] = roc_curve(yb, pb)
            res.append({"masks": src, "features": "fused: UNI by compartment + readable", "n_feats": np.nan,
                        "basal_AUC": roc_auc_score(yb, pb), "basal_AUC_sd": np.nan,
                        "OS_cindex": concordance_index(t, -rr, e), "OS_cindex_sd": np.nan})
        if src == ("unet" if "unet" in df_all.source.values else "gt"):
            km_data = df
    R = pd.DataFrame(res)
    R.to_csv(OUT / "model_results.csv", index=False)

    # ---- biomarker analysis: stromal TILs and survival / basal (on the realistic masks)
    bio = []
    if km_data is not None:
        bio = biomarker(km_data, md)
    # ---- univariate readable features: basal vs non-basal
    uni_tests = univariate_basal(km_data) if km_data is not None else pd.DataFrame()

    fmt = R.copy()
    for c in ("basal_AUC", "OS_cindex"):
        fmt[c] = [f"{m:.3f}" + ("" if pd.isna(s) else f" ± {s:.3f}") for m, s in zip(R[c], R[c + "_sd"])]
    lab = df_all.drop_duplicates("stem")
    from tissue_seg import institution as _inst
    md += [f"{len(lab)} ROIs (one per patient), {lab.stem.map(_inst).nunique()} TCGA institutions; all ER-/PR-/HER2-not-positive.",
           f"Basal vs non-basal: {int((lab.basal == 1).sum())} vs {int((lab.basal == 0).sum())} "
           f"({int(lab.basal.isna().sum())} without PAM50). OS: {int(lab.os_event.sum())} deaths, "
           f"median follow-up {lab.os_months.median():.0f} months.",
           f"{args.repeats}x repeated {args.folds}-fold CV grouped by institution. 'gt' = pathologist masks "
           "(upper bound); 'unet' = U-Net masks (see below for whether they are in-sample or out-of-fold).", "",
           "## Basal vs non-basal (AUC) and overall survival (C-index), per feature family", "",
           fmt.drop(columns=["basal_AUC_sd", "OS_cindex_sd"]).to_markdown(index=False), "",
           f"Chance: AUC 0.5, C-index 0.5. With {int((lab.basal == 0).sum())} non-basal cases and {int(lab.os_event.sum())} deaths, small differences between families are noise.", ""]
    md += bio
    ms = OUT / "mask_source.json"
    if ms.exists():
        md += [f"U-Net masks used for the 'unet' rows: **{json.loads(ms.read_text())['unet']}**.", ""]
    cmp_f = OUT / "insample_vs_oof.csv"
    if cmp_f.exists():
        P = json.loads((OUT / "insample_vs_oof_pixel.json").read_text())
        md += ["## How optimistic are in-sample masks? (fold 0's 38 ROIs from 5 held-out institutions)", "",
               f"Pixel accuracy vs pathologist: in-sample {P['in_vs_gt']:.3f}, out-of-fold {P['oof_vs_gt']:.3f}.", "",
               "Spearman correlation of each per-ROI feature across ROIs. If out-of-fold features track the pathologist "
               "almost as well as in-sample ones, the in-sample 'unet' results above are a fair stand-in.", "",
               pd.read_csv(cmp_f).to_markdown(index=False, floatfmt=".2f"), ""]
    if not uni_tests.empty:
        md += ["## Readable features, basal vs non-basal (Mann-Whitney, BH)", "",
               uni_tests.to_markdown(index=False, floatfmt=".3g"), ""]
    tc = OUT / "nucleus_typing_confusion.csv"
    if tc.exists():
        md += ["## Nucleus typing vs pathologist compartment (out-of-fold, weak labels)", "",
               pd.read_csv(tc, index_col=0).astype(int).to_markdown(), "",
               "Weak labels are noisy by design (a lymphocyte inside a tumour region counts as 'tumour').", ""]
    (OUT / "summary.md").write_text("\n".join(md))
    plots(R, rocs, km_data, uni_tests)
    print("\n".join(md))


def biomarker(df, md):
    from lifelines import CoxPHFitter, KaplanMeierFitter
    from lifelines.statistics import logrank_test
    out = []
    d = df.copy()
    d["stage_num"] = d.stage_group.map({"I": 1, "II": 2, "III": 3, "IV": 4})
    rows = []
    for feat in ["sTIL_density", "sTIL_area_pct", "iTIL_density", "margin_TIL_density", "frac_inflammatory",
                 "frac_necrosis", "tumor_nuc_diam_cv"]:
        if feat not in d or d[feat].notna().sum() < 30:
            continue
        x = np.log1p(d[feat].clip(lower=0)) if "density" in feat or "pct" in feat else d[feat]
        if not x.std() > 0:
            continue
        dd = pd.DataFrame({"z": (x - x.mean()) / x.std(), "stage": d.stage_num, "age": d.age / 10,
                           "T": d.os_months.clip(lower=0.1), "E": d.os_event}).dropna()
        for adj in (False, True):
            cols = ["z", "T", "E"] + (["stage", "age"] if adj else [])
            try:
                m = CoxPHFitter().fit(dd[cols], "T", "E")
            except Exception as ex:
                print(f"Cox failed for {feat} ({'adjusted' if adj else 'unadjusted'}): {type(ex).__name__}")
                continue
            s = m.summary.loc["z"]
            rows.append({"feature": feat, "adjusted": "stage+age" if adj else "none", "n": len(dd),
                         "HR per SD": s["exp(coef)"], "95% CI": f"{s['exp(coef) lower 95%']:.2f}-{s['exp(coef) upper 95%']:.2f}",
                         "p": s["p"]})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "biomarker_cox.csv", index=False)
    out += ["## Biomarker analysis (realistic masks): Cox per SD, unadjusted and adjusted for stage + age", "",
            "Literature expectation in TNBC: more TILs -> lower hazard (HR < 1).", "",
            T.to_markdown(index=False, floatfmt=".3g"), ""]
    if "sTIL_density" in d and d.sTIL_density.notna().sum() >= 20:
        d = d[d.sTIL_density.notna()]
        hi = d.sTIL_density > d.sTIL_density.median()
        lr = logrank_test(d.os_months[hi], d.os_months[~hi], d.os_event[hi], d.os_event[~hi])
        out += [f"Kaplan-Meier, stromal TIL density above vs below median: log-rank p = {lr.p_value:.3f} "
                f"(deaths {int(d.os_event[hi].sum())}/{int(hi.sum())} vs {int(d.os_event[~hi].sum())}/{int((~hi).sum())}).", ""]
    return out


def univariate_basal(df):
    from scipy.stats import mannwhitneyu
    d = df[df.basal.notna()]
    rows = []
    for c in TISSUE_F + TIL_F + NUCMORPH_F:
        if c not in d or d[c].notna().sum() < 30:
            continue
        a, b = d[c][d.basal == 1].dropna(), d[c][d.basal == 0].dropna()
        u, p = mannwhitneyu(a, b)
        rows.append({"feature": c, "basal median": a.median(), "non-basal median": b.median(),
                     "AUC (basal higher)": u / (len(a) * len(b)), "p": p})
    T = pd.DataFrame(rows)
    if T.empty:
        return T
    p = T.p.values; o = np.argsort(p); q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]; T.loc[T.index[o], "q"] = np.minimum(q, 1)
    return T.sort_values("p")


# ---------------------------------------------------------------- figures

def plots(R, rocs, df, uni_tests):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    # results bars
    fig, ax = plt.subplots(1, 2, figsize=(12, 0.45 * R.features.nunique() + 1.8))
    fams = list(dict.fromkeys(R.features))
    for a, (m, lab) in zip(ax, [("basal_AUC", "basal vs non-basal AUC"), ("OS_cindex", "overall survival C-index")]):
        for j, src in enumerate(sorted(R.masks.unique())):
            r = R[R.masks == src].set_index("features").reindex(fams)
            a.barh(np.arange(len(fams)) + 0.38 * j, r[m], 0.36, xerr=r[m + "_sd"].fillna(0),
                   label=f"{src} masks", color=["#9ecae1", "#3182bd"][j % 2])
        a.axvline(0.5, color="k", lw=0.8, ls="--"); a.set_xlim(0.3, 1.0)
        a.set_yticks(np.arange(len(fams)) + 0.19); a.set_yticklabels(fams, fontsize=8); a.invert_yaxis()
        a.set_title(lab, fontsize=10)
    ax[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "model_results.png", dpi=150); plt.close(fig)
    # ROC
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    for (src, fam), (fpr, tpr, _) in rocs.items():
        if src == ("unet" if any(k[0] == "unet" for k in rocs) else "gt"):
            ax.plot(fpr, tpr, label=fam, lw=1.3)
    ax.plot([0, 1], [0, 1], "k--", lw=0.7); ax.set_xlabel("1 - specificity"); ax.set_ylabel("sensitivity")
    ax.set_title("Basal vs non-basal (out-of-fold, mean of repeats)", fontsize=9); ax.legend(fontsize=6.5)
    fig.tight_layout(); fig.savefig(FIG / "roc_basal.png", dpi=150); plt.close(fig)
    # KM
    if df is not None and "sTIL_density" in df and df.sTIL_density.notna().sum() >= 20:
        df = df[df.sTIL_density.notna()]
        from lifelines import KaplanMeierFitter
        fig, ax = plt.subplots(figsize=(5, 4))
        hi = df.sTIL_density > df.sTIL_density.median()
        for m, lab, col in [(hi, "stromal TILs high", "#3182bd"), (~hi, "stromal TILs low", "#de2d26")]:
            KaplanMeierFitter().fit(df.os_months[m], df.os_event[m], label=f"{lab} (n={int(m.sum())})").plot_survival_function(ax=ax, color=col, ci_show=False)
        ax.set_xlabel("months"); ax.set_ylabel("overall survival"); ax.set_title("TNBC (BCSS/TCGA), split at median", fontsize=9)
        fig.tight_layout(); fig.savefig(FIG / "km_stromal_tils.png", dpi=150); plt.close(fig)
    # basal strips
    if not uni_tests.empty:
        top = uni_tests.head(8)
        d = df[df.basal.notna()]
        fig, ax = plt.subplots(1, len(top), figsize=(2.0 * len(top), 3.2))
        for a, (_, r) in zip(np.atleast_1d(ax), top.iterrows()):
            for k, (v, col) in enumerate([(0, "#888888"), (1, "#3182bd")]):
                x = d[r.feature][d.basal == v].dropna()
                a.scatter(np.full(len(x), k) + np.random.default_rng(0).uniform(-0.15, 0.15, len(x)), x, s=10, color=col, alpha=0.7)
                a.hlines(x.median(), k - 0.3, k + 0.3, color="k")
            a.set_xticks([0, 1]); a.set_xticklabels(["non-basal", "basal"], fontsize=7)
            a.set_title(f"{r.feature}\nAUC {r['AUC (basal higher)']:.2f}, q {r.q:.2g}", fontsize=7); a.tick_params(labelsize=6)
        fig.tight_layout(); fig.savefig(FIG / "basal_features.png", dpi=150); plt.close(fig)


def examples(args):
    """Image | U-Net (or GT) mask | typed nuclei for a few ROIs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(OUT / "roi_features.csv")
    src = "unet" if (df.source == "unet").any() else "gt"
    df = df[df.source == src].dropna(subset=["sTIL_density"]).sort_values("sTIL_density")
    pick = [df.stem.iloc[i] for i in np.linspace(0, len(df) - 1, args.n).astype(int)]
    P = {ip.stem: ip for ip, _ in pairs(args.bcss)}
    fig, ax = plt.subplots(len(pick), 3, figsize=(13, 4.2 * len(pick)))
    for r, s in enumerate(pick):
        rgb = load_rgb(P[s]); mask = np.asarray(Image.open(OUT / "masks" / src / f"{s}.png"))
        col = np.full(mask.shape + (3,), 255, np.uint8); v = mask < 7; col[v] = COLORS[mask[v]]
        nuc = pd.read_parquet(OUT / "nuclei" / f"{s}.parquet") if (OUT / "nuclei" / f"{s}.parquet").exists() else None
        row = df[df.stem == s].iloc[0]
        ax[r, 0].imshow(rgb); ax[r, 0].set_title(f"{s[:12]}  PAM50 {row.pam50}  sTIL {row.sTIL_density:.0f}/mm²", fontsize=9)
        ax[r, 1].imshow(col); ax[r, 1].set_title(f"{src} tissue mask", fontsize=9)
        ax[r, 2].imshow(rgb, alpha=0.5); ax[r, 2].set_title("nuclei: red tumour, green stromal, blue lymphocyte", fontsize=9)
        typed = OUT / "nuclei_typed.parquet"
        if typed.exists():
            t = pd.read_parquet(typed, filters=[("stem", "==", s)])
            for k, c in enumerate(["#d62728", "#2ca02c", "#1f77b4"]):
                m = t.nuc_type == k
                ax[r, 2].scatter(t.x[m] / F, t.y[m] / F, s=0.6, color=c)
        for a in ax[r]:
            a.axis("off")
    fig.tight_layout(); fig.savefig(FIG / "examples.png", dpi=110); plt.close(fig)
    print(f"wrote {FIG}/examples.png")


# ---------------------------------------------------------------- continuum

PAM_ORDER = ["Basal", "Her2", "Normal", "Luminal"]
PAM_COL = {"Basal": "#cb181d", "Her2": "#6a51a3", "Normal": "#41ab5d", "Luminal": "#2171b5", "no PAM50": "#bdbdbd"}


def pseudo_f(Zn, lab, cs):
    g = Zn.mean(0)
    between = sum((lab == c).sum() * np.sum((Zn[lab == c].mean(0) - g) ** 2) for c in cs)
    within = sum(np.sum((Zn[lab == c] - Zn[lab == c].mean(0)) ** 2) for c in cs)
    return (between / (len(cs) - 1)) / (within / (len(Zn) - len(cs)))


def separation(Z, lab, n_perm=2000, seed=0, cosine=True):
    """Pseudo-F (PERMANOVA-like) of groups `lab` in Z, permutation p, and cosine distance between centres."""
    Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True) if cosine else Z
    cs = [c for c in pd.unique(lab) if (lab == c).sum() >= 2]
    keep = np.isin(lab, cs)
    Zk, lk = Zn[keep], lab[keep]
    f = pseudo_f(Zk, lk, cs)
    rng = np.random.default_rng(seed)
    null = np.array([pseudo_f(Zk, rng.permutation(lk), cs) for _ in range(n_perm)])
    return f, (np.sum(null >= f) + 1) / (n_perm + 1)


def centre_distances(Z, lab, order):
    Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    cs = [c for c in order if (lab == c).any()]
    C = np.stack([Zn[lab == c].mean(0) for c in cs])
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    return pd.DataFrame(1 - C @ C.T, index=cs, columns=cs)


def neighbour_shares(Z, lab, order, k=5):
    Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    S = Zn @ Zn.T
    np.fill_diagonal(S, -np.inf)
    nn = np.argsort(-S, axis=1)[:, :k]
    cs = [c for c in order if (lab == c).any()]
    M = pd.DataFrame(0.0, index=cs, columns=cs)
    for i in range(len(Z)):
        for j in nn[i]:
            M.loc[lab[i], lab[j]] += 1 / k
    counts = pd.Series(lab).value_counts()
    return M.div(counts[M.index], axis=0), counts[cs] / counts[cs].sum()


def oof_axis(Z, y, groups, repeats=10, folds=5, pcs=32):
    """Out-of-fold logistic score (institution-grouped), averaged over repeats."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    s, n = np.zeros(len(Z)), np.zeros(len(Z))
    for r in range(repeats):
        for tr, te in cv_splits(y, groups, folds, r):
            steps = [StandardScaler()] + ([PCA(min(pcs, len(tr) - 1, Z.shape[1]), random_state=0)] if Z.shape[1] > pcs else [])
            clf = make_pipeline(*steps, LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))
            s[te] += clf.fit(Z[tr], y[tr]).decision_function(Z[te]); n[te] += 1
    return s / np.maximum(n, 1)


def cox_axis(d, col):
    from lifelines import CoxPHFitter
    rows = []
    x = d[col]
    dd = pd.DataFrame({"z": (x - x.mean()) / x.std(), "stage": d.stage_group.map({"I": 1, "II": 2, "III": 3, "IV": 4}),
                       "age": d.age / 10, "T": d.os_months.clip(lower=0.1), "E": d.os_event}).dropna()
    for adj in (False, True):
        cols = ["z", "T", "E"] + (["stage", "age"] if adj else [])
        try:
            s = CoxPHFitter(penalizer=0.01).fit(dd[cols], "T", "E").summary.loc["z"]
        except Exception as ex:
            print(f"Cox failed for {col}: {type(ex).__name__}")
            continue
        rows.append({"axis": col, "adjusted": "stage+age" if adj else "none", "n": len(dd), "HR per SD": s["exp(coef)"],
                     "95% CI": f"{s['exp(coef) lower 95%']:.2f}-{s['exp(coef) upper 95%']:.2f}", "p": s["p"]})
    return rows


def continuum(args):
    """Molecular subtypes as positions in embedding space, not only classes.

    Spaces: UNI mean (whole ROI), UNI tumour-compartment, readable features (standardised).
    TCGA site (institution) plays the role magnification played on BreakHis: it is tested first,
    and the main maps are shown after removing each institution's mean (sensitivity: raw).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr, kruskal
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from tissue_seg import institution
    co, cf = OUT / "continuum", FIG / "continuum"
    co.mkdir(parents=True, exist_ok=True); cf.mkdir(parents=True, exist_ok=True)

    df_all = pd.read_csv(OUT / "roi_features.csv")
    src = args.source if args.source in set(df_all.source) else "gt"
    df = df_all[df_all.source == src].reset_index(drop=True)
    uni_tab = np.load(OUT / "uni_pooled.npy", allow_pickle=True).item()
    pool = uni_tab.get(src, uni_tab.get("gt"))
    df = df[df.stem.isin(pool)].reset_index(drop=True)
    inst = df.stem.map(institution).values
    pam = df.pam50.replace({"LumA": "Luminal", "LumB": "Luminal"}).fillna("no PAM50").values
    has = pam != "no PAM50"

    def centre(Z):
        Zc = Z - Z.mean(0)                          # sites with < 3 ROIs: cohort mean only
        for g in np.unique(inst):
            if (inst == g).sum() >= 3:
                Zc[inst == g] = Z[inst == g] - Z[inst == g].mean(0)
        return Zc

    readable = [c for c in TISSUE_F + TIL_F + NUCMORPH_F if c in df and df[c].notna().mean() > 0.5]
    R = df[readable].astype(float)
    for c in readable:
        if "density" in c or "pct" in c or c == "nuclei_per_mm2":
            R[c] = np.log1p(R[c].clip(lower=0))
    R = R.fillna(R.median())
    R = ((R - R.mean()) / R.std().replace(0, 1)).values

    spaces = {"UNI mean": np.stack([pool[s]["all"] for s in df.stem]).astype(float),
              "UNI tumour tiles": np.stack([pool[s]["tumor"] for s in df.stem]).astype(float),
              "readable features": R}
    sep_rows = []
    for name, Z in spaces.items():
        cos = name != "readable features"
        Zs = Z - Z.mean(0) if cos else Z            # cosine around the cohort mean, not the origin
        f_i, p_i = separation(Zs, inst, cosine=cos)
        Zc = centre(Z)
        for ver, ZZ in [("raw", Zs), ("institution-centred", Zc)]:
            f_p, p_p = separation(ZZ[has], pam[has], cosine=cos)
            yb = (pam[has] == "Basal").astype(int)
            f_b, p_b = separation(ZZ[has], np.where(yb == 1, "basal", "non-basal"), cosine=cos)
            sep_rows.append({"space": name, "version": ver, "institution pseudo-F (raw)": f_i, "institution p": p_i,
                             "PAM50 pseudo-F": f_p, "PAM50 p": p_p, "basal vs non-basal pseudo-F": f_b, "basal p": p_b})
    SEP = pd.DataFrame(sep_rows)
    SEP.to_csv(co / "separation_tests.csv", index=False)

    # main space: institution-centred UNI mean
    Zmain = centre(spaces["UNI mean"])
    Zn = Zmain / np.linalg.norm(Zmain, axis=1, keepdims=True)
    pca = PCA(10).fit(Zn)
    P = pca.transform(Zn)
    T = TSNE(2, perplexity=20, init="pca", random_state=0).fit_transform(PCA(30).fit_transform(Zn))
    Praw = PCA(2).fit_transform(spaces["UNI mean"] - spaces["UNI mean"].mean(0))
    rp = PCA(2).fit(R)
    PR = rp.transform(R)

    fig, ax = plt.subplots(1, 4, figsize=(22, 5.4))
    insts = sorted(set(inst)); cmap = plt.get_cmap("tab20", len(insts))
    for k, g in enumerate(insts):
        s = inst == g
        ax[0].scatter(Praw[s, 0], Praw[s, 1], color=cmap(k), s=22, label=g)
    ax[0].set_title(f"UNI mean, raw: coloured by TCGA site\nsite pseudo-F {SEP.iloc[0]['institution pseudo-F (raw)']:.2f}, p = {SEP.iloc[0]['institution p']:.4f}", fontsize=9)
    ax[0].legend(fontsize=5.5, ncol=3, loc="best")
    for a, E, title in [(ax[1], P[:, :2], f"UNI mean, site-centred: PCA (PC1 {100*pca.explained_variance_ratio_[0]:.0f}%, PC2 {100*pca.explained_variance_ratio_[1]:.0f}%)"),
                        (ax[2], T, "UNI mean, site-centred: t-SNE\n(local neighbourhoods only)"),
                        (ax[3], PR, f"readable features (tissue, TILs, nuclei): PCA\n(PC1 {100*rp.explained_variance_ratio_[0]:.0f}%, PC2 {100*rp.explained_variance_ratio_[1]:.0f}%)")]:
        for c in ["no PAM50"] + PAM_ORDER:
            s = pam == c
            if not s.any():
                continue
            a.scatter(E[s, 0], E[s, 1], color=PAM_COL[c], s=18 if c in ("Basal", "no PAM50") else 46,
                      edgecolor="k", lw=0.3, alpha=0.6 if c in ("Basal", "no PAM50") else 1, label=f"{c} (n={s.sum()})", zorder=1 if c in ("Basal", "no PAM50") else 3)
            if c != "no PAM50":
                cx, cy = np.median(E[s], 0)
                a.text(cx, cy, c, fontsize=9, weight="bold", ha="center", va="center", zorder=5,
                       bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=PAM_COL[c], alpha=0.85))
        a.set_title(title, fontsize=9)
    ax[1].legend(fontsize=7)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(cf / "embedding_maps.png", dpi=150); plt.close(fig)

    # distances / neighbours (labelled cases only)
    D = centre_distances(Zmain[has], pam[has], PAM_ORDER)
    M, expected = neighbour_shares(Zmain[has], pam[has], PAM_ORDER)
    D.to_csv(co / "centre_cosine_distance.csv"); M.to_csv(co / "nearest_neighbours.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3))
    im = ax[0].imshow(D.values, cmap="viridis")
    for i in range(len(D)):
        for j in range(len(D)):
            ax[0].text(j, i, f"{D.values[i, j]:.2f}", ha="center", va="center", fontsize=8, color="w" if D.values[i, j] < D.values.max() * 0.6 else "k")
    ax[0].set_xticks(range(len(D))); ax[0].set_xticklabels(D.columns); ax[0].set_yticks(range(len(D))); ax[0].set_yticklabels(D.index)
    row = SEP[(SEP.space == "UNI mean") & (SEP.version == "institution-centred")].iloc[0]
    ax[0].set_title(f"cosine distance between PAM50 centres (UNI, site-centred)\nPAM50 pseudo-F {row['PAM50 pseudo-F']:.2f}, p = {row['PAM50 p']:.3f}", fontsize=9)
    plt.colorbar(im, ax=ax[0], fraction=0.046)
    E = M / expected.values[None, :]
    im = ax[1].imshow(np.log2(E.values.astype(float) + 1e-3), cmap="RdBu_r", vmin=-2, vmax=2)
    for i in range(len(M)):
        for j in range(len(M)):
            ax[1].text(j, i, f"{100*M.values[i, j]:.0f}", ha="center", va="center", fontsize=8)
    ax[1].set_xticks(range(len(M))); ax[1].set_xticklabels(M.columns); ax[1].set_yticks(range(len(M))); ax[1].set_yticklabels([f"{c} (n={(pam == c).sum()})" for c in M.index])
    ax[1].set_xlabel("PAM50 of the 5 nearest ROIs"); ax[1].set_title("% of 5 nearest neighbours (colour = log2 over chance)", fontsize=9)
    plt.colorbar(im, ax=ax[1], fraction=0.046)
    fig.tight_layout(); fig.savefig(cf / "distances_neighbours.png", dpi=150); plt.close(fig)

    # continuous basal axis, out-of-fold (institution-grouped); scored for every ROI incl. no-PAM50
    yb = (pam[has] == "Basal").astype(int)
    axes = {}
    for name, Z in [("UNI", Zmain), ("readable", R)]:
        a_lab = oof_axis(Z[has], yb, inst[has], repeats=args.repeats)
        # ROIs without PAM50: fit on all labelled cases, score once (they were never in training)
        from sklearn.decomposition import PCA as _P
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        steps = [StandardScaler()] + ([_P(32, random_state=0)] if Z.shape[1] > 32 else [])
        full = make_pipeline(*steps, LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)).fit(Z[has], yb)
        v = np.full(len(Z), np.nan); v[has] = a_lab; v[~has] = full.decision_function(Z[~has])
        axes[f"basal_axis_{name}"] = v
    pos = df[["stem", "patient", "institution", "pam50", "basal", "os_months", "os_event", "stage_group", "age"]].copy()
    pos["group"] = pam
    for k, v in axes.items():
        pos[k] = v
    pos["PC1_UNI"], pos["PC2_UNI"] = P[:, 0], P[:, 1]
    pos["PC1_readable"], pos["PC2_readable"] = PR[:, 0], PR[:, 1]
    pos.to_csv(co / "roi_positions.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    order = ["Basal", "Her2", "Normal", "Luminal", "no PAM50"]
    kw = {}
    for a, k in zip(ax, ["basal_axis_UNI", "basal_axis_readable"]):
        for i, c in enumerate(order):
            v = pos.loc[pos.group == c, k].dropna()
            if not len(v):
                continue
            a.scatter(v, np.full(len(v), i) + np.random.default_rng(i).uniform(-0.18, 0.18, len(v)), color=PAM_COL[c], s=22, edgecolor="k", lw=0.3)
            a.hlines(i, v.quantile(0.25), v.quantile(0.75), color="k", lw=2); a.plot(v.median(), i, "k|", ms=14)
        a.axvline(0, color="grey", ls="--", lw=0.8)
        a.set_yticks(range(len(order))); a.set_yticklabels([f"{c} (n={(pos.group == c).sum()})" for c in order], fontsize=8)
        H = kruskal(*[pos.loc[pos.group == c, k].dropna() for c in PAM_ORDER if (pos.group == c).sum() >= 2])
        kw[k] = H.pvalue
        a.set_xlabel(f"non-basal-like  <-  out-of-fold score ({k.split('_')[-1]})  ->  basal-like")
        a.set_title(f"{k}: Kruskal-Wallis across PAM50 p = {H.pvalue:.3g}\n(no-PAM50 ROIs scored by a model fit on all labelled ROIs)", fontsize=9)
    fig.tight_layout(); fig.savefig(cf / "basal_axis.png", dpi=150); plt.close(fig)

    # what the axes track, and whether position predicts survival
    drv = []
    feats = [c for c in TISSUE_F + TIL_F + NUCMORPH_F + ["frac_normal_glands"] if c in df]
    for k in ["PC1_UNI", "PC2_UNI", "basal_axis_UNI", "PC1_readable"]:
        for c in feats:
            ok = df[c].notna() & pos[k].notna()
            if ok.sum() < 20:
                continue
            r, p = spearmanr(pos.loc[ok, k], df.loc[ok, c])
            drv.append({"axis": k, "feature": c, "rho": r, "p": p, "n": int(ok.sum())})
    DR = pd.DataFrame(drv)
    DR.to_csv(co / "axis_drivers.csv", index=False)
    piv = DR.pivot_table(index="feature", columns="axis", values="rho").reindex(columns=["PC1_UNI", "PC2_UNI", "basal_axis_UNI", "PC1_readable"])
    fig, ax = plt.subplots(figsize=(6.5, 0.3 * len(piv) + 1.3))
    im = ax.imshow(piv.values, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:+.2f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns, fontsize=8, rotation=20)
    ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index, fontsize=7)
    ax.set_title(f"What each axis tracks (Spearman rho, {len(df)} ROIs, {src} masks)", fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.05)
    fig.tight_layout(); fig.savefig(cf / "axis_drivers.png", dpi=150); plt.close(fig)

    cox = []
    for k in ["PC1_UNI", "PC2_UNI", "basal_axis_UNI", "basal_axis_readable", "PC1_readable", "PC2_readable"]:
        cox += cox_axis(pos, k)
    CX = pd.DataFrame(cox)
    CX.to_csv(co / "axis_survival_cox.csv", index=False)

    # cases sitting far from their label
    lab_pos = pos[pos.group != "no PAM50"]
    odd = pd.concat([lab_pos[lab_pos.group == "Basal"].nsmallest(5, "basal_axis_UNI"),
                     lab_pos[lab_pos.group != "Basal"].nlargest(5, "basal_axis_UNI")])
    odd = odd[["patient", "institution", "group", "basal_axis_UNI", "basal_axis_readable", "PC1_UNI"]]
    odd.to_csv(co / "off_position_cases.csv", index=False)

    top = DR.assign(a=DR.rho.abs()).sort_values("a", ascending=False).groupby("axis").head(5).drop(columns="a")
    md = ["# Molecular subtypes as an embedding continuum (BCSS / TCGA TNBC)", "",
          f"{len(df)} ROIs, {src} masks. PAM50: " + ", ".join(f"{c} {(pam == c).sum()}" for c in order) + " (LumA+LumB pooled as Luminal).",
          "TCGA site is tested first, as magnification was on BreakHis; the main maps remove each site's mean.",
          "Caveat: site-centring also removes real biology if subtype mix differs by site; the raw rows below are the sensitivity check.", "",
          "## Are groups separated? (pseudo-F, 2000 permutations; cosine for UNI, Euclidean for readable)", "",
          SEP.to_markdown(index=False, floatfmt=".3g"), "",
          "## Distance between PAM50 centres (UNI mean, site-centred, cosine)", "", D.round(3).to_markdown(), "",
          "## Share of each ROI's 5 nearest neighbours by PAM50 (%)", "", (100 * M).round(0).to_markdown(), "",
          "Chance share by column: " + ", ".join(f"{k} {100*v:.0f}%" for k, v in expected.items()), "",
          "## Continuous basal axis (out-of-fold, institution-grouped; 0 = boundary)", "",
          pos.groupby("group")[["basal_axis_UNI", "basal_axis_readable"]].median().loc[[g for g in order if g in set(pos.group)]].round(2).to_markdown(), "",
          "Kruskal-Wallis across PAM50 groups: " + ", ".join(f"{k} p = {v:.3g}" for k, v in kw.items()), "",
          "## Does position predict overall survival? (Cox per SD)", "", CX.to_markdown(index=False, floatfmt=".3g"), "",
          "## Strongest correlates of each axis", "", top.to_markdown(index=False, floatfmt=".3g"), "",
          "## Cases far from their label (worth a visual review)", "", odd.round(2).to_markdown(index=False), ""]
    (co / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("masks"); m.add_argument("--bcss", required=True); m.add_argument("--cache", default="/content/bcss_npy")
    m.add_argument("--ckpt-dir", default="results/tissue_unet"); m.add_argument("--scheme", default="reuse", choices=["reuse", "fast", "five"])
    m.add_argument("--tile", type=int, default=1024); m.add_argument("--tta", action="store_true"); m.add_argument("--gt-only", action="store_true")
    m.add_argument("--limit", type=int, default=0)
    pl = sub.add_parser("plan"); pl.add_argument("--cache", default="/content/bcss_npy")
    pl.add_argument("--scheme", default="reuse", choices=["reuse", "fast", "five"]); pl.add_argument("--ckpt-dir", default="results/tissue_unet")
    pl.add_argument("--overwrite", action="store_true")
    n = sub.add_parser("nuclei"); n.add_argument("--bcss", required=True); n.add_argument("--segmenter", default="stardist", choices=["stardist", "threshold"])
    n.add_argument("--tile", type=int, default=2048); n.add_argument("--prob-thresh", type=float, default=0.5)
    n.add_argument("--min-area", type=int, default=30, help="pixels at 0.25 um/px (rescaled for --mpp)")
    n.add_argument("--mpp", type=float, default=0.35, help="segmentation resolution; 0.35 matches the BreakHis calibration (200x, scale 1.4)"); n.add_argument("--limit", type=int, default=0); n.add_argument("--overwrite", action="store_true")
    u = sub.add_parser("uni"); u.add_argument("--bcss", required=True); u.add_argument("--backbone", default="uni")
    u.add_argument("--batch", type=int, default=64); u.add_argument("--limit", type=int, default=0)
    f = sub.add_parser("features"); f.add_argument("--cache", default="/content/bcss_npy"); f.add_argument("--folds", type=int, default=5)
    o = sub.add_parser("model"); o.add_argument("--repeats", type=int, default=10); o.add_argument("--folds", type=int, default=5)
    c = sub.add_parser("continuum"); c.add_argument("--source", default="unet", choices=["gt", "unet"]); c.add_argument("--repeats", type=int, default=10)
    e = sub.add_parser("examples"); e.add_argument("--bcss", required=True); e.add_argument("--n", type=int, default=3)
    args = ap.parse_args()
    {"plan": plan_cmd, "masks": masks, "nuclei": nuclei, "uni": uni, "features": features, "model": model, "continuum": continuum, "examples": examples}[args.cmd](args)


if __name__ == "__main__":
    main()
