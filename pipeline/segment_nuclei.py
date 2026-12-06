"""Segment every nucleus in BreakHis images with a pretrained H&E model, and
measure each one (size, shape, stain amounts).

Segmenters:
  stardist   StarDist `2D_versatile_he` (pretrained on H&E nuclei). Default.
  threshold  Hematoxylin threshold + watershed. A classical baseline, and lets
             the pipeline be tested offline without TensorFlow.

Colour: by default every image is Macenko-normalised to one reference image
before segmenting and measuring, and stain amounts are unmixed with that
reference's own stain vectors. Without this, benign and malignant BreakHis
images differ in overall colour cast, and "eosin inside nuclei" ends up
measuring the cast rather than the nuclei (what the first run showed).
--no-normalize turns it off.

Scale: the model only finds nuclei of roughly the size it was trained on, and
BreakHis has no pixel size. `calibrate` tries a grid of resize factors (and
detection thresholds) on sample images and scores each by how well the
detected nuclei cover the strongly hematoxylin-stained pixels (recall) without
spilling outside them (precision). Unlike tuning to the median size of the
nuclei that were found, this also counts the big nuclei the model MISSES, which
matters for malignant cases at 400x. Masks are resized back, so all
measurements are in original pixels: compare sizes within one magnification.

Outputs (in --out-dir, default results/nuclei):
  scale_{mag}.json           chosen resize factor + threshold, with the sweep table
  nuclei_{mag}_part*.parquet one row per nucleus (written in chunks: a Colab
                             disconnect only loses the current chunk)
  images_{mag}_part*.parquet one row per image (nucleus count, tissue area)
  {fig-dir}/nuclei_overlay_{mag}.png   outlines for visual QC

Usage:
    python segment_nuclei.py calibrate --mag 400
    python segment_nuclei.py run --mag 400
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import rgb2hed
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.measure import label as cc_label
from skimage.measure import regionprops_table
from skimage.morphology import binary_opening, disk, remove_small_objects
from skimage.segmentation import clear_border, find_boundaries, watershed

from preprocess import RobustMacenko, tissue_mask

MORPH = ("label", "area", "perimeter", "equivalent_diameter_area", "axis_major_length",
         "axis_minor_length", "eccentricity", "solidity", "extent", "centroid")
RENAME = {
    "equivalent_diameter_area": "diameter", "axis_major_length": "major_axis",
    "axis_minor_length": "minor_axis", "centroid-0": "y", "centroid-1": "x",
    "intensity_mean-0": "h_mean", "intensity_mean-1": "e_mean", "intensity_mean-2": "darkness",
    "intensity_std-0": "h_std",
}
DEFAULT_SCALES = {40: [1.0, 1.5, 2.0, 2.5, 3.0], 100: [0.8, 1.0, 1.3, 1.6, 2.0],
                  200: [0.7, 0.85, 1.0, 1.2, 1.4, 1.7], 400: [0.35, 0.45, 0.55, 0.65, 0.75, 0.9, 1.0]}


# ---------------------------------------------------------------- io

def write_table(df: pd.DataFrame, path: Path):
    try:
        df.to_parquet(path.with_suffix(".parquet"), index=False)
    except ImportError:  # no pyarrow: fall back to compressed CSV
        df.to_csv(path.with_suffix(".csv.gz"), index=False)


def read_tables(out_dir: Path, pattern: str) -> pd.DataFrame:
    files = sorted(out_dir.glob(pattern + ".parquet")) + sorted(out_dir.glob(pattern + ".csv.gz"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
                      for f in files], ignore_index=True)


# ---------------------------------------------------------------- colour

class Stains:
    """Prepares an image: optional Macenko normalisation, then per-pixel
    hematoxylin / eosin amounts."""

    def __init__(self, reference: Path | None):
        self.norm = RobustMacenko(np.array(Image.open(reference).convert("RGB"))) if reference else None

    def __call__(self, rgb: np.ndarray):
        if self.norm is None:
            hed = rgb2hed(rgb)
            return rgb, hed[..., 0], hed[..., 1]
        return self.norm(rgb)


def make_stains(args, df_full: pd.DataFrame) -> Stains:
    if args.no_normalize:
        return Stains(None)
    ref = args.reference or Path(df_full[df_full.label == 0].path.iloc[0])
    print(f"Macenko reference: {ref}")
    return Stains(ref)


# ---------------------------------------------------------------- segmenters

class StarDistSeg:
    def __init__(self, prob_thresh: float | None = None):
        os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")  # StarDist needs Keras 2 (tf-keras)
        from csbdeep.utils import normalize
        from stardist.models import StarDist2D

        self.model = StarDist2D.from_pretrained("2D_versatile_he")
        self.normalize = normalize
        self.prob_thresh = prob_thresh

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        kw = {} if self.prob_thresh is None else {"prob_thresh": self.prob_thresh}
        labels, _ = self.model.predict_instances(self.normalize(rgb, 1, 99.8, axis=(0, 1, 2)), **kw)
        return labels


class ThresholdSeg:
    """Hematoxylin channel -> Otsu -> distance-transform watershed."""

    prob_thresh = None

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        h = rgb2hed(rgb)[..., 0]
        mask = binary_opening(h > threshold_otsu(h), disk(1))
        mask = remove_small_objects(mask, 20)
        dist = ndi.distance_transform_edt(mask)
        peaks = peak_local_max(dist, min_distance=4, labels=cc_label(mask), exclude_border=False)
        markers = np.zeros(mask.shape, np.int32)
        markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
        return watershed(-dist, markers, mask=mask)


def make_segmenter(name, prob_thresh=None):
    return StarDistSeg(prob_thresh) if name == "stardist" else ThresholdSeg()


def segment(seg, rgb: np.ndarray, scale: float) -> np.ndarray:
    """Run the segmenter at `scale`, return labels at the original size."""
    if scale == 1.0:
        return seg(rgb).astype(np.int32)
    h, w = rgb.shape[:2]
    small = np.array(Image.fromarray(rgb).resize((round(w * scale), round(h * scale)), Image.BILINEAR))
    lab = seg(small).astype(np.int32)
    return np.array(Image.fromarray(lab).resize((w, h), Image.NEAREST))


# ---------------------------------------------------------------- measurements

def measure(rgb, labels, h, e, min_area: int) -> pd.DataFrame:
    """One row per nucleus. Nuclei cut by the image border are dropped (their
    shape is truncated). h_mean = hematoxylin (DNA stain) amount, h_std its
    unevenness (chromatin texture), e_mean = eosin, darkness = optical darkness."""
    labels = clear_border(labels)
    darkness = 1 - rgb.mean(-1) / 255.0
    t = regionprops_table(labels, intensity_image=np.stack([h, e, darkness], -1),
                          properties=MORPH + ("intensity_mean", "intensity_std"))
    df = pd.DataFrame(t).drop(columns=["intensity_std-1", "intensity_std-2"]).rename(columns=RENAME)
    df = df[df.area >= min_area].reset_index(drop=True)
    df["circularity"] = (4 * np.pi * df.area / df.perimeter.clip(lower=1) ** 2).clip(upper=1)
    df["aspect"] = df.minor_axis / df.major_axis.clip(lower=1e-6)
    return df


def hema_mask(h: np.ndarray) -> np.ndarray:
    """Strongly hematoxylin-stained pixels: where nuclei should be."""
    mask = binary_opening(h > threshold_otsu(h), disk(1))
    return remove_small_objects(mask, 15)


def coverage(labels, h):
    """Recall / precision of detected nuclei against the hematoxylin mask."""
    m, nuc = hema_mask(h), labels > 0
    inter = (m & nuc).sum()
    recall = inter / max(m.sum(), 1)
    precision = inter / max(nuc.sum(), 1)
    return recall, precision, 2 * recall * precision / max(recall + precision, 1e-9)


def overlay(rgb, labels):
    out = rgb.copy()
    out[find_boundaries(labels, mode="outer")] = (0, 255, 0)
    return out


# ---------------------------------------------------------------- commands

def load_index(args):
    full = pd.read_csv(args.index)
    full["image_idx"] = np.arange(len(full))  # row in the full index
    return full, full[full.magnification == args.mag].reset_index(drop=True)


def calibrate(args):
    full, df = load_index(args)
    sample = pd.concat([g.sample(min(len(g), args.n_sample // 2), random_state=0)
                        for _, g in df.groupby("label")])
    stains = make_stains(args, full)
    prepared = [stains(np.array(Image.open(p).convert("RGB"))) for p in sample.path]
    labels_of = sample.label.tolist()
    scales = args.scales or DEFAULT_SCALES[args.mag]
    probs = args.prob_threshes if args.segmenter == "stardist" else [None]

    rows = []
    for prob in probs:
        seg = make_segmenter(args.segmenter, prob)
        for scale in scales:
            f1s, recs, pres, counts, diams = [], [], [], [], []
            for (rgb, h, _), lab in zip(prepared, labels_of):
                labels = segment(seg, rgb, scale)
                r, p, f = coverage(labels, h)
                m = measure(rgb, labels, h, h, min_area=5)
                f1s.append(f); recs.append(r); pres.append(p); counts.append(len(m))
                diams += list(m.diameter * scale)
            row = {"prob_thresh": prob, "scale": scale, "f1": float(np.mean(f1s)),
                   "recall": float(np.mean(recs)), "precision": float(np.mean(pres)),
                   "nuclei_per_image": float(np.median(counts)),
                   "median_diameter_seen": float(np.median(diams)) if diams else float("nan")}
            rows.append(row)
            print(f"  prob {str(prob):>5}  scale {scale:.2f}:  F1 {row['f1']:.3f}  recall {row['recall']:.3f}"
                  f"  precision {row['precision']:.3f}  {row['nuclei_per_image']:.0f} nuclei/img"
                  f"  diameter seen {row['median_diameter_seen']:.1f}px")
    best = max(rows, key=lambda r: r["f1"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"scale_{args.mag}.json"
    out.write_text(json.dumps({"mag": args.mag, "scale": best["scale"], "prob_thresh": best["prob_thresh"],
                               "segmenter": args.segmenter, "normalized": not args.no_normalize,
                               "n_sample": len(sample), "best": best, "sweep": rows}, indent=2))
    print(f"{args.mag}x: best scale {best['scale']:.2f}, prob_thresh {best['prob_thresh']} "
          f"(F1 {best['f1']:.3f})  -> {out}")


def run(args):
    full, df = load_index(args)
    cfg_file = args.out_dir / f"scale_{args.mag}.json"
    cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
    if not cfg and args.scale is None:
        print(f"warning: no {cfg_file}; using scale 1.0 (run `calibrate` first)")
    scale = args.scale if args.scale is not None else cfg.get("scale", 1.0)
    prob = args.prob_thresh if args.prob_thresh is not None else cfg.get("prob_thresh")
    if args.limit:
        df = df.head(args.limit)
    seg = make_segmenter(args.segmenter, prob)
    stains = make_stains(args, full)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{args.mag}x: {len(df)} images, segmenter {args.segmenter}, scale {scale:.3f}, "
          f"prob_thresh {prob}, normalized {not args.no_normalize}")

    qc = set(df.groupby("label").head(args.n_overlay).index)
    qc_panels = []
    t0 = time.time()
    for start in range(0, len(df), args.chunk):
        part = f"{args.mag}_part{start // args.chunk:03d}"
        if any(args.out_dir.glob(f"nuclei_{part}.*")) and not args.overwrite:
            continue
        nuc_rows, img_rows = [], []
        for i in range(start, min(start + args.chunk, len(df))):
            r = df.iloc[i]
            raw = np.array(Image.open(r.path).convert("RGB"))
            rgb, h, e = stains(raw)
            labels = segment(seg, rgb, scale)
            m = measure(rgb, labels, h, e, args.min_area)
            m.insert(0, "image_idx", r.image_idx)
            nuc_rows.append(m)
            img_rows.append({"image_idx": r.image_idx, "patient": r.patient, "label": r.label,
                             "subtype": r.subtype, "magnification": r.magnification,
                             "n_nuclei": len(m), "tissue_px": int(tissue_mask(raw).sum()),
                             "scale": scale})
            if i in qc:
                qc_panels.append((r, overlay(rgb, labels), len(m)))
        write_table(pd.concat(nuc_rows, ignore_index=True), args.out_dir / f"nuclei_{part}")
        write_table(pd.DataFrame(img_rows), args.out_dir / f"images_{part}")
        done = min(start + args.chunk, len(df))
        print(f"  {done}/{len(df)} images  ({time.time() - t0:.0f}s)")
    if stains.norm is not None and stains.norm.failures:
        print(f"  Macenko fell back to raw colours on {stains.norm.failures} images")

    if qc_panels:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n = len(qc_panels)
        fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(4.2 * ((n + 1) // 2), 6), squeeze=False)
        for ax in axes.flat:
            ax.set_axis_off()
        for ax, (r, img, k) in zip(axes.flat, qc_panels):
            ax.imshow(img)
            ax.set_title(f"{r.subtype} ({'M' if r.label else 'B'}), {k} nuclei", fontsize=8)
        fig.suptitle(f"{args.segmenter} nuclei at {args.mag}x (scale {scale:.2f}, prob {prob}, "
                     f"{'Macenko' if stains.norm else 'raw colour'})", fontsize=10)
        fig.tight_layout()
        args.fig_dir.mkdir(parents=True, exist_ok=True)
        out = args.fig_dir / f"nuclei_overlay_{args.mag}.png"
        fig.savefig(out, dpi=150)
        print(f"wrote {out}")

    n = read_tables(args.out_dir, f"images_{args.mag}_part*")
    if len(n):
        print(f"{args.mag}x total: {len(n)} images, {int(n.n_nuclei.sum())} nuclei, "
              f"median {int(n.n_nuclei.median())} per image")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("calibrate", "run"):
        p = sub.add_parser(name)
        p.add_argument("--mag", type=int, default=400, choices=[40, 100, 200, 400])
        p.add_argument("--index", type=Path, default=Path("data/breakhis_index.csv"))
        p.add_argument("--segmenter", default="stardist", choices=["stardist", "threshold"])
        p.add_argument("--no-normalize", action="store_true", help="skip Macenko normalisation")
        p.add_argument("--reference", type=Path, help="Macenko reference (default: first benign image)")
        p.add_argument("--out-dir", type=Path, default=Path("results/nuclei"))
    c = sub.choices["calibrate"]
    c.add_argument("--n-sample", type=int, default=40)
    c.add_argument("--scales", type=float, nargs="+", help="resize factors to try")
    c.add_argument("--prob-threshes", type=float, nargs="+", default=[0.69, 0.5],
                   help="StarDist detection thresholds to try (0.69 = model default)")
    r = sub.choices["run"]
    r.add_argument("--scale", type=float, help="override the calibrated scale")
    r.add_argument("--prob-thresh", type=float, help="override the calibrated threshold")
    r.add_argument("--min-area", type=int, default=10, help="drop specks smaller than this (px)")
    r.add_argument("--chunk", type=int, default=250)
    r.add_argument("--n-overlay", type=int, default=3, help="QC images per class")
    r.add_argument("--fig-dir", type=Path, default=Path("figures"))
    r.add_argument("--limit", type=int)
    r.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    {"calibrate": calibrate, "run": run}[args.cmd](args)


if __name__ == "__main__":
    main()
