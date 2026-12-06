"""Among basal-like TNBC (BCSS / TCGA), does inflammation penetrate tumour regions, stay in the
surrounding stroma, or vary continuously between these patterns?

Per ROI
  * lymphocyte density as a function of signed distance to the tumour edge
    (-200 um deep inside tumour ... +300 um out into non-tumour tissue), from the tissue mask
    (U-Net by default, pathologist masks as a check) and typed nuclei
  * abundance   = log10 lymphocytes per mm2 of tissue (how much inflammation)
    penetration = log2 (density inside tumour / density in the surrounding 300 um)  (where it sits)
    rim index   = log2 (density 0-50 um outside the edge / density 100-300 um outside)
    -> inflamed (high, penetrating), excluded (high, stromal), desert (low) are corners of this space
  * two lymphocyte definitions: A = the pipeline's nucleus typer (morphology + colour + local density);
    B = a colour-free typer (size/shape only, same weak labels, same institution cross-fitting),
    because finding lymphocytes inside tumour is the stain-sensitive step

Is it a continuum or discrete phenotypes?
  1D: Gaussian mixture BIC (1-3 components), bimodality coefficient, Silverman bootstrap mode test
  2D (abundance x penetration) and profile shapes: k-medoids silhouette + bootstrap stability, GMM BIC

Robustness: definition A vs B, U-Net vs pathologist masks, share of variance explained by TCGA site
(ICC), and the continuum tests repeated on within-site percentiles.
Context: basal vs non-basal, correlation with necrosis / stroma / nuclear size, exploratory Cox.

    python pipeline/immune_penetration.py run [--bcss /path/to/BCSS]    # --bcss only for the image gallery
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

warnings.filterwarnings("ignore")
Image.MAX_IMAGE_PIXELS = None

from bcss_pipeline import COLORS, F, FIG, OUT, STR, TUM, INF, WORK_MPP, load_rgb, pairs  # noqa: E402

IP, IF = OUT / "immune_penetration", FIG / "immune_penetration"
BINS = np.arange(-200, 301, 25)                      # um, negative = inside tumour
CENT = (BINS[:-1] + BINS[1:]) / 2
PSEUDO = 25.0                                         # lymphocytes / mm2 added before log ratios
MIN_AREA_MM2 = 0.01
SHAPE_FEATS = ["diameter_um", "aspect", "circularity", "solidity", "extent", "eccentricity", "area_um2",
               "major_axis_um", "minor_axis_um"]


# ---------------------------------------------------------------- lymphocyte definition B (colour-free)

def colour_free_types(stems, folds):
    from sklearn.ensemble import HistGradientBoostingClassifier
    typed = pd.read_parquet(OUT / "nuclei_typed.parquet")
    parts = []
    for s in stems:
        n = pd.read_parquet(OUT / "nuclei" / f"{s}.parquet", columns=SHAPE_FEATS)
        t = typed[typed.stem == s]
        n["stem"], n["fold"], n["gt_comp"], n["typeA"] = s, folds[s], t.gt_comp.values, t.nuc_type.values
        n["x"], n["y"] = t.x.values, t.y.values
        parts.append(n)
    D = pd.concat(parts, ignore_index=True)
    weak = D.gt_comp.map({TUM: 0, STR: 1, INF: 2}).fillna(-1).astype(int).values
    D["typeB"] = -1
    rng = np.random.default_rng(0)
    for k in sorted(D.fold.unique()):
        tr = np.where((D.fold != k).values & (weak >= 0))[0]
        tr = rng.choice(tr, min(len(tr), 250_000), replace=False)
        clf = HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", random_state=0)
        clf.fit(D[SHAPE_FEATS].values[tr], weak[tr])
        te = np.where((D.fold == k).values)[0]
        D.loc[D.index[te], "typeB"] = clf.predict(D[SHAPE_FEATS].values[te])
    return D[["stem", "x", "y", "gt_comp", "typeA", "typeB"]]


# ---------------------------------------------------------------- per-ROI profile

def roi_profile(mask, nuc, lymph_col):
    from scipy.ndimage import distance_transform_edt
    tum = mask == TUM
    valid = tum | np.isin(mask, [STR, INF])          # tumour + stroma/inflammatory only (no necrosis, fat, glands)
    if tum.sum() == 0 or (valid & ~tum).sum() == 0:
        return None
    d_out = distance_transform_edt(~tum) * WORK_MPP         # um to nearest tumour pixel
    d_in = distance_transform_edt(tum) * WORK_MPP           # um to nearest non-tumour pixel
    sd = np.where(tum, -d_in, d_out)
    px_mm2 = (WORK_MPP / 1000) ** 2
    area = np.histogram(sd[valid], BINS)[0] * px_mm2
    yy = (nuc.y.values / F).astype(int).clip(0, mask.shape[0] - 1)
    xx = (nuc.x.values / F).astype(int).clip(0, mask.shape[1] - 1)
    inside = valid[yy, xx]
    L = (nuc[lymph_col].values == 2) & inside
    cnt = np.histogram(sd[yy[L], xx[L]], BINS)[0]
    dens = np.where(area >= MIN_AREA_MM2, cnt / np.maximum(area, 1e-9), np.nan)
    tissue = valid
    l_tissue = L
    a_t = tum.sum() * px_mm2
    a_s = (valid & ~tum & (d_out <= 300)).sum() * px_mm2
    n_t = (L & tum[yy, xx]).sum()
    n_s = (L & ~tum[yy, xx] & (d_out[yy, xx] <= 300)).sum()
    rim_a = (valid & ~tum & (d_out <= 50)).sum() * px_mm2
    far_a = (valid & ~tum & (d_out > 100) & (d_out <= 300)).sum() * px_mm2
    rim_n = (L & ~tum[yy, xx] & (d_out[yy, xx] <= 50)).sum()
    far_n = (L & ~tum[yy, xx] & (d_out[yy, xx] > 100) & (d_out[yy, xx] <= 300)).sum()
    in_t = inside & tum[yy, xx]
    out = {"lymph_share_in_tumour": float(L[in_t].mean()) if in_t.any() else np.nan,
           "n_lymph": int(L.sum()), "tumour_mm2": a_t, "near_stroma_mm2": a_s,
           "lymph_tumour_per_mm2": n_t / a_t, "lymph_stroma_per_mm2": n_s / max(a_s, 1e-9),
           "abundance": np.log10(l_tissue.sum() / max(tissue.sum() * px_mm2, 1e-9) + 1),
           "penetration": np.log2((n_t / a_t + PSEUDO) / (n_s / max(a_s, 1e-9) + PSEUDO)),
           "rim_index": np.log2((rim_n / max(rim_a, 1e-9) + PSEUDO) / (far_n / max(far_a, 1e-9) + PSEUDO)) if far_a >= MIN_AREA_MM2 else np.nan,
           "zero_intratumoral": int(n_t == 0)}
    return out, dens


# ---------------------------------------------------------------- continuum tests

def bimodality_coefficient(x):
    from scipy.stats import kurtosis, skew
    n = len(x)
    return (skew(x) ** 2 + 1) / (kurtosis(x) + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))


def silverman_test(x, n_boot=500, seed=0):
    """Silverman's critical-bandwidth test of H0: one mode. Small p = evidence for >= 2 modes."""
    from scipy.stats import gaussian_kde
    x = np.asarray(x, float)
    grid = np.linspace(x.min() - 1, x.max() + 1, 512)

    def n_modes(data, h):
        kde = gaussian_kde(data, bw_method=h / data.std(ddof=1))
        y = kde(grid)
        return int(np.sum((y[1:-1] > y[:-2]) & (y[1:-1] > y[2:])))
    lo, hi = 1e-3, x.std() * 3
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if n_modes(x, mid) > 1 else (lo, mid)
    h_crit = hi
    rng = np.random.default_rng(seed)
    var = x.var()
    count = 0
    for _ in range(n_boot):
        b = rng.choice(x, len(x), replace=True)
        b = b.mean() + (b - b.mean() + h_crit * rng.standard_normal(len(x))) / np.sqrt(1 + h_crit ** 2 / var)
        count += n_modes(b, h_crit) > 1
    return h_crit, count / n_boot


def gmm_bic(X, ks):
    from sklearn.mixture import GaussianMixture
    X = np.asarray(X, float).reshape(len(X), -1)
    return {k: GaussianMixture(k, random_state=0, n_init=5).fit(X).bic(X) for k in ks}


def kmedoid_scan(X, ks, n_boot=30):
    from embedding_spaces import kmedoids
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    rows = []
    for k in ks:
        lab, _ = kmedoids(D, k)
        rng = np.random.default_rng(k)
        boot = []
        for b in range(n_boot):
            i = np.sort(rng.choice(len(X), int(0.8 * len(X)), replace=False))
            boot.append(adjusted_rand_score(lab[i], kmedoids(D[np.ix_(i, i)], k, seed=b, restarts=3)[0]))
        rows.append({"k": k, "silhouette": silhouette_score(D, lab, metric="precomputed"), "bootstrap ARI": np.mean(boot),
                     "smallest": int(np.bincount(lab).min())})
    return pd.DataFrame(rows)


def continuum_tests(x, label):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    bic = gmm_bic(x, (1, 2, 3))
    h, p = silverman_test(x)
    return {"measure": label, "n": len(x), "GMM best k (BIC)": min(bic, key=bic.get),
            "BIC k=1": bic[1], "BIC k=2": bic[2], "BIC k=3": bic[3],
            "bimodality coef (>0.555 suggests 2 modes)": bimodality_coefficient(x), "Silverman p (one mode)": p}


def icc_site(v, site):
    """Share of variance between sites (one-way random-effects ICC(1)), sites with >= 3 ROIs."""
    d = pd.DataFrame({"v": v, "s": site}).dropna()
    d = d[d.groupby("s").v.transform("size") >= 3]
    g = d.groupby("s").v
    k = len(g); n = len(d); n0 = (n - (g.size() ** 2).sum() / n) / (k - 1)
    msb = (g.size() * (g.mean() - d.v.mean()) ** 2).sum() / (k - 1)
    msw = ((d.v - g.transform("mean")) ** 2).sum() / (n - k)
    return max(0.0, (msb - msw) / (msb + (n0 - 1) * msw))


def site_percentile(v, site):
    d = pd.DataFrame({"v": v, "s": site})
    ok = d.groupby("s").v.transform("size") >= 4
    r = d.groupby("s").v.rank(pct=True)
    return np.where(ok, r, np.nan)


# ---------------------------------------------------------------- run

def run(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import kruskal, mannwhitneyu, spearmanr
    from tissue_seg import institution
    IP.mkdir(parents=True, exist_ok=True); IF.mkdir(parents=True, exist_ok=True)
    feat = pd.read_csv(OUT / "roi_features.csv")
    base = feat[feat.source == "unet"].set_index("stem")
    stems = sorted(base.index)
    folds = base.fold.to_dict()

    nb = IP / "nuclei_types_AB.parquet"
    if nb.exists():
        N = pd.read_parquet(nb)
    else:
        print("training colour-free lymphocyte typer (definition B) ...", flush=True)
        N = colour_free_types(stems, folds)
        N.to_parquet(nb, index=False)
    by = dict(tuple(N.groupby("stem")))
    agree = pd.crosstab(N.typeA, N.typeB)
    lymA, lymB = N.typeA == 2, N.typeB == 2
    print(f"definition A vs B: lymphocyte calls agree on {np.mean(lymA == lymB):.3f} of nuclei; "
          f"of A-lymphocytes, {np.mean(lymB[lymA]):.2f} are also B", flush=True)

    rows, prof = [], {}
    for src in ["unet", "gt"]:
        for s in stems:
            p = OUT / "masks" / src / f"{s}.png"
            if not p.exists():
                continue
            mask = np.asarray(Image.open(p))
            mask = np.where(mask == 254, 255, mask)
            for col, tag in [("typeA", "A"), ("typeB", "B")]:
                r = roi_profile(mask, by[s], col)
                if r is None:
                    continue
                out, dens = r
                rows.append({"stem": s, "masks": src, "lymph_def": tag, **out})
                prof[(s, src, tag)] = dens
        print(f"profiles done for {src} masks", flush=True)
    R = pd.DataFrame(rows)
    lab = base[["patient", "institution", "pam50", "basal", "os_months", "os_event", "stage_group", "age",
                "frac_necrosis", "frac_stroma", "frac_tumor", "tumor_nuc_diam", "tumor_nuc_diam_cv", "tumor_nuc_h", "sTIL_density"]]
    R = R.merge(lab, left_on="stem", right_index=True)
    R["site"] = R.stem.map(institution)
    R["group"] = np.where(R.pam50 == "Basal", "Basal", np.where(R.pam50.notna(), "non-basal", "no PAM50"))
    R.to_csv(IP / "roi_indices.csv", index=False)
    P = pd.DataFrame([{"stem": k[0], "masks": k[1], "lymph_def": k[2], **{f"d{int(c)}": v for c, v in zip(CENT, d)}}
                      for k, d in prof.items()])
    P.to_csv(IP / "distance_profiles.csv", index=False)

    MD = args.main_def
    OD = "A" if MD == "B" else "B"
    main = R[(R.masks == "unet") & (R.lymph_def == MD)].set_index("stem")
    other = R[(R.masks == "unet") & (R.lymph_def == OD)].set_index("stem").reindex(main.index)
    # QC flags: implausible typing that the gallery exposed
    ratio = (main.n_lymph + 20) / (other.n_lymph + 20)
    main["qc_flag"] = np.where(main.lymph_share_in_tumour > args.max_tumour_lymph_share, "lymphocytes >"
                               f"{100 * args.max_tumour_lymph_share:.0f}% of tumour-region nuclei",
                               np.where((ratio > 5) | (ratio < 0.2), "typers disagree >5x on lymphocyte count", ""))
    adequate = (main.tumour_mm2 >= 0.05) & (main.near_stroma_mm2 >= 0.05)
    flagged_all = main[(main.group == "Basal") & adequate & (main.qc_flag != "")]
    flagged_all[["site", "qc_flag", "lymph_share_in_tumour", "n_lymph", "penetration", "abundance"]].to_csv(IP / "qc_flagged.csv")
    if not args.keep_flagged:
        adequate = adequate & (main.qc_flag == "")
    basal = main[(main.group == "Basal") & adequate]
    print(f"basal ROIs with enough tumour and stroma: {len(basal)} / {(main.group == 'Basal').sum()}", flush=True)

    # ---- continuum tests (basal)
    tests = [continuum_tests(basal.penetration, f"penetration ({MD}, U-Net)"),
             continuum_tests(basal.abundance, f"abundance ({MD}, U-Net)"),
             continuum_tests(basal.rim_index, f"rim index ({MD}, U-Net)")]
    alt = {}
    for src, ld in [("unet", OD), ("gt", MD), ("gt", OD)]:
        m = R[(R.masks == src) & (R.lymph_def == ld)].set_index("stem").reindex(basal.index)
        alt[(src, ld)] = m
        tests.append(continuum_tests(m.penetration, f"penetration ({ld}, {'pathologist' if src == 'gt' else 'U-Net'})"))
    pct = site_percentile(main.penetration.values, main.site.values)
    main["penetration_site_pct"] = pct
    basal = main[(main.group == "Basal") & adequate]
    tests.append(continuum_tests(basal.penetration - basal.groupby("site").penetration.transform("mean").where(
        basal.groupby("site").penetration.transform("size") >= 4), f"penetration, site-centred ({MD}, U-Net)"))
    T = pd.DataFrame(tests)
    T.to_csv(IP / "continuum_tests.csv", index=False)

    X2 = basal[["abundance", "penetration"]].values
    X2z = (X2 - X2.mean(0)) / X2.std(0)
    KM2 = kmedoid_scan(X2z, range(2, 7)); KM2.insert(0, "space", "abundance x penetration")
    bic2 = gmm_bic(X2z, (1, 2, 3, 4))
    Pb = P[(P.masks == "unet") & (P.lymph_def == MD)].set_index("stem").reindex(basal.index)
    dcols = [c for c in Pb.columns if c.startswith("d")]
    curves = np.log10(Pb[dcols].astype(float).fillna(Pb[dcols].median()).values + PSEUDO)
    shape = curves - curves[:, [i for i, c in enumerate(CENT) if 100 < c <= 300]].mean(1, keepdims=True)
    KMc = kmedoid_scan(shape, range(2, 7)); KMc.insert(0, "space", "profile shape (relative to far stroma)")
    KM = pd.concat([KM2, KMc]); KM.to_csv(IP / "kmedoid_scan.csv", index=False)
    from sklearn.decomposition import PCA
    pca = PCA(3).fit(shape); S = pca.transform(shape)
    basal = basal.assign(shape_PC1=S[:, 0], shape_PC2=S[:, 1])

    # ---- robustness
    rob = []
    for (src, ld), m in alt.items():
        for c in ["penetration", "abundance", "rim_index"]:
            ok = basal[c].notna() & m[c].notna()
            rob.append({"compare": f"{MD}, U-Net vs {ld}, {'pathologist' if src == 'gt' else 'U-Net'}", "index": c,
                        "spearman rho": spearmanr(basal.loc[ok, c], m.loc[ok, c])[0], "n": int(ok.sum())})
    ROB = pd.DataFrame(rob)
    site_rows = []
    allb = main[main.group == "Basal"]
    for c in ["abundance", "penetration", "rim_index", "lymph_tumour_per_mm2", "lymph_stroma_per_mm2"]:
        g = [x[c].dropna().values for _, x in basal.groupby("site") if x[c].notna().sum() >= 4]
        mB = alt[("unet", OD)]
        gB = [x[c].dropna().values for _, x in mB.assign(site=basal.site).groupby("site") if x[c].notna().sum() >= 4]
        site_rows.append({"index": c, f"ICC site ({MD})": icc_site(basal[c].values, basal.site.values),
                          f"Kruskal p site ({MD})": kruskal(*g).pvalue,
                          f"ICC site ({OD})": icc_site(mB[c].values, basal.site.values),
                          f"Kruskal p site ({OD})": kruskal(*gB).pvalue})
    SITE = pd.DataFrame(site_rows)
    ROB.to_csv(IP / "robustness_definitions.csv", index=False); SITE.to_csv(IP / "robustness_site.csv", index=False)

    # ---- context
    ctx = []
    for c in ["abundance", "penetration", "rim_index"]:
        b_ = main.loc[adequate & (main.group == "Basal"), c].dropna(); n_ = main.loc[adequate & (main.group == "non-basal"), c].dropna()
        ctx.append({"index": c, "basal median": b_.median(), "non-basal median": n_.median(),
                    "Mann-Whitney p": mannwhitneyu(b_, n_).pvalue, "n basal": len(b_), "n non-basal": len(n_)})
    CTX = pd.DataFrame(ctx)
    cor = []
    for c in ["abundance", "penetration", "rim_index", "shape_PC1"]:
        for f in ["frac_necrosis", "frac_stroma", "frac_tumor", "tumor_nuc_diam", "tumor_nuc_diam_cv", "tumor_nuc_h", "abundance"]:
            if f == c:
                continue
            ok = basal[c].notna() & basal[f].notna()
            r, p = spearmanr(basal.loc[ok, c], basal.loc[ok, f])
            cor.append({"index": c, "feature": f, "rho": r, "p": p})
    COR = pd.DataFrame(cor)
    cox = []
    from lifelines import CoxPHFitter
    for c in ["abundance", "penetration", "rim_index"]:
        for adj in (False, True):
            d = pd.DataFrame({"z": (basal[c] - basal[c].mean()) / basal[c].std(),
                              "stage": basal.stage_group.map({"I": 1, "II": 2, "III": 3, "IV": 4}), "age": basal.age / 10,
                              "T": basal.os_months.clip(lower=0.1), "E": basal.os_event}).dropna()
            cols = ["z", "T", "E"] + (["stage", "age"] if adj else [])
            try:
                s_ = CoxPHFitter(penalizer=0.01).fit(d[cols], "T", "E").summary.loc["z"]
                cox.append({"index": c, "adjusted": "stage+age" if adj else "none", "n": len(d), "deaths": int(d.E.sum()),
                            "HR per SD": s_["exp(coef)"], "95% CI": f"{s_['exp(coef) lower 95%']:.2f}-{s_['exp(coef) upper 95%']:.2f}", "p": s_["p"]})
            except Exception as ex:
                print("Cox failed", c, ex)
    COX = pd.DataFrame(cox)
    basal.to_csv(IP / "basal_positions.csv")

    # ---------------------------------------------------------------- figures
    # 1. profiles
    terc = pd.qcut(basal.penetration, 3, labels=["low (stroma-restricted)", "middle", "high (penetrating)"])
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    cols3 = {"low (stroma-restricted)": "#2171b5", "middle": "#969696", "high (penetrating)": "#cb181d"}
    for i in range(len(curves)):
        ax[0].plot(CENT, curves[i], color=cols3[terc.iloc[i]], alpha=0.12, lw=0.8)
    for t_, c_ in cols3.items():
        m = (terc == t_).values
        ax[0].plot(CENT, np.median(curves[m], 0), color=c_, lw=3, label=f"{t_} (n={m.sum()})")
    ax[0].axvline(0, color="k", lw=1); ax[0].set_xlabel("distance to tumour edge (um)   <- inside tumour | outside ->")
    ax[0].set_ylabel("log10 lymphocytes per mm2"); ax[0].legend(fontsize=7)
    ax[0].set_title("Basal ROIs: lymphocyte density vs distance to tumour edge\n(thin = one ROI; thick = median per penetration tertile)", fontsize=9)
    sc = ax[1].scatter(basal.abundance, basal.penetration, c=basal.rim_index, cmap="coolwarm", vmin=-1.5, vmax=1.5, s=30, edgecolor="k", lw=0.3)
    plt.colorbar(sc, ax=ax[1], label="rim index (edge vs far stroma)")
    ax[1].axhline(0, color="grey", ls="--", lw=0.8)
    for txt, (x_, y_) in {"inflamed": (0.95, 0.95), "excluded": (0.95, 0.05), "desert": (0.05, 0.5)}.items():
        ax[1].text(x_, y_, txt, transform=ax[1].transAxes, ha="right" if x_ > 0.5 else "left", va="top" if y_ > 0.5 else "bottom",
                   fontsize=10, weight="bold", color="#555")
    ax[1].set_xlabel("abundance: log10 lymphocytes per mm2 tissue"); ax[1].set_ylabel("penetration: log2 tumour / nearby stroma density")
    ax[1].set_title(f"Basal ROIs (n={len(basal)}): two axes, rho = {spearmanr(basal.abundance, basal.penetration)[0]:+.2f}", fontsize=9)
    ax[2].hist(basal.penetration, bins=20, color="#bdbdbd", edgecolor="k", density=True)
    from scipy.stats import gaussian_kde
    g_ = np.linspace(basal.penetration.min(), basal.penetration.max(), 200)
    ax[2].plot(g_, gaussian_kde(basal.penetration)(g_), color="k")
    t0 = T.iloc[0]
    ax[2].set_title(f"penetration distribution: GMM best k = {t0['GMM best k (BIC)']}, Silverman p (one mode) = {t0['Silverman p (one mode)']:.2f}\n"
                    f"bimodality coefficient {t0['bimodality coef (>0.555 suggests 2 modes)']:.2f} (>0.555 would suggest two modes)", fontsize=9)
    ax[2].set_xlabel("penetration")
    fig.tight_layout(); fig.savefig(IF / "profiles_and_axes.png", dpi=140); plt.close(fig)

    # 2. robustness
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.3))
    mB, mG = alt[("unet", OD)], alt[("gt", MD)]
    nm = {"A": "A (with colour)", "B": "B (colour-free)"}
    ax[0].scatter(basal.penetration, mB.penetration, s=14); ax[0].set_xlabel(f"penetration, {nm[MD]}"); ax[0].set_ylabel(f"penetration, {nm[OD]}")
    ax[0].set_title(f"lymphocyte definition: rho = {spearmanr(basal.penetration, mB.penetration, nan_policy='omit')[0]:.2f}", fontsize=9)
    ax[1].scatter(basal.penetration, mG.penetration, s=14); ax[1].set_xlabel("U-Net masks"); ax[1].set_ylabel("pathologist masks")
    ax[1].set_title(f"tissue masks: rho = {spearmanr(basal.penetration, mG.penetration, nan_policy='omit')[0]:.2f}", fontsize=9)
    order = basal.groupby("site").penetration.median().sort_values().index
    order = [o for o in order if (basal.site == o).sum() >= 3]
    ax[2].boxplot([basal.penetration[basal.site == o] for o in order], labels=order)
    sp = SITE.set_index("index")
    ax[2].set_title(f"by TCGA site (sites with >= 3 basal ROIs)\nsite share of variance (ICC): {MD} {sp.loc['penetration', f'ICC site ({MD})']:.2f}, "
                    f"{OD} {sp.loc['penetration', f'ICC site ({OD})']:.2f}", fontsize=9)
    ax[2].tick_params(axis="x", labelsize=7)
    ax[3].hist(basal.penetration_site_pct.dropna(), bins=10, color="#bdbdbd", edgecolor="k")
    ax[3].set_title("penetration as within-site percentile (should be flat)", fontsize=9)
    fig.tight_layout(); fig.savefig(IF / "robustness.png", dpi=130); plt.close(fig)

    # 3. stability scan
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for sp_, g in KM.groupby("space"):
        ax[0].plot(g.k, g.silhouette, marker="o", label=sp_); ax[1].plot(g.k, g["bootstrap ARI"], marker="o", label=sp_)
    ax[0].set_title("silhouette (k-medoids)", fontsize=9); ax[1].set_title("bootstrap stability (ARI)", fontsize=9)
    ax[0].legend(fontsize=7); ax[0].set_xlabel("k"); ax[1].set_xlabel("k")
    fig.tight_layout(); fig.savefig(IF / "cluster_scan.png", dpi=130); plt.close(fig)

    # 4. gallery
    if args.bcss:
        Pimg = {ip.stem: ip for ip, _ in pairs(args.bcss)}
        hiA = basal.abundance >= basal.abundance.quantile(0.5)
        picks = {"inflamed (high abundance, highest penetration)": basal[hiA].penetration.idxmax(),
                 "middle of the continuum": (basal.penetration - basal.penetration.median()).abs().idxmin(),
                 "excluded (high abundance, lowest penetration)": basal[hiA].penetration.idxmin(),
                 "desert (lowest abundance)": basal.abundance.idxmin()}
        fig, ax = plt.subplots(len(picks), 3, figsize=(15, 4.6 * len(picks)))
        for r_, (title, s) in enumerate(picks.items()):
            mask = np.asarray(Image.open(OUT / "masks" / "unet" / f"{s}.png"))
            rgb = load_rgb(Pimg[s])                                 # 0.5 um/px, same grid as the mask
            col = np.full(mask.shape + (3,), 255, np.uint8); v = mask < 7; col[v] = COLORS[mask[v]]
            n = by[s]; L = n[f"type{MD}"] == 2
            ax[r_, 0].imshow(rgb); ax[r_, 0].set_title(f"{title}\n{s[:12]}  site {basal.site[s]}  pen {basal.penetration[s]:+.1f}  abund {basal.abundance[s]:.2f}", fontsize=8)
            ax[r_, 1].imshow(col, alpha=0.55); ax[r_, 1].scatter(n.x[L] / F, n.y[L] / F, s=0.3, color="#08306b")
            ax[r_, 1].set_title("tissue (red tumour, pink stroma, blue inflammatory) + lymphocytes (dots)", fontsize=8)
            # zoom: 500 um window with tumour fraction closest to 0.5
            w = int(500 / WORK_MPP); best, bxy = 9, (0, 0)
            for y0 in range(0, max(1, mask.shape[0] - w), w // 2):
                for x0 in range(0, max(1, mask.shape[1] - w), w // 2):
                    win = mask[y0:y0 + w, x0:x0 + w]
                    if (win < 7).mean() < 0.9:
                        continue
                    f_ = abs((win == TUM).mean() - 0.5)
                    if f_ < best:
                        best, bxy = f_, (y0, x0)
            y0, x0 = bxy
            ax[r_, 2].imshow(rgb[y0:y0 + w, x0:x0 + w])
            m = L & (n.x / F >= x0) & (n.x / F < x0 + w) & (n.y / F >= y0) & (n.y / F < y0 + w)
            ax[r_, 2].scatter(n.x[m] / F - x0, n.y[m] / F - y0, s=6, facecolor="none", edgecolor="#00e5ff", lw=0.6)
            ax[r_, 2].contour((mask[y0:y0 + w, x0:x0 + w] == TUM).astype(float), levels=[0.5], colors="yellow", linewidths=1)
            ax[r_, 2].set_title("500 um zoom at a tumour edge: yellow = tumour boundary, cyan = lymphocytes", fontsize=8)
            for a in ax[r_]:
                a.axis("off")
        fig.tight_layout(); fig.savefig(IF / "gallery.png", dpi=95); plt.close(fig)
        print("wrote gallery", flush=True)

    # ---------------------------------------------------------------- summary
    nz = int(basal.zero_intratumoral.sum())
    md = ["# Immune penetration in basal-like TNBC (BCSS / TCGA)", "",
          f"Basal ROIs with >= 0.05 mm2 of tumour and of nearby stroma: {len(basal)} of {(main.group == 'Basal').sum()}. "
          f"Main analysis: U-Net masks, lymphocyte definition {MD} ({'colour-free' if MD == 'B' else 'with colour'}); "
          f"non-tumour side = stroma + inflammatory only. {len(flagged_all)} ROIs failed QC and are "
          f"{'kept' if args.keep_flagged else 'excluded'} (see qc_flagged.csv). {nz} ROIs have zero intratumoral lymphocytes "
          f"(pseudocount {PSEUDO:.0f}/mm2 in the log ratios).", "",
          f"Lymphocyte definitions A vs B agree on {np.mean(lymA == lymB):.3f} of nuclei; {np.mean(lymB[lymA]):.2f} of A-lymphocytes are also B.", "",
          "## QC-flagged ROIs", "", flagged_all[["site", "qc_flag", "lymph_share_in_tumour", "n_lymph"]].round(3).to_markdown(), "",
          "## Continuum or discrete? (basal ROIs)", "", T.to_markdown(index=False, floatfmt=".3g"), "",
          "2D Gaussian mixture BIC (abundance x penetration, standardised): " + ", ".join(f"k={k}: {v:.1f}" for k, v in bic2.items()), "",
          KM.to_markdown(index=False, floatfmt=".3f"), "",
          f"Profile-shape PCA: PC1 {100 * pca.explained_variance_ratio_[0]:.0f}%, PC2 {100 * pca.explained_variance_ratio_[1]:.0f}% of variance; "
          f"PC1 vs penetration rho = {spearmanr(basal.shape_PC1, basal.penetration)[0]:+.2f}.", "",
          "## Robustness: other lymphocyte definition and masks (Spearman with the main analysis)", "", ROB.to_markdown(index=False, floatfmt=".3f"), "",
          "## Robustness: how much is TCGA site? (basal ROIs)", "", SITE.to_markdown(index=False, floatfmt=".3g"), "",
          "## Basal vs non-basal", "", CTX.to_markdown(index=False, floatfmt=".3g"), "",
          "## What travels with penetration and abundance (basal, Spearman)", "",
          COR.sort_values("p").to_markdown(index=False, floatfmt=".3g"), "",
          "## Overall survival, basal only (exploratory, Cox per SD)", "", COX.to_markdown(index=False, floatfmt=".3g"), ""]
    (IP / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--bcss", default="")
    r.add_argument("--main-def", default="B", choices=["A", "B"], help="B = colour-free lymphocyte typer (less site-dependent)")
    r.add_argument("--max-tumour-lymph-share", type=float, default=0.35, help="QC: flag ROIs where more of the tumour-region nuclei are called lymphocytes")
    r.add_argument("--keep-flagged", action="store_true")
    args = ap.parse_args()
    {"run": run}[args.cmd](args)


if __name__ == "__main__":
    main()
