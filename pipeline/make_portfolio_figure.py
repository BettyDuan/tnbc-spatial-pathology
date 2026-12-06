"""One-page portfolio figure summarising the BCSS / TCGA TNBC results.

    python pipeline/make_portfolio_figure.py --bcss /path/to/BCSS     # --bcss only for the H&E example crop
Writes figures/portfolio_bcss_summary.png and .pdf
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
R = Path("results/bcss")
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
C_UNI, C_SEG, C_NUC, C_GNN = "#257de0", "#f47230", "#00b894", "#6a4ce2"   # reference categorical slots 1,2,3,7
C_BASAL, C_OTHER = "#ec4647", "#257de0"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
                     "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlecolor": TXT, "axes.titlelocation": "left"})


def clean(ax, grid="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8); ax.set_axisbelow(True)


def takeaway(ax, text, y=None):
    ax.text(0, 1.03, text, transform=ax.transAxes, fontsize=8.3, color=TXT2, va="bottom", style="italic", linespacing=1.35)


def title(ax, text):
    ax.text(0, 1.16, text, transform=ax.transAxes, fontsize=11, weight="bold", color=TXT, va="bottom")


def panel_label(ax, s):
    ax.text(-0.1, 1.16, s, ha="right", transform=ax.transAxes, fontsize=14, weight="bold", color=TXT, va="bottom")


def pipeline(ax):
    ax.axis("off"); ax.set_xlim(-0.2, 10.4); ax.set_ylim(0, 4.6)

    def box(x, y, w, h, title, sub, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.15", fc=col + "1f", ec=col, lw=1.4))
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=7.8, weight="bold", color=TXT)
        ax.text(x + w / 2, y + h * 0.25, sub, ha="center", va="center", fontsize=6.6, color=TXT2, linespacing=1.2)
    box(-0.15, 1.6, 2.15, 1.4, "H&E", "151 TNBC\npatients, 21 sites", "#7f7f7f")
    rows = [(3.35, "UNI foundation model", "tile embeddings", C_UNI),
            (2.0, "U-Net tissue map", "tumour, stroma,\nimmune, necrosis", C_SEG),
            (0.65, "StarDist nuclei", "shape + type\n(lymphocyte, tumour)", C_NUC)]
    for y, t, s, c in rows:
        box(2.7, y, 3.1, 1.0, t, s, c)
        ax.annotate("", xy=(2.68, y + 0.5), xytext=(2.02, 2.3), arrowprops=dict(arrowstyle="->", color="#9e9e9e", lw=1))
    box(6.6, 0.65, 3.6, 1.0, "Cell graph (GNN)", "self-supervised,\nno labels", C_GNN)
    ax.annotate("", xy=(6.58, 1.15), xytext=(5.82, 1.15), arrowprops=dict(arrowstyle="->", color="#9e9e9e", lw=1))
    box(6.6, 2.0, 3.6, 1.0, "TILs, immune layout", "per tissue\ncompartment", C_SEG)
    ax.annotate("", xy=(6.58, 2.5), xytext=(5.82, 2.5), arrowprops=dict(arrowstyle="->", color="#9e9e9e", lw=1))
    ax.annotate("", xy=(6.58, 2.35), xytext=(5.82, 1.3), arrowprops=dict(arrowstyle="->", color="#9e9e9e", lw=1))
    box(6.6, 3.35, 3.6, 1.0, "Readouts", "PAM50 subtype,\noverall survival", "#7f7f7f")
    ax.text(-0.15, 0.1, "Performance: 10x repeated 5-fold CV, whole TCGA sites held out.",
            fontsize=7, color=TXT2)


def layer_dots(ax):
    m = pd.read_csv(R / "model_results.csv"); m = m[m.masks == "unet"].set_index("features")
    chk = pd.read_csv(R / "embedding_spaces/check_results.csv").set_index("space")
    g = chk.loc[["GNN (no stain, seed 0)", "GNN (no stain, seed 1)"]]
    rows = [("UNI", m.loc["UNI mean", "basal_AUC"], m.loc["UNI mean", "OS_cindex"], C_UNI),
            ("Tissue (U-Net)", m.loc["tissue", "basal_AUC"], m.loc["tissue", "OS_cindex"], C_SEG),
            ("TILs", m.loc["TILs", "basal_AUC"], m.loc["TILs", "OS_cindex"], C_SEG),
            ("Cell graph (GNN)", g["basal AUC"].mean(), g["OS C-index"].mean(), C_GNN),
            ("Nuclear shape", m.loc["tumour nuclei", "basal_AUC"], m.loc["tumour nuclei", "OS_cindex"], C_NUC)]
    y = np.arange(len(rows))[::-1]
    for (name, auc, ci, c), yy in zip(rows, y):
        ax.plot([0.5, auc], [yy + 0.14] * 2, color=c, lw=2, solid_capstyle="round")
        ax.plot(auc, yy + 0.14, "o", ms=8, color=c, mec="white", mew=1.5)
        ax.text(auc + 0.008, yy + 0.14, f"{auc:.2f}", va="center", fontsize=7.5, color=TXT)
        ax.plot([0.5, ci], [yy - 0.14] * 2, color=c, lw=2, alpha=0.45, solid_capstyle="round")
        ax.plot(ci, yy - 0.14, "s", ms=7, color="white", mec=c, mew=1.8)
        ax.text(max(ci, 0.5) + 0.008, yy - 0.14, f"{ci:.2f}", va="center", fontsize=7.5, color=TXT2)
    ax.axvline(0.5, color="#9e9e9e", lw=1, ls="--")
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=8.3, color=TXT)
    ax.set_xlim(0.44, 0.8); ax.set_xlabel("held-out performance (0.5 = chance)")
    ax.plot([], [], "o", color="#7f7f7f", label="Subtype: basal AUC"); ax.plot([], [], "s", color="white", mec="#7f7f7f", mew=1.8, label="Survival: C-index")
    ax.legend(fontsize=7.5, loc="lower right", frameon=False)
    clean(ax)
    title(ax, "Different layers answer different questions")
    takeaway(ax, "UNI captures molecular subtype; tissue segmentation captures prognosis.")


def two_axes(ax):
    d = pd.read_csv(R / "continuum/roi_positions.csv").dropna(subset=["os_months"])
    from scipy.stats import spearmanr
    b, nb = d[d.group == "Basal"], d[d.group.isin(["Her2", "Normal", "Luminal"])]
    ax.scatter(b.basal_axis_UNI, b.PC1_readable, s=16, color=C_BASAL, alpha=0.55, lw=0, label=f"basal-like (n={len(b)})")
    ax.scatter(nb.basal_axis_UNI, nb.PC1_readable, s=28, color=C_OTHER, edgecolor="white", lw=0.8, label=f"non-basal (n={len(nb)})")
    dd = d[d.os_event == 1]
    ax.scatter(dd.basal_axis_UNI, dd.PC1_readable, marker="x", s=22, color=TXT, lw=1, label="died")
    ax.set_xlabel("subtype axis: UNI basal score  →")
    ax.set_ylabel("prognosis axis: immune / TIL  →")
    r = spearmanr(d.basal_axis_UNI, d.PC1_readable)[0]
    ax.legend(fontsize=7, loc="upper left", handletextpad=0.2, framealpha=0.9, edgecolor="none")
    clean(ax, None)
    title(ax, "Subtype and prognosis: two continua")
    takeaway(ax, f"Weakly related axes (ρ = {r:+.2f}); deaths sit low on the immune axis,\n"
                 "not at one end of the subtype axis. No discrete clusters (silhouette ≤ 0.12).")


def km(ax):
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test
    f = pd.read_csv(R / "roi_features.csv"); f = f[f.source == "unet"].dropna(subset=["sTIL_density", "os_months"])
    hi = f.sTIL_density > f.sTIL_density.median()
    for m, lab, c in [(hi, "high stromal TILs", C_OTHER), (~hi, "low stromal TILs", C_BASAL)]:
        k = KaplanMeierFitter().fit(f.os_months[m], f.os_event[m])
        ax.step(k.survival_function_.index, k.survival_function_.iloc[:, 0], where="post", color=c, lw=2)
        yv = float(k.survival_function_.loc[:60].iloc[-1, 0])
        ax.text(62 if c == C_OTHER else 18, yv + 0.035 if c == C_OTHER else 0.555, f"{lab}: {int(f.os_event[m].sum())} deaths / {m.sum()}",
                fontsize=7.5, color=TXT, va="bottom" if c == C_OTHER else "top")
    p = logrank_test(f.os_months[hi], f.os_months[~hi], f.os_event[hi], f.os_event[~hi]).p_value
    cox = pd.read_csv(R / "biomarker_cox.csv")
    h = cox[(cox.feature == "sTIL_density") & (cox.adjusted == "stage+age")].iloc[0]
    ax.set_ylim(0.35, 1.03); ax.set_xlabel("months"); ax.set_ylabel("overall survival")
    clean(ax, "y")
    title(ax, "Stromal TILs predict survival")
    takeaway(ax, f"HR {h['HR per SD']:.2f} per SD (95% CI {h['95% CI']}), stage + age adjusted;\n"
                 f"log-rank p = {p:.3f}. Reproduces the known TNBC biomarker.")


def immune_profile(ax):
    P = pd.read_csv(R / "immune_penetration/distance_profiles.csv")
    b = pd.read_csv(R / "immune_penetration/basal_positions.csv")
    P = P[(P.masks == "unet") & (P.lymph_def == "B") & P.stem.isin(b.stem)]
    cols = [c for c in P.columns if c.startswith("d")]
    x = np.array([float(c[1:]) for c in cols])
    V = np.log10(P[cols].astype(float).values + 25)
    q25, q50, q75 = np.nanpercentile(V, [25, 50, 75], axis=0)
    ax.axvspan(x.min() - 12, 0, color="#f4723012")
    ax.fill_between(x, q25, q75, color=C_SEG, alpha=0.18, lw=0)
    ax.plot(x, q50, color=C_SEG, lw=2.2)
    ax.axvline(0, color=TXT2, lw=1)
    ax.text(-100, 3.95, "inside tumour", ha="center", fontsize=8, color=TXT2)
    ax.text(150, 3.95, "stroma", ha="center", fontsize=8, color=TXT2)
    ax.set_ylim(1.6, 4.1)
    ax.set_yticks([2, 3, 4]); ax.set_yticklabels(["100", "1,000", "10,000"])
    ax.set_xlabel("distance to tumour edge (µm)"); ax.set_ylabel("lymphocytes per mm²")
    clean(ax, "y")
    med = b.penetration.median()
    title(ax, "Basal TNBC: immune cells stay in stroma")
    takeaway(ax, f"{2 ** -med:.0f}× lower density inside tumour (median of {len(b)} ROIs; band = IQR). A continuum,\n"
                 "not inflamed / excluded / desert groups; amount, not penetration, tracks survival.")


def spatial_check(ax):
    c = pd.read_csv(R / "embedding_spaces/check_results.csv").set_index("space")
    rows = [("No graph: nuclei averaged", c.loc["bag of nuclei (no stain)", "mean R2 spatial"], "#bdbdbd"),
            ("Untrained GNN", c.loc["GNN untrained (no stain)", "mean R2 spatial"], "#bdbdbd"),
            ("GNN on shuffled cell positions", c.loc["GNN on shuffled graphs (no stain)", "mean R2 spatial"], "#bdbdbd"),
            ("Trained GNN (2 seeds)", c.loc[["GNN (no stain, seed 0)", "GNN (no stain, seed 1)"], "mean R2 spatial"].mean(), C_GNN)]
    y = np.arange(len(rows))[::-1]
    for (n, v, col), yy in zip(rows, y):
        ax.barh(yy, v, height=0.56, color=col)
        ax.text(v + 0.003, yy, f"{v:.3f}", va="center", fontsize=7.5, color=TXT)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=8, color=TXT)
    ax.set_xlim(0.55, 0.66); ax.set_xlabel("R² for cell-arrangement measures (held out by site)")
    clean(ax)
    s0, s1 = c.loc["GNN (all features)", "site pseudo-F"], c.loc["GNN (no stain, seed 0)", "site pseudo-F"]
    title(ax, "Spatial structure adds a little")
    takeaway(ax, "Gain over composition is small but reproducible (tumour–lymphocyte mixing).\n"
                 f"Nuclear stain colour was a hospital batch effect: removing it cut site separation {100 * (1 - s1 / s0):.0f}%.", y=1.0)


def he_example(ax, bcss):
    from bcss_pipeline import COLORS, F, TUM, INF, STR, load_rgb, pairs
    s = [p for p in (R / "masks/unet").glob("TCGA-D8-A27H*.png")][0].stem
    mask = np.asarray(Image.open(R / "masks/unet" / f"{s}.png"))
    w = 700; best, bxy = -1, (0, 0)
    for y0 in range(0, mask.shape[0] - w, 50):
        for x0 in range(0, mask.shape[1] - w, 50):
            win = mask[y0:y0 + w, x0:x0 + w]
            if (win < 7).mean() < 0.97:
                continue
            sc = (win == TUM).mean() * (win == INF).mean() * (win == STR).mean()
            if sc > best:
                best, bxy = sc, (y0, x0)
    y0, x0 = bxy
    rgb = load_rgb({ip.stem: ip for ip, _ in pairs(bcss)}[s])[y0:y0 + w, x0:x0 + w]
    N = pd.read_parquet(R / "immune_penetration/nuclei_types_AB.parquet", filters=[("stem", "==", s)])
    L = N[(N.typeB == 2) & (N.x / F >= x0) & (N.x / F < x0 + w) & (N.y / F >= y0) & (N.y / F < y0 + w)]
    ax.imshow(rgb)
    ax.contour((mask[y0:y0 + w, x0:x0 + w] == TUM).astype(float), levels=[0.5], colors="#ffd400", linewidths=1.2)
    ax.scatter(L.x / F - x0, L.y / F - y0, s=4, facecolor="none", edgecolor="#00e5ff", lw=0.5)
    ax.plot([w - 230, w - 30], [w - 30, w - 30], color="white", lw=3)
    ax.text(w - 130, w - 45, "100 µm", color="white", ha="center", fontsize=8, weight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="#00000066", ec="none"))
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)
    title(ax, "Example: immune-excluded tumour")
    takeaway(ax, "Yellow = U-Net tumour boundary; cyan = lymphocytes.\nLymphocytes pile up in stroma, sparse inside tumour.")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bcss", default=""); args = ap.parse_args()
    fig = plt.figure(figsize=(17, 11.2), facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.7, wspace=0.45, left=0.075, right=0.98, top=0.82, bottom=0.07)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]),
            fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])]
    pipeline(axes[0]); title(axes[0], "Multi-layer H&E pipeline")
    takeaway(axes[0], "Four layers computed on the same tissue regions.")
    layer_dots(axes[1]); km(axes[2]); two_axes(axes[3]); immune_profile(axes[4])
    if args.bcss:
        he_example(axes[5], args.bcss)
    else:
        spatial_check(axes[5])
    for ax, l in zip(axes, "ABCDEF"):
        panel_label(ax, l)
    fig.text(0.015, 0.955, "What drives triple-negative breast cancer subtype and survival on H&E?", fontsize=17, weight="bold", color=TXT)
    fig.text(0.015, 0.925, "BCSS / TCGA, 151 patients from 21 sites  ·  UNI foundation model + U-Net tissue segmentation + StarDist nuclei + self-supervised cell-graph network",
             fontsize=10, color=TXT2)
    fig.text(0.015, 0.012, "Caveats: 26 non-basal cases and 23 deaths (10 among basal) — survival results exploratory; one region per patient; "
             "lymphocytes typed by a weakly supervised H&E classifier with QC.", fontsize=7.5, color=TXT2)
    out = Path("figures/portfolio_bcss_summary")
    fig.savefig(out.with_suffix(".png"), dpi=200); fig.savefig(out.with_suffix(".pdf"))
    print("wrote", out.with_suffix(".png"))


if __name__ == "__main__":
    main()
