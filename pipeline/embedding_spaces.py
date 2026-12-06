"""Three embedding spaces on the BCSS / TCGA TNBC ROIs: UNI, a tissue-aware nuclei GNN, and UNI + GNN.

Question: does spatial tissue information (which nuclei sit next to which, in which compartment)
reveal morphology patterns beyond UNI, and do PAM50 subtypes occupy different or overlapping regions?

Steps
  graphs   one cell graph per ROI: nodes = StarDist nuclei inside the ROI; node features = nuclear
           morphology + nucleus type (tumour/stromal/lymphocyte) + the tissue compartment it sits in
           (U-Net mask by default); edges = Delaunay triangulation, edges longer than 30 um dropped.
  gnn      2-layer GraphSAGE trained WITHOUT labels (Deep Graph Infomax with local summaries:
           each node must be told apart from feature-shuffled nodes, given the summary of its
           ~200 um neighbourhood). Per ROI: mean node embedding overall and within tumour /
           stroma / inflammatory compartments -> one tissue-aware vector per patient.
           An untrained (random-weight) copy is embedded too, as a check that training adds anything.
  compare  each branch: standardise -> PCA (32) -> L2 normalise; combined = both normalised branches
           concatenated with weight 1/sqrt(2) each. Then k-medoids for k = 2..8 with bootstrap and
           seed stability, UMAPs coloured by cluster / PAM50 / tissue features / TCGA site, axis
           and cluster gradients, cross-space agreement, and image panels around each medoid.

    python pipeline/embedding_spaces.py graphs
    python pipeline/embedding_spaces.py gnn
    python pipeline/embedding_spaces.py compare --bcss /path/to/BCSS   # --bcss only for image panels
    python pipeline/embedding_spaces.py gnn --drop-stain --tag nostain_s0            # controls for `check`
    python pipeline/embedding_spaces.py gnn --drop-stain --seed 1 --tag nostain_s1
    python pipeline/embedding_spaces.py gnn --drop-stain --shuffle-positions --tag nostain_shuffled
    python pipeline/embedding_spaces.py check
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

warnings.filterwarnings("ignore")
Image.MAX_IMAGE_PIXELS = None

from bcss_pipeline import (BCSS_MPP, COLORS, COMP, F, FIG, INF, LABELS, NUCMORPH_F, OUT, STR, TIL_F,  # noqa: E402
                           TISSUE_F, TUM, cv_splits, load_rgb, pairs, separation)

ES, EF = OUT / "embedding_spaces", FIG / "embedding_spaces"
GRAPHS = ES / "graphs"
MORPH = ["diameter_um", "aspect", "circularity", "solidity", "h_mean", "h_std", "e_mean", "darkness"]
STAIN = ["h_mean", "h_std", "e_mean", "darkness"]              # colour features, prone to site/stain batch
PAM_COL = {"Basal": "#cb181d", "Her2": "#6a51a3", "Normal": "#41ab5d", "Luminal": "#2171b5", "no PAM50": "#d9d9d9"}
SPACES = ["UNI", "GNN", "UNI+GNN"]


# ---------------------------------------------------------------- graphs

def build_graphs(args):
    from scipy.spatial import Delaunay
    GRAPHS.mkdir(parents=True, exist_ok=True)
    typed = pd.read_parquet(OUT / "nuclei_typed.parquet")
    by = dict(tuple(typed.groupby("stem", sort=False)))
    stats = []
    max_px = args.max_edge_um / BCSS_MPP
    for s, t in by.items():
        n = pd.read_parquet(OUT / "nuclei" / f"{s}.parquet")
        assert len(n) == len(t) and np.allclose(n.x.values, t.x.values), s
        mask = np.asarray(Image.open(OUT / "masks" / args.source / f"{s}.png"))
        yy = (n.y.values / F).astype(int).clip(0, mask.shape[0] - 1)
        xx = (n.x.values / F).astype(int).clip(0, mask.shape[1] - 1)
        comp = mask[yy, xx]
        keep = comp < 7                                   # inside the ROI only (254/255 = outside)
        n, comp, ntype = n[keep].reset_index(drop=True), comp[keep], t.nuc_type.values[keep]
        P = n[["x", "y"]].values
        tri = Delaunay(P)
        e = np.concatenate([tri.simplices[:, [0, 1]], tri.simplices[:, [1, 2]], tri.simplices[:, [0, 2]]])
        e = np.unique(np.sort(e, 1), axis=0)
        e = e[np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1) <= max_px]
        np.savez_compressed(GRAPHS / f"{s}.npz", morph=n[MORPH].values.astype(np.float32), xy=P.astype(np.float32),
                            ntype=ntype.astype(np.int8), comp=comp.astype(np.int8), edges=e.astype(np.int32))
        stats.append({"stem": s, "nodes": len(P), "edges": len(e), "mean_degree": 2 * len(e) / max(len(P), 1)})
    S = pd.DataFrame(stats)
    S.to_csv(ES / "graph_stats.csv", index=False)
    print(S.describe().round(1).to_string())


# ---------------------------------------------------------------- GNN (Deep Graph Infomax, local summaries)

def node_features(z, mu, sd, keep):
    x = ((z["morph"] - mu) / sd)[:, keep]
    return np.concatenate([x, np.eye(3, dtype=np.float32)[z["ntype"]], np.eye(7, dtype=np.float32)[z["comp"]]], 1)


def load_graph(path, mu, sd, keep, shuffle_seed=None):
    """shuffle_seed: permute which nucleus sits at which graph position (composition kept, arrangement destroyed)."""
    import torch
    z = np.load(path)
    x = node_features(z, mu, sd, keep)
    comp = z["comp"]
    if shuffle_seed is not None:
        perm = np.random.default_rng(shuffle_seed).permutation(len(x))
        x, comp = x[perm], comp[perm]
    e = z["edges"]
    n = len(x)
    ij = np.concatenate([e, e[:, ::-1]]).T
    deg = np.bincount(ij[0], minlength=n).astype(np.float32)
    w = 1.0 / np.maximum(deg[ij[0]], 1)
    A = torch.sparse_coo_tensor(torch.from_numpy(ij.astype(np.int64)), torch.from_numpy(w), (n, n)).coalesce()
    return torch.from_numpy(x.astype(np.float32)), A, z["xy"], comp


def make_model(d_in, d_h):
    import torch
    import torch.nn as nn

    class SAGE(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1, self.l2 = nn.Linear(2 * d_in, d_h), nn.Linear(2 * d_h, d_h)
            self.a1, self.a2 = nn.PReLU(d_h), nn.PReLU(d_h)

        def forward(self, x, A):
            h = self.a1(self.l1(torch.cat([x, torch.sparse.mm(A, x)], 1)))
            return self.a2(self.l2(torch.cat([h, torch.sparse.mm(A, h)], 1)))

    class DGI(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = SAGE()
            self.W = nn.Bilinear(d_h, d_h, 1)

    return DGI()


def gnn(args):
    import torch
    import torch.nn.functional as Fn
    from scipy.spatial import cKDTree
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    files = sorted(GRAPHS.glob("*.npz"))
    M = np.concatenate([np.load(f)["morph"] for f in files])
    mu, sd = M.mean(0), M.std(0) + 1e-6
    keep = np.array([m not in STAIN for m in MORPH]) if args.drop_stain else np.ones(len(MORPH), bool)
    G = [load_graph(f, mu, sd, keep, shuffle_seed=(k if args.shuffle_positions else None)) for k, f in enumerate(files)]
    trees = [cKDTree(g[2]) for g in G]
    d_in = G[0][0].shape[1]
    model = make_model(d_in, args.dim)
    untrained = make_model(d_in, args.dim); untrained.load_state_dict(model.state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    r_px = args.summary_um / BCSS_MPP
    log = []
    for ep in range(args.epochs):
        tot = 0.0
        for gi in rng.permutation(len(G)):
            x, A, xy, _ = G[gi]
            h = model.enc(x, A)
            hc = model.enc(x[torch.randperm(len(x))], A)          # corruption: shuffle features, keep graph
            loss = 0.0
            for c in rng.choice(len(x), min(args.crops, len(x)), replace=False):
                idx = torch.as_tensor(trees[gi].query_ball_point(xy[c], r_px))
                if len(idx) < 5:
                    continue
                s = torch.sigmoid(h[idx].mean(0, keepdim=True)).expand(len(idx), -1)
                lp, ln = model.W(h[idx], s), model.W(hc[idx], s)
                loss = loss + Fn.binary_cross_entropy_with_logits(lp, torch.ones_like(lp)) + \
                    Fn.binary_cross_entropy_with_logits(ln, torch.zeros_like(ln))
            if not torch.is_tensor(loss):
                continue
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        log.append(tot / len(G))
        print(f"epoch {ep + 1}/{args.epochs}  DGI loss {log[-1]:.4f}", flush=True)

    rows = {}
    with torch.no_grad():
        for tag, net in [("GNN", model), ("GNN_untrained", untrained)]:
            vecs = []
            for f, (x, A, _, comp) in zip(files, G):
                h = net.enc(x, A).numpy()
                parts = [h.mean(0)] + [h[comp == c].mean(0) if (comp == c).sum() >= 5 else h.mean(0) for c in (TUM, STR, INF)]
                vecs.append(np.concatenate(parts))
            rows[tag] = np.stack(vecs)
    tag = f"_{args.tag}" if args.tag else ""
    np.savez_compressed(ES / f"gnn_embeddings{tag}.npz", stem=np.array([f.stem for f in files]), GNN=rows["GNN"],
                        GNN_untrained=rows["GNN_untrained"], loss=np.array(log))
    torch.save(model.state_dict(), ES / f"gnn_dgi{tag}.pt")
    print(f"wrote {ES}/gnn_embeddings{tag}.npz  ({rows['GNN'].shape})")


# ---------------------------------------------------------------- compare

def prep(X, n_pc=32, seed=0):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    Z = StandardScaler().fit_transform(X)
    Z = PCA(min(n_pc, Z.shape[0] - 1, Z.shape[1]), random_state=seed).fit_transform(Z)
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)


def kmedoids(D, k, seed=0, restarts=10, iters=50):
    """Alternating k-medoids on a precomputed distance matrix, best of several k-means++ starts."""
    rng = np.random.default_rng(seed)
    best = (np.inf, None, None)
    n = len(D)
    for _ in range(restarts):
        med = [rng.integers(n)]
        for _ in range(1, k):
            d2 = D[:, med].min(1) ** 2
            med.append(rng.choice(n, p=d2 / d2.sum()))
        med = np.array(med)
        for _ in range(iters):
            lab = D[:, med].argmin(1)
            new = med.copy()
            for c in range(k):
                m = np.where(lab == c)[0]
                if len(m):
                    new[c] = m[D[np.ix_(m, m)].sum(1).argmin()]
            if np.array_equal(np.sort(new), np.sort(med)):
                break
            med = new
        lab = D[:, med].argmin(1)
        cost = D[np.arange(n), med[lab]].sum()
        if cost < best[0]:
            best = (cost, lab, med)
    return best[1], best[2]


def cluster_scan(Z, ks, n_boot, seeds):
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    D = np.linalg.norm(Z[:, None] - Z[None], axis=2)
    rows, labs = [], {}
    for k in ks:
        lab, med = kmedoids(D, k, seed=0)
        labs[k] = (lab, med)
        seed_ari = [adjusted_rand_score(lab, kmedoids(D, k, seed=s)[0]) for s in seeds]
        rng = np.random.default_rng(k)
        boot = []
        for b in range(n_boot):
            i = np.sort(rng.choice(len(Z), int(0.8 * len(Z)), replace=False))
            lb, _ = kmedoids(D[np.ix_(i, i)], k, seed=b, restarts=3)
            boot.append(adjusted_rand_score(lab[i], lb))
        sizes = np.bincount(lab, minlength=k)
        rows.append({"k": k, "silhouette": silhouette_score(D, lab, metric="precomputed"),
                     "seed ARI": np.mean(seed_ari), "bootstrap ARI": np.mean(boot), "bootstrap ARI sd": np.std(boot),
                     "smallest cluster": int(sizes.min())})
    T = pd.DataFrame(rows)
    ok = T[T["smallest cluster"] >= 5]
    ok = ok if len(ok) else T
    k_best = int(ok.loc[(ok["bootstrap ARI"] * ok.silhouette.clip(lower=0)).idxmax(), "k"])
    return T, labs, k_best, D


def association(lab, cat):
    """Permutation chi-square p and Cramer's V between clusters and a categorical variable."""
    from scipy.stats import chi2_contingency
    m = pd.notna(cat) & (cat != "no PAM50")
    tab = pd.crosstab(lab[m], cat[m])
    chi = chi2_contingency(tab)[0]
    rng = np.random.default_rng(0)
    null = [chi2_contingency(pd.crosstab(lab[m], rng.permutation(cat[m])))[0] for _ in range(1000)]
    v = np.sqrt(chi / (tab.values.sum() * (min(tab.shape) - 1)))
    return v, (np.sum(np.array(null) >= chi) + 1) / 1001


def oof_score(Z, y, groups, repeats=10):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    aucs = []
    for r in range(repeats):
        P = np.zeros(len(y))
        for tr, te in cv_splits(y, groups, 5, r):
            P[te] = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(Z[tr], y[tr]).decision_function(Z[te])
        aucs.append(roc_auc_score(y, P))
    return np.mean(aucs), np.std(aucs)


def oof_r2(Z, v, groups):
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold
    P = np.zeros(len(v))
    for tr, te in GroupKFold(5).split(Z, v, groups):
        P[te] = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(Z[tr], v[tr]).predict(Z[te])
    return 1 - np.sum((v - P) ** 2) / np.sum((v - v.mean()) ** 2)


def linear_cka(A, B):
    A, B = A - A.mean(0), B - B.mean(0)
    return np.linalg.norm(A.T @ B) ** 2 / (np.linalg.norm(A.T @ A) * np.linalg.norm(B.T @ B))


def knn_overlap(A, B, k=10):
    def nn(Z):
        D = np.linalg.norm(Z[:, None] - Z[None], axis=2); np.fill_diagonal(D, np.inf)
        return np.argsort(D, 1)[:, :k]
    a, b = nn(A), nn(B)
    return np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(A))])


def compare(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr, kruskal
    from sklearn.metrics import adjusted_rand_score
    from umap.umap_ import UMAP
    from tissue_seg import institution
    EF.mkdir(parents=True, exist_ok=True)

    g = np.load(ES / "gnn_embeddings.npz")
    stems = list(g["stem"])
    uni_tab = np.load(OUT / "uni_pooled.npy", allow_pickle=True).item()[args.source]
    stems = [s for s in stems if s in uni_tab]
    gi = {s: i for i, s in enumerate(g["stem"])}
    df = pd.read_csv(OUT / "roi_features.csv")
    df = df[df.source == args.source].set_index("stem").loc[stems].reset_index()
    inst = df.stem.map(institution).values
    pam = df.pam50.replace({"LumA": "Luminal", "LumB": "Luminal"}).fillna("no PAM50").values
    # matched UNI: same compartment pooling as the GNN (all, tumour, stroma, inflammatory)
    X_uni = np.stack([np.concatenate([uni_tab[s][k] for k in ("all", "tumor", "stroma", "inflammatory")]) for s in stems])
    X_gnn = g["GNN"][[gi[s] for s in stems]]
    X_rnd = g["GNN_untrained"][[gi[s] for s in stems]]
    Zu, Zg, Zr = prep(X_uni), prep(X_gnn), prep(X_rnd)
    spaces = {"UNI": Zu, "GNN": Zg, "UNI+GNN": np.concatenate([Zu, Zg], 1) / np.sqrt(2)}
    feats = {"frac_inflammatory": "inflammation (fraction)", "sTIL_density": "stromal TILs", "frac_stroma": "stroma",
             "frac_necrosis": "necrosis", "tumor_nuc_diam": "tumour nuclear size", "tumor_nuc_diam_cv": "nuclear size variability"}
    readable = [c for c in TISSUE_F + TIL_F + NUCMORPH_F if c in df and df[c].notna().mean() > 0.5]

    ks = list(range(2, 9))
    scan, assign, best, Ds = {}, {}, {}, {}
    for name, Z in spaces.items():
        T, labs, kb, D = cluster_scan(Z, ks, args.boot, range(1, 6))
        T.insert(0, "space", name)
        scan[name], assign[name], best[name], Ds[name] = T, labs, kb, D
        print(f"{name}: chosen k = {kb}\n{T.round(3).to_string(index=False)}", flush=True)
    SCAN = pd.concat(scan.values())
    SCAN.to_csv(ES / "cluster_scan.csv", index=False)

    # per-space summaries
    yb_mask = pam != "no PAM50"
    yb = (pam[yb_mask] == "Basal").astype(int)
    rows, assoc_rows, prof = [], [], []
    for name, Z in list(spaces.items()) + [("GNN untrained (check)", Zr)]:
        f_s, p_s = separation(Z, inst, cosine=False)
        f_p, p_p = separation(Z[yb_mask], pam[yb_mask], cosine=False)
        auc, auc_sd = oof_score(Z[yb_mask], yb, inst[yb_mask])
        r2 = {f"R2 {c}": oof_r2(Z, np.log1p(df[c].fillna(df[c].median()).clip(lower=0).values) if "density" in c else
                                df[c].fillna(df[c].median()).values, inst) for c in feats}
        rows.append({"space": name, "site pseudo-F": f_s, "site p": p_s, "PAM50 pseudo-F": f_p, "PAM50 p": p_p,
                     "basal AUC (OOF, by site)": f"{auc:.3f} ± {auc_sd:.3f}", **r2})
    for name in SPACES:
        lab = assign[name][best[name]][0]
        v_p, p_p = association(lab, pam)
        v_i, p_i = association(lab, inst)
        assoc_rows.append({"space": name, "k": best[name], "PAM50 Cramer V": v_p, "PAM50 p": p_p,
                           "site Cramer V": v_i, "site p": p_i})
        for c in range(best[name]):
            m = lab == c
            r = {"space": name, "cluster": c + 1, "n": int(m.sum()),
                 "basal %": 100 * np.mean(pam[m & yb_mask] == "Basal") if (m & yb_mask).any() else np.nan,
                 "non-basal n": int(np.sum(m & yb_mask & (pam != "Basal"))),
                 "top site %": 100 * pd.Series(inst[m]).value_counts(normalize=True).iloc[0]}
            for f in feats:
                r[feats[f]] = df.loc[m, f].median()
            prof.append(r)
    SUM, ASSOC, PROF = pd.DataFrame(rows), pd.DataFrame(assoc_rows), pd.DataFrame(prof)
    SUM.to_csv(ES / "space_summary.csv", index=False); ASSOC.to_csv(ES / "cluster_associations.csv", index=False)
    PROF.to_csv(ES / "cluster_profiles.csv", index=False)

    # cross-space agreement
    agree = []
    for a, b in [("UNI", "GNN"), ("UNI", "UNI+GNN"), ("GNN", "UNI+GNN")]:
        agree.append({"pair": f"{a} vs {b}", "linear CKA": linear_cka(spaces[a], spaces[b]),
                      "10-NN overlap": knn_overlap(spaces[a], spaces[b]),
                      "cluster ARI (each at its chosen k)": adjusted_rand_score(assign[a][best[a]][0], assign[b][best[b]][0]),
                      "cluster ARI (both k=4)": adjusted_rand_score(assign[a][4][0], assign[b][4][0])})
    agree.append({"pair": "GNN vs GNN untrained", "linear CKA": linear_cka(Zg, Zr), "10-NN overlap": knn_overlap(Zg, Zr),
                  "cluster ARI (each at its chosen k)": np.nan, "cluster ARI (both k=4)": np.nan})
    AG = pd.DataFrame(agree)
    AG.to_csv(ES / "cross_space_agreement.csv", index=False)

    # gradients: Spearman of the first two PCs of each space with readable features
    grad = []
    from sklearn.decomposition import PCA
    for name, Z in spaces.items():
        P = PCA(2, random_state=0).fit_transform(Z)
        for j in range(2):
            for c in readable:
                ok = df[c].notna().values
                r, p = spearmanr(P[ok, j], df.loc[ok, c])
                grad.append({"space": name, "axis": f"PC{j + 1}", "feature": c, "rho": r, "p": p})
    GR = pd.DataFrame(grad)
    GR.to_csv(ES / "axis_gradients.csv", index=False)

    # UMAP stability across seeds is visual; clustering is done in the prepared space, not on UMAP
    U = {name: UMAP(n_neighbors=15, min_dist=0.3, random_state=args.seed).fit_transform(Z) for name, Z in spaces.items()}
    cols = ["cluster", "PAM50", "TCGA site"] + list(feats)
    fig, ax = plt.subplots(3, len(cols), figsize=(3.3 * len(cols), 10))
    insts = sorted(set(inst)); cmap_i = plt.get_cmap("tab20", len(insts))
    for r, name in enumerate(SPACES):
        E = U[name]
        lab, med = assign[name][best[name]]
        for c, what in enumerate(cols):
            a = ax[r, c]
            if what == "cluster":
                cm = plt.get_cmap("tab10")
                a.scatter(E[:, 0], E[:, 1], c=[cm(l) for l in lab], s=14)
                a.scatter(E[med, 0], E[med, 1], c=[cm(l) for l in range(len(med))], s=140, marker="*", edgecolor="k", lw=0.8)
                for l, mi in enumerate(med):
                    a.text(E[mi, 0], E[mi, 1], f" {l + 1}", fontsize=9, weight="bold")
                a.set_title(f"k-medoids, k = {best[name]} (stars = medoids)", fontsize=8)
            elif what == "PAM50":
                for p_ in ["no PAM50", "Basal", "Her2", "Normal", "Luminal"]:
                    m = pam == p_
                    a.scatter(E[m, 0], E[m, 1], color=PAM_COL[p_], s=10 if p_ in ("Basal", "no PAM50") else 34,
                              edgecolor="k" if p_ not in ("Basal", "no PAM50") else "none", lw=0.4, label=f"{p_} ({m.sum()})",
                              zorder=1 if p_ in ("Basal", "no PAM50") else 3)
                a.set_title("PAM50", fontsize=8)
                if r == 0:
                    a.legend(fontsize=6, loc="best")
            elif what == "TCGA site":
                a.scatter(E[:, 0], E[:, 1], c=[cmap_i(insts.index(i)) for i in inst], s=12)
                a.set_title("TCGA site", fontsize=8)
            else:
                v = df[what].values.astype(float)
                v = np.log1p(np.clip(v, 0, None)) if "density" in what else v
                lo, hi = np.nanpercentile(v, [5, 95])
                a.scatter(E[:, 0], E[:, 1], c=np.clip(v, lo, hi), cmap="viridis", s=12)
                a.set_title(feats[what] + (" (log)" if "density" in what else ""), fontsize=8)
            a.set_xticks([]); a.set_yticks([])
        ax[r, 0].set_ylabel(name, fontsize=12, weight="bold")
    fig.suptitle(f"UMAPs of {len(stems)} ROIs (one per patient); clustering done in the prepared space, not on the UMAP", fontsize=10)
    fig.tight_layout(); fig.savefig(EF / "umaps.png", dpi=130); plt.close(fig)

    # UMAP seed check (combined space)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    for a, sd in zip(ax, [args.seed, args.seed + 1, args.seed + 2]):
        E = UMAP(n_neighbors=15, min_dist=0.3, random_state=sd).fit_transform(spaces["UNI+GNN"])
        a.scatter(E[:, 0], E[:, 1], c=[plt.get_cmap("tab10")(l) for l in assign["UNI+GNN"][best["UNI+GNN"]][0]], s=12)
        a.set_title(f"UNI+GNN UMAP, seed {sd}", fontsize=9); a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(EF / "umap_seed_check.png", dpi=120); plt.close(fig)

    # stability plot
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for name in SPACES:
        T = scan[name]
        ax[0].errorbar(T.k, T["bootstrap ARI"], T["bootstrap ARI sd"], marker="o", capsize=3, label=name)
        ax[1].plot(T.k, T.silhouette, marker="o", label=name)
    ax[0].set_title("cluster stability (80% subsamples, ARI vs full data)", fontsize=9); ax[0].set_xlabel("k")
    ax[1].set_title("silhouette", fontsize=9); ax[1].set_xlabel("k"); ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(EF / "cluster_stability.png", dpi=130); plt.close(fig)

    # cluster profiles heatmap
    fig, ax = plt.subplots(1, 3, figsize=(17, 3.8))
    for a, name in zip(ax, SPACES):
        P_ = PROF[PROF.space == name].set_index("cluster")
        cols_ = list(feats.values())
        Mz = (P_[cols_] - df[list(feats)].median().values) / df[list(feats)].std().values
        im = a.imshow(Mz.values, cmap="RdBu_r", vmin=-1.2, vmax=1.2, aspect="auto")
        for i in range(Mz.shape[0]):
            for j in range(Mz.shape[1]):
                a.text(j, i, f"{Mz.values[i, j]:+.1f}", ha="center", va="center", fontsize=7)
        a.set_xticks(range(len(cols_))); a.set_xticklabels(cols_, rotation=30, ha="right", fontsize=7)
        a.set_yticks(range(len(P_))); a.set_yticklabels([f"{c}: n={P_.n[c]}, basal {P_['basal %'][c]:.0f}%" for c in P_.index], fontsize=7)
        a.set_title(f"{name}: cluster medians (SD from cohort median)", fontsize=9)
    fig.tight_layout(); fig.savefig(EF / "cluster_profiles.png", dpi=130); plt.close(fig)

    # medoid image panels
    if args.bcss:
        P_img = {ip.stem: ip for ip, _ in pairs(args.bcss)}
        for name in SPACES:
            lab, med = assign[name][best[name]]
            D = Ds[name]
            k = len(med)
            fig, ax = plt.subplots(k, 4, figsize=(15, 3.6 * k))
            ax = np.atleast_2d(ax)
            for c, mi in enumerate(med):
                inside = np.where(lab == c)[0]
                near = inside[np.argsort(D[mi, inside])][1:3]
                s = stems[mi]
                rgb = load_rgb(P_img[s], mpp=2.0)
                mask = np.asarray(Image.open(OUT / "masks" / args.source / f"{s}.png"))
                col = np.full(mask.shape + (3,), 255, np.uint8); v = mask < 7; col[v] = COLORS[mask[v]]
                ax[c, 0].imshow(rgb); ax[c, 1].imshow(col)
                ax[c, 0].set_title(f"cluster {c + 1} medoid {s[:12]}  PAM50 {pam[mi]}", fontsize=8)
                ax[c, 1].set_title("tissue: red tumour, pink stroma, blue inflam., grey necrosis", fontsize=7)
                for j, ni in enumerate(near):
                    ax[c, 2 + j].imshow(load_rgb(P_img[stems[ni]], mpp=2.0))
                    ax[c, 2 + j].set_title(f"near medoid: {stems[ni][:12]}  {pam[ni]}", fontsize=8)
                for a in ax[c]:
                    a.axis("off")
            fig.tight_layout(); fig.savefig(EF / f"medoids_{name.replace('+', '_')}.png", dpi=90); plt.close(fig)
            print(f"wrote medoid panel for {name}", flush=True)

    top = GR.assign(a=GR.rho.abs()).sort_values("a", ascending=False).groupby(["space", "axis"]).head(3).drop(columns="a")
    md = ["# UNI vs tissue-aware nuclei GNN vs UNI+GNN (BCSS / TCGA TNBC)", "",
          f"{len(stems)} ROIs (one per patient), {args.source} tissue masks. Each space: standardise -> PCA 32 -> L2 normalise; "
          "combined = both concatenated with equal weight. GNN trained without labels (Deep Graph Infomax).",
          "UNI is pooled the same way as the GNN (whole ROI + tumour + stroma + inflammatory) so both see the same regions.", "",
          "## What each space captures", "",
          "Pseudo-F: separation of TCGA sites / PAM50 groups (permutation p). Basal AUC: logistic regression, out-of-fold by site "
          "(labels used only for this evaluation). R2: how well each readable feature is predicted from the space (ridge, out-of-fold by site).", "",
          SUM.to_markdown(index=False, floatfmt=".3g"), "",
          "## Agreement between spaces", "", AG.to_markdown(index=False, floatfmt=".3f"), "",
          "## Cluster scan (k-medoids, k = 2..8)", "",
          "Chosen k per space = highest bootstrap ARI x silhouette with every cluster >= 5 ROIs.", "",
          SCAN.to_markdown(index=False, floatfmt=".3f"), "",
          "## Do clusters follow PAM50 or TCGA site?", "", ASSOC.to_markdown(index=False, floatfmt=".3g"), "",
          "## Cluster profiles (medians)", "", PROF.to_markdown(index=False, floatfmt=".3g"), "",
          "## Gradients: strongest readable correlates of PC1 / PC2 in each space", "", top.to_markdown(index=False, floatfmt=".3g"), ""]
    (ES / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


# ---------------------------------------------------------------- check: spatial structure beyond composition and stain

def spatial_targets(z):
    """Arrangement measures that composition alone cannot give (log2 observed / expected from composition)."""
    t, e = z["ntype"], z["edges"]
    p = np.bincount(t, minlength=3) / len(t)
    a, b = t[e[:, 0]], t[e[:, 1]]
    n = max(len(e), 1)
    tl = np.mean(((a == 0) & (b == 2)) | ((a == 2) & (b == 0))) if len(e) else np.nan
    ll = np.mean((a == 2) & (b == 2)) if len(e) else np.nan
    tt = np.mean((a == 0) & (b == 0)) if len(e) else np.nan
    eps = 1e-4
    lymph = np.where(t == 2)[0]
    touch = np.zeros(len(t), bool)
    m = (a == 0) & (b == 2); touch[e[m, 1]] = True
    m = (a == 2) & (b == 0); touch[e[m, 0]] = True
    return {"tumour-lymphocyte mixing": np.log2((tl + eps) / (2 * p[0] * p[2] + eps)),
            "lymphocyte clustering": np.log2((ll + eps) / (p[2] ** 2 + eps)),
            "tumour cohesion": np.log2((tt + eps) / (p[0] ** 2 + eps)),
            "lymphocytes touching tumour": touch[lymph].mean() if len(lymph) else np.nan}


def os_cindex(Z, t, e, groups, repeats=5):
    from lifelines.utils import concordance_index
    from bcss_pipeline import cox_fit_predict
    out = []
    for r in range(repeats):
        risk = np.zeros(len(t))
        for tr, te in cv_splits(e, groups, 5, r):
            risk[te] = cox_fit_predict(Z[tr], t[tr], e[tr], Z[te], "uni")
        out.append(concordance_index(t, -risk, e))
    return np.mean(out), np.std(out)


def check(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import adjusted_rand_score
    from tissue_seg import institution
    EF.mkdir(parents=True, exist_ok=True)
    files = sorted(GRAPHS.glob("*.npz"))
    stems_all = [f.stem for f in files]
    uni_tab = np.load(OUT / "uni_pooled.npy", allow_pickle=True).item()[args.source]
    stems = [s for s in stems_all if s in uni_tab]
    df = pd.read_csv(OUT / "roi_features.csv")
    df = df[df.source == args.source].set_index("stem").loc[stems].reset_index()
    inst = df.stem.map(institution).values
    pam = df.pam50.replace({"LumA": "Luminal", "LumB": "Luminal"}).fillna("no PAM50").values

    # bag-of-nuclei baselines (no graph): node input features averaged with the same pooling as the GNN
    M = np.concatenate([np.load(f)["morph"] for f in files])
    mu, sd = M.mean(0), M.std(0) + 1e-6
    bags = {"full": [], "nostain": []}
    targets = []
    for s in stems:
        z = np.load(GRAPHS / f"{s}.npz")
        for tag, keep in [("full", np.ones(len(MORPH), bool)), ("nostain", np.array([m not in STAIN for m in MORPH]))]:
            x = node_features(z, mu, sd, keep)
            parts = [x.mean(0)] + [x[z["comp"] == c].mean(0) if (z["comp"] == c).sum() >= 5 else x.mean(0) for c in (TUM, STR, INF)]
            bags[tag].append(np.concatenate(parts))
        targets.append(spatial_targets(z))
    TG = pd.DataFrame(targets)
    TG.insert(0, "stem", stems)
    TG.to_csv(ES / "spatial_targets.csv", index=False)

    def gnn_vec(tag, key="GNN"):
        p = ES / f"gnn_embeddings{tag}.npz"
        if not p.exists():
            return None
        g = np.load(p); gi = {s: i for i, s in enumerate(g["stem"])}
        return g[key][[gi[s] for s in stems]]

    X_uni = np.stack([np.concatenate([uni_tab[s][k] for k in ("all", "tumor", "stroma", "inflammatory")]) for s in stems])
    raw = {"UNI": X_uni,
           "bag of nuclei (all features)": np.stack(bags["full"]),
           "GNN (all features)": gnn_vec(""),
           "GNN untrained (all features)": gnn_vec("", "GNN_untrained"),
           "bag of nuclei (no stain)": np.stack(bags["nostain"]),
           "GNN untrained (no stain)": gnn_vec("_nostain_s0", "GNN_untrained"),
           "GNN (no stain, seed 0)": gnn_vec("_nostain_s0"),
           "GNN (no stain, seed 1)": gnn_vec("_nostain_s1"),
           "GNN on shuffled graphs (no stain)": gnn_vec("_nostain_shuffled")}
    raw = {k: v for k, v in raw.items() if v is not None}
    Z = {k: prep(v) for k, v in raw.items()}

    comp_feats = ["frac_stroma", "frac_necrosis", "sTIL_density", "tumor_nuc_diam"]
    sp_feats = ["tumour-lymphocyte mixing", "lymphocyte clustering", "tumour cohesion", "lymphocytes touching tumour"]
    has = pam != "no PAM50"
    yb = (pam[has] == "Basal").astype(int)
    t = df.os_months.clip(lower=0.1).values; e = df.os_event.values.astype(int)
    rows = []
    for name, ZZ in Z.items():
        f_s, _ = separation(ZZ, inst, cosine=False, n_perm=200)
        f_p, p_p = separation(ZZ[has], pam[has], cosine=False, n_perm=1000)
        auc, auc_sd = oof_score(ZZ[has], yb, inst[has], repeats=5)
        ci, ci_sd = os_cindex(ZZ, t, e, inst)
        r = {"space": name, "site pseudo-F": f_s, "PAM50 p": p_p, "basal AUC": auc, "OS C-index": ci}
        for c in comp_feats:
            v = df[c].fillna(df[c].median()).clip(lower=0).values
            r[f"R2 {c}"] = oof_r2(ZZ, np.log1p(v) if "density" in c else v, inst)
        for c in sp_feats:
            v = TG[c].fillna(TG[c].median()).values
            r[f"R2 {c}"] = oof_r2(ZZ, v, inst)
        rows.append(r)
        print(name, {k: round(v, 3) for k, v in r.items() if k != "space"}, flush=True)
    R = pd.DataFrame(rows)
    R["mean R2 composition"] = R[[f"R2 {c}" for c in comp_feats]].mean(1)
    R["mean R2 spatial"] = R[[f"R2 {c}" for c in sp_feats]].mean(1)
    R.to_csv(ES / "check_results.csv", index=False)

    # seed reproducibility and clustering of the stain-free GNN
    extra = []
    if "GNN (no stain, seed 1)" in Z:
        a, b = Z["GNN (no stain, seed 0)"], Z["GNN (no stain, seed 1)"]
        Da = np.linalg.norm(a[:, None] - a[None], axis=2); Db = np.linalg.norm(b[:, None] - b[None], axis=2)
        extra.append({"comparison": "GNN no-stain seed 0 vs seed 1", "linear CKA": linear_cka(a, b), "10-NN overlap": knn_overlap(a, b),
                      "k=4 cluster ARI": adjusted_rand_score(kmedoids(Da, 4)[0], kmedoids(Db, 4)[0])})
    for x_, y_ in [("GNN (no stain, seed 0)", "bag of nuclei (no stain)"), ("GNN (no stain, seed 0)", "GNN untrained (no stain)"),
                   ("GNN (no stain, seed 0)", "GNN on shuffled graphs (no stain)"), ("GNN (no stain, seed 0)", "UNI"),
                   ("GNN (all features)", "bag of nuclei (all features)")]:
        if x_ in Z and y_ in Z:
            Dx = np.linalg.norm(Z[x_][:, None] - Z[x_][None], axis=2); Dy = np.linalg.norm(Z[y_][:, None] - Z[y_][None], axis=2)
            extra.append({"comparison": f"{x_} vs {y_}", "linear CKA": linear_cka(Z[x_], Z[y_]), "10-NN overlap": knn_overlap(Z[x_], Z[y_]),
                          "k=4 cluster ARI": adjusted_rand_score(kmedoids(Dx, 4)[0], kmedoids(Dy, 4)[0])})
    EX = pd.DataFrame(extra)
    EX.to_csv(ES / "check_agreement.csv", index=False)

    clus = []
    for name in ["GNN (all features)", "GNN (no stain, seed 0)", "bag of nuclei (no stain)", "UNI"]:
        if name not in Z:
            continue
        T, labs, kb, _ = cluster_scan(Z[name], range(2, 9), args.boot, range(1, 4))
        lab = labs[kb][0]
        v_i, p_i = association(lab, inst); v_p, p_p = association(lab, pam)
        clus.append({"space": name, "chosen k": kb, "silhouette": T.set_index("k").silhouette[kb],
                     "bootstrap ARI": T.set_index("k")["bootstrap ARI"][kb], "site Cramer V": v_i, "site p": p_i,
                     "PAM50 Cramer V": v_p, "PAM50 p": p_p})
    CL = pd.DataFrame(clus)
    CL.to_csv(ES / "check_clusters.csv", index=False)

    # figure
    show = ["mean R2 composition", "mean R2 spatial", "basal AUC", "OS C-index", "site pseudo-F"]
    fig, ax = plt.subplots(1, len(show), figsize=(4 * len(show), 0.42 * len(R) + 1.6), sharey=True)
    colors = ["#636363" if "UNI" in n else "#9ecae1" if "bag" in n else "#fdae6b" if "untrained" in n or "shuffled" in n else "#e6550d" for n in R.space]
    for a, m in zip(ax, show):
        a.barh(range(len(R)), R[m], color=colors)
        for i, v in enumerate(R[m]):
            a.text(v, i, f" {v:.2f}", va="center", fontsize=7)
        if m in ("basal AUC", "OS C-index"):
            a.axvline(0.5, color="k", ls="--", lw=0.8)
        a.set_title(m + (" (lower = less batch)" if m == "site pseudo-F" else ""), fontsize=9)
    ax[0].set_yticks(range(len(R))); ax[0].set_yticklabels(R.space, fontsize=8); ax[0].invert_yaxis()
    fig.suptitle("Does the GNN learn spatial structure beyond composition and stain?  grey UNI | blue no graph | orange controls | red trained GNN", fontsize=9)
    fig.tight_layout(); fig.savefig(EF / "spatial_check.png", dpi=130); plt.close(fig)

    md = ["# Check: does the GNN learn spatial structure beyond composition and stain?", "",
          "Controls (same pooling: whole ROI + tumour + stroma + inflammatory nodes, same PCA-32 + L2 preparation):",
          "* **bag of nuclei**: the GNN's input features averaged, no graph at all = pure composition + morphology.",
          "* **untrained GNN**: same architecture, random weights.",
          "* **GNN on shuffled graphs**: nuclei randomly reassigned to graph positions within each ROI before training, so",
          "  composition is identical but who-neighbours-whom is destroyed.",
          "* **no stain**: nuclear colour features (h_mean, h_std, e_mean, darkness) removed from the node features.", "",
          "Spatial targets are computed from the real graphs as log2(observed / expected from composition), so composition "
          "alone cannot predict them: tumour-lymphocyte mixing, lymphocyte clustering, tumour cohesion, and the share of "
          "lymphocytes touching a tumour nucleus. R2 = ridge, out-of-fold by site. Basal AUC and OS C-index: out-of-fold by site.", "",
          R.to_markdown(index=False, floatfmt=".3f"), "",
          "## Agreement", "", EX.to_markdown(index=False, floatfmt=".3f"), "",
          "## Clusters vs TCGA site and PAM50", "", CL.to_markdown(index=False, floatfmt=".3g"), ""]
    (ES / "check_summary.md").write_text("\n".join(md))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("graphs"); g.add_argument("--source", default="unet", choices=["gt", "unet"]); g.add_argument("--max-edge-um", type=float, default=30)
    n = sub.add_parser("gnn"); n.add_argument("--epochs", type=int, default=20); n.add_argument("--dim", type=int, default=64)
    n.add_argument("--lr", type=float, default=1e-3); n.add_argument("--crops", type=int, default=8)
    n.add_argument("--summary-um", type=float, default=200); n.add_argument("--seed", type=int, default=0)
    n.add_argument("--drop-stain", action="store_true", help="leave out nuclear colour features (h_mean, h_std, e_mean, darkness)")
    n.add_argument("--shuffle-positions", action="store_true", help="control: shuffle nuclei across graph positions within each ROI")
    n.add_argument("--tag", default="", help="suffix for the output files")
    c = sub.add_parser("compare"); c.add_argument("--source", default="unet", choices=["gt", "unet"]); c.add_argument("--bcss", default="")
    c.add_argument("--boot", type=int, default=30); c.add_argument("--seed", type=int, default=0)
    k = sub.add_parser("check"); k.add_argument("--source", default="unet", choices=["gt", "unet"]); k.add_argument("--boot", type=int, default=20)
    args = ap.parse_args()
    {"graphs": build_graphs, "gnn": gnn, "compare": compare, "check": check}[args.cmd](args)


if __name__ == "__main__":
    main()
