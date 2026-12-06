# Spatial H&E pathology of triple-negative breast cancer

A multi-layer image-analysis pipeline for H&E slides. It is applied to **151 triple-negative breast cancers from TCGA (21 sites)**, using the BCSS pathologist-annotated regions. It asks two questions:

1. What does each image layer capture, from foundation-model embeddings to tissue compartments, nuclei and cell graphs?
2. Do molecular subtype, prognosis and immune patterns form discrete groups, or do they vary continuously?

![Portfolio summary](figures/portfolio_bcss_summary.png)

## Key findings

| Question | Result |
|---|---|
| Can the image layers predict the PAM50 basal-like subtype? | Yes. UNI embeddings and U-Net tissue composition both reach **AUC 0.74**, stromal TILs 0.67 and a stain-free nuclei GNN about 0.68. Nuclear shape alone reaches 0.59. |
| Can the image layers predict survival? | Only the readable layers do. Tissue composition gives a C-index of **0.64** and TILs 0.60. UNI gives 0.49, which is chance. |
| Do stromal TILs predict survival? | Yes. The hazard ratio is **0.54 per SD** (95% CI 0.37–0.80), with p=0.002 after adjusting for stage and age, and log-rank p=0.011. Necrosis goes the other way (HR 1.36). |
| Are there discrete clusters? | No. Silhouette scores are 0.05–0.12 and k-medoid clusters follow the institution, not PAM50. |
| How do subtype and prognosis relate? | They lie on two weakly related continuous axes. The subtype axis (UNI basal score) is linked to PAM50 (p=1e-4) but not survival (p=0.77). The immune axis is linked to survival (HR 0.56, p=0.014) but not PAM50 (p=0.16). The two axes correlate weakly (ρ=0.18). |
| Does spatial cell arrangement add information? | A little. Tumour–lymphocyte mixing adds about +0.03 R² beyond the cell-type composition of each region. |
| Where are the lymphocytes in basal-like tumours (86 regions after QC)? | Lymphocyte density is about **6× lower inside the tumour than in the nearby stroma** (median log2 ratio −2.53), and only 4 of 86 regions have more inside. The pattern is a continuum rather than separate inflamed, excluded and desert groups (unimodal in 5 of 6 variants). Overall lymphocyte abundance predicts survival (HR 0.38, adjusted p=0.0007), and the signal comes from stromal density (HR 0.51) rather than intratumoral density (HR 0.90, p=0.75). |
| How good is the U-Net? | At held-out sites it agrees with pathologists on 83% of pixels, and the features derived from its masks correlate with the pathologist-mask features at ρ = 0.85–1.00. |
| Is there a batch effect? | Yes, a stain batch effect. Removing the stain features cuts the between-site separation (pseudo-F) by 22%. |

**Caveats**
- The cohort is small: 26 non-basal cases and 23 deaths, 10 of them in basal cases.
- There is one region of interest per patient, not a whole slide.
- "Lymphocytes" here are identified from H&E morphology, which is not the same as CD8 staining.
- The two-axes split is post hoc.

Full numbers are in [results/bcss/summary.md](results/bcss/summary.md) and the `summary.md` in each subfolder.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `pipeline/tissue_unet.py` | Trains a U-Net (ResNet-34) on BCSS to label 7 compartments at 0.5 µm/px. The validation fold holds out whole institutions. |
| 2 | `pipeline/bcss_pipeline.py` | Prep, U-Net masks, UNI embeddings (pooled over the whole region, tumour, stroma and inflammatory areas), StarDist nuclei at 0.35 µm/px, weakly supervised nucleus typing, features, institution-grouped CV and Cox models, and the `continuum` analysis. |
| 3 | `pipeline/embedding_spaces.py` | Delaunay cell graphs and a GraphSAGE + Deep Graph Infomax GNN, trained without labels. Compares UNI, the GNN and UNI+GNN with k-medoids, UMAPs, stability checks, and controls (shuffled positions, untrained GNN, bag of nuclei). |
| 4 | `pipeline/immune_penetration.py` | Measures signed distance to the tumour edge and plots lymphocyte density profiles from −200 to +300 µm. Computes abundance and penetration indices, continuum tests, robustness checks and site effects (ICC). |
| 5 | `pipeline/figure_two_axes.py`, `pipeline/make_portfolio_figure.py` | Summary figures. |

Supporting modules: `preprocess.py`, `extract_features.py`, `segment_nuclei.py` and `tissue_seg.py`.

## Repository layout

```
pipeline/     analysis code (run from the repository root)
notebooks/    01 U-Net training, 02 full BCSS pipeline (Google Colab, GPU)
data/         bcss_labels/ (clinical + PAM50 labels); images are downloaded separately
results/      tables and markdown summaries for each analysis
figures/      all figures
```

## Data

- **BCSS** (Amgad et al., *Bioinformatics* 2019): 151 H&E regions with pathologist masks, released CC0. Get it from the [BCSS repository](https://github.com/PathologyDataScience/BCSS) and point the notebooks at the `0_Public-data-Amgad2019_0.25MPP` folder.
- **Clinical and PAM50 labels**: TCGA-BRCA from cBioPortal. They are already in `data/bcss_labels/` (see its README).
- **UNI** (Chen et al., *Nature Medicine* 2024): gated on Hugging Face (`MahmoodLab/UNI`). Request access and supply your own token, for example as a Colab secret. Never commit the token.

## How to run

**Colab (recommended).**
1. Copy or clone this repository to Google Drive.
2. Run `notebooks/01_train_tissue_unet_colab.ipynb`, which trains the U-Net (about 1–2 h on an L4 or A100).
3. Run `notebooks/02_bcss_pipeline_colab.ipynb`, which runs all the analyses and figures.

**Command line.** Run the steps in the same order from the repository root: `python pipeline/<script>.py <subcommand> --help` lists the options.

```bash
pip install -r requirements.txt
```

**Not committed (regenerated by the pipeline):**
- U-Net checkpoints (`*.pt`, about 100 MB each);
- UNI tile embeddings;
- nuclei tables (`*.parquet`);
- predicted masks;
- cell graphs and GNN weights.

## References

- Amgad M. et al. Structured crowdsourcing enables convolutional segmentation of histology images. *Bioinformatics* 2019 (BCSS).
- Chen R.J. et al. Towards a general-purpose foundation model for computational pathology. *Nature Medicine* 2024 (UNI).
- Schmidt U. et al. Cell detection with star-convex polygons. *MICCAI* 2018 (StarDist).
- Veličković P. et al. Deep Graph Infomax. *ICLR* 2019.
- Salgado R. et al. The evaluation of tumor-infiltrating lymphocytes in breast cancer. *Annals of Oncology* 2015 (TIL guidelines).

## License

No license has been chosen yet. Add one (for example MIT) before making the repository public.
