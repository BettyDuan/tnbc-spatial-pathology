# Spatial H&E pathology of triple-negative breast cancer

Analysis of **151 TCGA triple-negative breast cancers across 21 sites**, using BCSS regions. Combines UNI embeddings, tissue segmentation, nuclei segmentation (StarDist) and cell graphs (GNN) to study subtype, survival and immune patterns.

![Study summary](figures/portfolio_bcss_summary.png)

## Main findings

- **Subtype:** UNI and tissue composition predict PAM50 basal-like status (AUC **0.74**).
- **Survival:** Tissue composition and stromal lymphocytes carry prognostic information; UNI does not. Stromal TILs: adjusted HR **0.54** (95% CI 0.37–0.80).
- **Spatial patterns:** Subtype and immune signals vary continuously, without clear clusters. In basal-like regions, lymphocyte density is about **6× lower inside tumour than in adjacent stroma**.

**Limitations:** One region per patient; 26 non-basal cases and 23 deaths (10 basal); site/stain effects; morphology-based lymphocyte labels, not CD8 staining; post hoc subtype–immune axes.

Details: [model results](results/bcss/summary.md) · [continuous axes](results/bcss/continuum/summary.md) · [cell graphs](results/bcss/embedding_spaces/summary.md) · [immune patterns](results/bcss/immune_penetration/summary.md).

## Run in Colab

1. Copy this repository to Google Drive. Download [BCSS images and masks](https://github.com/PathologyDataScience/BCSS) and point the notebooks to `0_Public-data-Amgad2019_0.25MPP`. Clinical/PAM50 labels are [included](data/bcss_labels/README.md).
2. Request access to [UNI](https://huggingface.co/MahmoodLab/UNI) and add your Hugging Face token as a Colab secret.
3. Run [01 — Train U-Net](notebooks/01_train_tissue_unet_colab.ipynb), then [02 — Analysis](notebooks/02_bcss_pipeline_colab.ipynb) on a GPU.

For local use: `pip install -r requirements.txt`; run scripts from the repository root and consult their `--help` options.

Code: [`pipeline/`](pipeline/) · Outputs: [`results/`](results/) and [`figures/`](figures/). Checkpoints and intermediate artifacts are regenerated, not committed.

**License:** Not yet specified.
