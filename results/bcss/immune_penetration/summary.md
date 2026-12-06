# Immune penetration in basal-like TNBC (BCSS / TCGA)

Basal ROIs with >= 0.05 mm2 of tumour and of nearby stroma: 86 of 111. Main analysis: U-Net masks, lymphocyte definition B (colour-free); non-tumour side = stroma + inflammatory only. 18 ROIs failed QC and are excluded (see qc_flagged.csv). 0 ROIs have zero intratumoral lymphocytes (pseudocount 25/mm2 in the log ratios).

Lymphocyte definitions A vs B agree on 0.771 of nuclei; 0.80 of A-lymphocytes are also B.

## QC-flagged ROIs

| stem                                             | site   | qc_flag                                  |   lymph_share_in_tumour |   n_lymph |
|:-------------------------------------------------|:-------|:-----------------------------------------|------------------------:|----------:|
| TCGA-A2-A04T-DX1_xmin72145_ymin39078_MPP-0.2500  | A2     | typers disagree >5x on lymphocyte count  |                   0.066 |       948 |
| TCGA-A2-A0CM-DX1_xmin18562_ymin56852_MPP-0.2500  | A2     | typers disagree >5x on lymphocyte count  |                   0.068 |       586 |
| TCGA-A2-A0D2-DX1_xmin96887_ymin22299_MPP-0.2500  | A2     | typers disagree >5x on lymphocyte count  |                   0.157 |       416 |
| TCGA-A7-A6VY-DX1_xmin7308_ymin29955_MPP-0.2500   | A7     | typers disagree >5x on lymphocyte count  |                   0.122 |       269 |
| TCGA-A8-A07O-DX1_xmin11777_ymin16227_MPP-0.2500  | A8     | typers disagree >5x on lymphocyte count  |                   0.211 |       697 |
| TCGA-AC-A2QH-DX1_xmin42173_ymin16859_MPP-0.2500  | AC     | typers disagree >5x on lymphocyte count  |                   0.051 |       273 |
| TCGA-AN-A0AL-DX1_xmin15698_ymin29806_MPP-0.2500  | AN     | lymphocytes >35% of tumour-region nuclei |                   0.412 |      2018 |
| TCGA-AO-A128-DX1_xmin11924_ymin4831_MPP-0.2500   | AO     | lymphocytes >35% of tumour-region nuclei |                   0.708 |      2446 |
| TCGA-AO-A12F-DX1_xmin16484_ymin29374_MPP-0.2500  | AO     | typers disagree >5x on lymphocyte count  |                   0.033 |       147 |
| TCGA-AQ-A04J-DX1_xmin64631_ymin12074_MPP-0.2500  | AQ     | lymphocytes >35% of tumour-region nuclei |                   0.396 |      3450 |
| TCGA-AR-A1AQ-DX1_xmin18171_ymin38296_MPP-0.2500  | AR     | lymphocytes >35% of tumour-region nuclei |                   0.368 |      2593 |
| TCGA-AR-A1AR-DX1_xmin12708_ymin29100_MPP-0.2500  | AR     | lymphocytes >35% of tumour-region nuclei |                   0.453 |      2099 |
| TCGA-AR-A5QQ-DX1_xmin107130_ymin49863_MPP-0.2500 | AR     | lymphocytes >35% of tumour-region nuclei |                   0.438 |      4982 |
| TCGA-BH-A0BL-DX1_xmin25219_ymin42847_MPP-0.2500  | BH     | typers disagree >5x on lymphocyte count  |                   0.041 |       275 |
| TCGA-BH-A1F6-DX1_xmin53806_ymin49901_MPP-0.2500  | BH     | typers disagree >5x on lymphocyte count  |                   0.058 |       212 |
| TCGA-C8-A131-DX1_xmin43049_ymin10894_MPP-0.2500  | C8     | lymphocytes >35% of tumour-region nuclei |                   0.353 |      1233 |
| TCGA-E9-A5FL-DX1_xmin45595_ymin47283_MPP-0.2500  | E9     | typers disagree >5x on lymphocyte count  |                   0.072 |       926 |
| TCGA-S3-AA15-DX1_xmin55486_ymin28926_MPP-0.2500  | S3     | lymphocytes >35% of tumour-region nuclei |                   0.427 |      1298 |

## Continuum or discrete? (basal ROIs)

| measure                              |   n |   GMM best k (BIC) |   BIC k=1 |   BIC k=2 |   BIC k=3 |   bimodality coef (>0.555 suggests 2 modes) |   Silverman p (one mode) |
|:-------------------------------------|----:|-------------------:|----------:|----------:|----------:|--------------------------------------------:|-------------------------:|
| penetration (B, U-Net)               |  86 |                  2 |     305   |     303   |     304   |                                       0.324 |                    0.028 |
| abundance (B, U-Net)                 |  86 |                  2 |      61.5 |      50.3 |      58.5 |                                       0.516 |                    0.08  |
| rim index (B, U-Net)                 |  64 |                  1 |     203   |     213   |     220   |                                       0.324 |                    0.45  |
| penetration (A, U-Net)               |  86 |                  1 |     399   |     399   |     412   |                                       0.385 |                    0.236 |
| penetration (B, pathologist)         |  86 |                  1 |     276   |     282   |     293   |                                       0.223 |                    0.346 |
| penetration (A, pathologist)         |  86 |                  1 |     392   |     398   |     409   |                                       0.292 |                    0.156 |
| penetration, site-centred (B, U-Net) |  69 |                  1 |     212   |     219   |     223   |                                       0.301 |                    0.114 |

2D Gaussian mixture BIC (abundance x penetration, standardised): k=1: 498.8, k=2: 476.3, k=3: 486.7, k=4: 455.5

| space                                  |   k |   silhouette |   bootstrap ARI |   smallest |
|:---------------------------------------|----:|-------------:|----------------:|-----------:|
| abundance x penetration                |   2 |        0.405 |           0.628 |         25 |
| abundance x penetration                |   3 |        0.333 |           0.582 |         22 |
| abundance x penetration                |   4 |        0.394 |           0.629 |          3 |
| abundance x penetration                |   5 |        0.399 |           0.670 |          3 |
| abundance x penetration                |   6 |        0.405 |           0.586 |          3 |
| profile shape (relative to far stroma) |   2 |        0.292 |           0.633 |         23 |
| profile shape (relative to far stroma) |   3 |        0.278 |           0.406 |          7 |
| profile shape (relative to far stroma) |   4 |        0.287 |           0.507 |          2 |
| profile shape (relative to far stroma) |   5 |        0.241 |           0.410 |          2 |
| profile shape (relative to far stroma) |   6 |        0.138 |           0.382 |          1 |

Profile-shape PCA: PC1 43%, PC2 19% of variance; PC1 vs penetration rho = +0.32.

## Robustness: other lymphocyte definition and masks (Spearman with the main analysis)

| compare                    | index       |   spearman rho |   n |
|:---------------------------|:------------|---------------:|----:|
| B, U-Net vs A, U-Net       | penetration |          0.816 |  86 |
| B, U-Net vs A, U-Net       | abundance   |          0.954 |  86 |
| B, U-Net vs A, U-Net       | rim_index   |          0.965 |  64 |
| B, U-Net vs B, pathologist | penetration |          0.932 |  86 |
| B, U-Net vs B, pathologist | abundance   |          0.998 |  86 |
| B, U-Net vs B, pathologist | rim_index   |          0.828 |  62 |
| B, U-Net vs A, pathologist | penetration |          0.705 |  86 |
| B, U-Net vs A, pathologist | abundance   |          0.951 |  86 |
| B, U-Net vs A, pathologist | rim_index   |          0.758 |  62 |

## Robustness: how much is TCGA site? (basal ROIs)

| index                |   ICC site (B) |   Kruskal p site (B) |   ICC site (A) |   Kruskal p site (A) |
|:---------------------|---------------:|---------------------:|---------------:|---------------------:|
| abundance            |         0      |              0.762   |          0     |               0.87   |
| penetration          |         0.177  |              0.00477 |          0.137 |               0.0378 |
| rim_index            |         0.0444 |              0.324   |          0.124 |               0.17   |
| lymph_tumour_per_mm2 |         0.217  |              0.00644 |          0.245 |               0.0297 |
| lymph_stroma_per_mm2 |         0      |              0.984   |          0     |               0.993  |

## Basal vs non-basal

| index       |   basal median |   non-basal median |   Mann-Whitney p |   n basal |   n non-basal |
|:------------|---------------:|-------------------:|-----------------:|----------:|--------------:|
| abundance   |          3.5   |               3.45 |            0.678 |        86 |            20 |
| penetration |         -2.53  |              -2.27 |            0.331 |        86 |            20 |
| rim_index   |         -0.565 |              -1.2  |            0.129 |        64 |            15 |

## What travels with penetration and abundance (basal, Spearman)

| index       | feature           |      rho |        p |
|:------------|:------------------|---------:|---------:|
| abundance   | frac_tumor        | -0.503   | 7.83e-07 |
| penetration | tumor_nuc_diam    | -0.435   | 2.86e-05 |
| abundance   | frac_necrosis     | -0.338   | 0.00148  |
| abundance   | tumor_nuc_diam    | -0.317   | 0.00298  |
| shape_PC1   | tumor_nuc_diam    | -0.316   | 0.00302  |
| shape_PC1   | abundance         |  0.278   | 0.00957  |
| rim_index   | tumor_nuc_diam_cv |  0.261   | 0.0375   |
| shape_PC1   | tumor_nuc_h       |  0.182   | 0.0931   |
| penetration | abundance         | -0.176   | 0.105    |
| penetration | tumor_nuc_diam_cv | -0.174   | 0.11     |
| shape_PC1   | frac_necrosis     | -0.171   | 0.115    |
| rim_index   | tumor_nuc_diam    |  0.155   | 0.222    |
| penetration | frac_stroma       |  0.108   | 0.321    |
| penetration | frac_tumor        |  0.108   | 0.322    |
| shape_PC1   | tumor_nuc_diam_cv |  0.106   | 0.332    |
| rim_index   | frac_necrosis     | -0.119   | 0.348    |
| rim_index   | tumor_nuc_h       |  0.113   | 0.374    |
| rim_index   | frac_tumor        |  0.11    | 0.385    |
| rim_index   | frac_stroma       | -0.0675  | 0.596    |
| abundance   | tumor_nuc_h       | -0.0535  | 0.625    |
| abundance   | frac_stroma       |  0.0446  | 0.684    |
| penetration | tumor_nuc_h       |  0.0327  | 0.765    |
| penetration | frac_necrosis     | -0.0252  | 0.818    |
| rim_index   | abundance         |  0.0226  | 0.859    |
| shape_PC1   | frac_stroma       |  0.0187  | 0.865    |
| abundance   | tumor_nuc_diam_cv |  0.0127  | 0.908    |
| shape_PC1   | frac_tumor        |  0.00467 | 0.966    |

## Overall survival, basal only (exploratory, Cox per SD)

| index       | adjusted   |   n |   deaths |   HR per SD | 95% CI    |        p |
|:------------|:-----------|----:|---------:|------------:|:----------|---------:|
| abundance   | none       |  85 |       10 |       0.436 | 0.27-0.70 | 0.000606 |
| abundance   | stage+age  |  85 |       10 |       0.379 | 0.22-0.66 | 0.00069  |
| penetration | none       |  85 |       10 |       1.77  | 1.12-2.79 | 0.0144   |
| penetration | stage+age  |  85 |       10 |       2.09  | 1.20-3.63 | 0.00939  |
| rim_index   | none       |  64 |        6 |       1.13  | 0.58-2.21 | 0.716    |
| rim_index   | stage+age  |  64 |        6 |       1.32  | 0.48-3.66 | 0.587    |
