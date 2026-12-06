# BCSS / TCGA triple-negative cohort: pooled layers

151 ROIs (one per patient), 21 TCGA institutions; all ER-/PR-/HER2-not-positive.
Basal vs non-basal: 111 vs 26 (14 without PAM50). OS: 23 deaths, median follow-up 28 months.
10x repeated 5-fold CV grouped by institution. 'gt' = pathologist masks (upper bound); 'unet' = U-Net masks (see below for whether they are in-sample or out-of-fold).

## Basal vs non-basal (AUC) and overall survival (C-index), per feature family

| masks   | features                             |   n_feats | basal_AUC     | OS_cindex     |
|:--------|:-------------------------------------|----------:|:--------------|:--------------|
| gt      | UNI mean                             |      1024 | 0.741 ± 0.028 | 0.486 ± 0.043 |
| gt      | UNI by compartment                   |      3072 | 0.736 ± 0.020 | 0.501 ± 0.043 |
| gt      | tissue                               |         7 | 0.717 ± 0.013 | 0.567 ± 0.030 |
| gt      | TILs                                 |         6 | 0.661 ± 0.027 | 0.562 ± 0.033 |
| gt      | tumour nuclei                        |         7 | 0.613 ± 0.035 | 0.491 ± 0.039 |
| gt      | readable (tissue+TILs+nuclei)        |        20 | 0.691 ± 0.029 | 0.556 ± 0.032 |
| gt      | fused: UNI by compartment + readable |       nan | 0.747         | 0.534         |
| unet    | UNI mean                             |      1024 | 0.741 ± 0.028 | 0.486 ± 0.043 |
| unet    | UNI by compartment                   |      3072 | 0.720 ± 0.019 | 0.496 ± 0.040 |
| unet    | tissue                               |         7 | 0.738 ± 0.014 | 0.636 ± 0.023 |
| unet    | TILs                                 |         6 | 0.667 ± 0.020 | 0.598 ± 0.025 |
| unet    | tumour nuclei                        |         7 | 0.594 ± 0.032 | 0.473 ± 0.039 |
| unet    | readable (tissue+TILs+nuclei)        |        20 | 0.703 ± 0.023 | 0.559 ± 0.032 |
| unet    | fused: UNI by compartment + readable |       nan | 0.748         | 0.532         |

Chance: AUC 0.5, C-index 0.5. With 26 non-basal cases and 23 deaths, small differences between families are noise.

## Biomarker analysis (realistic masks): Cox per SD, unadjusted and adjusted for stage + age

Literature expectation in TNBC: more TILs -> lower hazard (HR < 1).

| feature            | adjusted   |   n |   HR per SD | 95% CI    |       p |
|:-------------------|:-----------|----:|------------:|:----------|--------:|
| sTIL_density       | none       | 148 |       0.619 | 0.43-0.88 | 0.00782 |
| sTIL_density       | stage+age  | 148 |       0.541 | 0.37-0.80 | 0.0018  |
| sTIL_area_pct      | none       | 148 |       0.584 | 0.40-0.85 | 0.00556 |
| sTIL_area_pct      | stage+age  | 148 |       0.515 | 0.33-0.80 | 0.00316 |
| iTIL_density       | none       | 148 |       0.817 | 0.54-1.25 | 0.348   |
| iTIL_density       | stage+age  | 148 |       0.814 | 0.55-1.21 | 0.305   |
| margin_TIL_density | none       | 148 |       0.63  | 0.43-0.91 | 0.0146  |
| margin_TIL_density | stage+age  | 148 |       0.619 | 0.42-0.92 | 0.0173  |
| frac_inflammatory  | none       | 148 |       0.503 | 0.27-0.95 | 0.0335  |
| frac_inflammatory  | stage+age  | 148 |       0.531 | 0.25-1.13 | 0.102   |
| frac_necrosis      | none       | 148 |       1.39  | 1.01-1.91 | 0.0415  |
| frac_necrosis      | stage+age  | 148 |       1.36  | 1.00-1.85 | 0.0484  |
| tumor_nuc_diam_cv  | none       | 148 |       0.836 | 0.53-1.32 | 0.443   |
| tumor_nuc_diam_cv  | stage+age  | 148 |       0.923 | 0.54-1.57 | 0.768   |

Kaplan-Meier, stromal TIL density above vs below median: log-rank p = 0.011 (deaths 7/75 vs 16/76).

U-Net masks used for the 'unet' rows: **in-sample (unet_all.pt saw every ROI)**.

## How optimistic are in-sample masks? (fold 0's 38 ROIs from 5 held-out institutions)

Pixel accuracy vs pathologist: in-sample 0.861, out-of-fold 0.825.

Spearman correlation of each per-ROI feature across ROIs. If out-of-fold features track the pathologist almost as well as in-sample ones, the in-sample 'unet' results above are a fair stand-in.

| feature                |   n |   rho in-sample vs gt |   rho out-of-fold vs gt |   rho in-sample vs out-of-fold |
|:-----------------------|----:|----------------------:|------------------------:|-------------------------------:|
| frac_tumor             |  38 |                  0.96 |                    0.90 |                           0.95 |
| frac_stroma            |  38 |                  0.97 |                    0.94 |                           0.98 |
| frac_inflammatory      |  38 |                  0.97 |                    0.93 |                           0.95 |
| frac_necrosis          |  38 |                  0.94 |                    0.85 |                           0.87 |
| frac_fat               |  38 |                  0.62 |                    0.64 |                           0.96 |
| tumor_stroma_ratio     |  38 |                  0.97 |                    0.92 |                           0.96 |
| inflammatory_in_stroma |  38 |                  0.96 |                    0.96 |                           0.99 |
| sTIL_density           |  38 |                  0.99 |                    0.98 |                           0.99 |
| sTIL_area_pct          |  38 |                  0.97 |                    0.98 |                           1.00 |
| iTIL_density           |  38 |                  0.92 |                    0.93 |                           0.98 |
| iTIL_share             |  38 |                  0.92 |                    0.93 |                           0.98 |
| margin_TIL_density     |  38 |                  0.95 |                    0.94 |                           0.97 |
| lymph_share            |  38 |                  1.00 |                    1.00 |                           1.00 |
| tumor_nuc_diam         |  38 |                  1.00 |                    0.98 |                           0.99 |
| tumor_nuc_diam_cv      |  38 |                  0.98 |                    0.94 |                           0.97 |
| tumor_nuc_h            |  38 |                  1.00 |                    1.00 |                           1.00 |
| tumor_nuc_hstd         |  38 |                  1.00 |                    1.00 |                           0.99 |
| tumor_nuc_aspect       |  38 |                  0.98 |                    0.99 |                           0.99 |
| tumor_nuc_density      |  38 |                  0.94 |                    0.87 |                           0.98 |
| nuclei_per_mm2         |  38 |                  0.99 |                    0.99 |                           1.00 |

## Readable features, basal vs non-basal (Mann-Whitney, BH)

| feature                |   basal median |   non-basal median |   AUC (basal higher) |        p |        q |
|:-----------------------|---------------:|-------------------:|---------------------:|---------:|---------:|
| frac_stroma            |       0.304    |           0.482    |                0.237 | 3.21e-05 | 0.000353 |
| tumor_stroma_ratio     |       0.576    |           0.323    |                0.761 | 3.53e-05 | 0.000353 |
| frac_tumor             |       0.439    |           0.271    |                0.71  | 0.000906 | 0.00604  |
| nuclei_per_mm2         |       7.41e+03 |           5.78e+03 |                0.653 | 0.0151   | 0.0724   |
| margin_TIL_density     |       3.46e+03 |           2.21e+03 |                0.649 | 0.0181   | 0.0724   |
| frac_fat               |       0.00231  |           0.0068   |                0.357 | 0.0235   | 0.0782   |
| sTIL_area_pct          |      27.4      |          15.6      |                0.623 | 0.0516   | 0.148    |
| inflammatory_in_stroma |       0.256    |           0.152    |                0.618 | 0.0623   | 0.156    |
| sTIL_density           |       4.77e+03 |           2.71e+03 |                0.59  | 0.154    | 0.321    |
| frac_necrosis          |       0.0421   |           0.00351  |                0.588 | 0.161    | 0.321    |
| tumor_nuc_diam_cv      |       0.174    |           0.168    |                0.585 | 0.18     | 0.326    |
| iTIL_share             |       0.026    |           0.0192   |                0.569 | 0.276    | 0.422    |
| tumor_nuc_diam         |       7.42     |           7.07     |                0.566 | 0.298    | 0.422    |
| iTIL_density           |     196        |         111        |                0.565 | 0.306    | 0.422    |
| frac_inflammatory      |       0.12     |           0.103    |                0.563 | 0.316    | 0.422    |
| tumor_nuc_h            |       0.0612   |           0.0663   |                0.448 | 0.412    | 0.515    |
| tumor_nuc_aspect       |       0.727    |           0.732    |                0.459 | 0.523    | 0.615    |
| tumor_nuc_density      |       5.24e+03 |           4.81e+03 |                0.528 | 0.663    | 0.736    |
| tumor_nuc_hstd         |       0.0204   |           0.0204   |                0.517 | 0.786    | 0.799    |
| lymph_share            |       0.317    |           0.331    |                0.516 | 0.799    | 0.799    |

## Nucleus typing vs pathologist compartment (out-of-fold, weak labels)

|                 |   pred:tumour |   pred:stromal |   pred:lymphocyte |
|:----------------|--------------:|---------------:|------------------:|
| weak:tumour     |        238939 |          68795 |             22675 |
| weak:stromal    |         34172 |         122921 |             34733 |
| weak:lymphocyte |         14161 |          42235 |            222404 |

Weak labels are noisy by design (a lymphocyte inside a tumour region counts as 'tumour').
