# Molecular subtypes as an embedding continuum (BCSS / TCGA TNBC)

151 ROIs, unet masks. PAM50: Basal 111, Her2 12, Normal 9, Luminal 5, no PAM50 14 (LumA+LumB pooled as Luminal).
TCGA site is tested first, as magnification was on BreakHis; the main maps remove each site's mean.
Caveat: site-centring also removes real biology if subtype mix differs by site; the raw rows below are the sensitivity check.

## Are groups separated? (pseudo-F, 2000 permutations; cosine for UNI, Euclidean for readable)

| space             | version             |   institution pseudo-F (raw) |   institution p |   PAM50 pseudo-F |   PAM50 p |   basal vs non-basal pseudo-F |   basal p |
|:------------------|:--------------------|-----------------------------:|----------------:|-----------------:|----------:|------------------------------:|----------:|
| UNI mean          | raw                 |                         2.67 |          0.0005 |             1.47 |    0.0015 |                          2.17 |    0.0015 |
| UNI mean          | institution-centred |                         2.67 |          0.0005 |             1.43 |    0.001  |                          2.06 |    0.0005 |
| UNI tumour tiles  | raw                 |                         2.39 |          0.0005 |             1.41 |    0.002  |                          2.1  |    0.001  |
| UNI tumour tiles  | institution-centred |                         2.39 |          0.0005 |             1.43 |    0.0005 |                          2.09 |    0.0005 |
| readable features | raw                 |                         1.96 |          0.0005 |             2.55 |    0.0005 |                          4.18 |    0.002  |
| readable features | institution-centred |                         1.96 |          0.0005 |             3.01 |    0.0005 |                          3.9  |    0.0015 |

## Distance between PAM50 centres (UNI mean, site-centred, cosine)

|         |   Basal |   Her2 |   Normal |   Luminal |
|:--------|--------:|-------:|---------:|----------:|
| Basal   |  -0     |  1.345 |    1.657 |     1.662 |
| Her2    |   1.345 |  0     |    0.898 |     1.03  |
| Normal  |   1.657 |  0.898 |    0     |     0.613 |
| Luminal |   1.662 |  1.03  |    0.613 |    -0     |

## Share of each ROI's 5 nearest neighbours by PAM50 (%)

|         |   Basal |   Her2 |   Normal |   Luminal |
|:--------|--------:|-------:|---------:|----------:|
| Basal   |      87 |      6 |        3 |         3 |
| Her2    |      73 |      7 |       13 |         7 |
| Normal  |      67 |     11 |        9 |        13 |
| Luminal |      64 |      4 |       24 |         8 |

Chance share by column: Basal 81%, Her2 9%, Normal 7%, Luminal 4%

## Continuous basal axis (out-of-fold, institution-grouped; 0 = boundary)

| group    |   basal_axis_UNI |   basal_axis_readable |
|:---------|-----------------:|----------------------:|
| Basal    |             2.82 |                  0.81 |
| Her2     |             1.5  |                  0.84 |
| Normal   |            -0.67 |                 -0.81 |
| Luminal  |             0.22 |                 -0.62 |
| no PAM50 |             0.24 |                 -0.26 |

Kruskal-Wallis across PAM50 groups: basal_axis_UNI p = 0.000129, basal_axis_readable p = 5.23e-05

## Does position predict overall survival? (Cox per SD)

| axis                | adjusted   |   n |   HR per SD | 95% CI    |      p |
|:--------------------|:-----------|----:|------------:|:----------|-------:|
| PC1_UNI             | none       | 148 |       0.907 | 0.62-1.32 | 0.606  |
| PC1_UNI             | stage+age  | 148 |       0.892 | 0.59-1.35 | 0.588  |
| PC2_UNI             | none       | 148 |       0.707 | 0.48-1.04 | 0.0806 |
| PC2_UNI             | stage+age  | 148 |       0.884 | 0.59-1.33 | 0.553  |
| basal_axis_UNI      | none       | 148 |       0.844 | 0.57-1.25 | 0.395  |
| basal_axis_UNI      | stage+age  | 148 |       1.06  | 0.72-1.55 | 0.771  |
| basal_axis_readable | none       | 148 |       0.887 | 0.61-1.29 | 0.533  |
| basal_axis_readable | stage+age  | 148 |       0.999 | 0.68-1.47 | 0.996  |
| PC1_readable        | none       | 148 |       0.561 | 0.36-0.86 | 0.0086 |
| PC1_readable        | stage+age  | 148 |       0.561 | 0.35-0.89 | 0.014  |
| PC2_readable        | none       | 148 |       0.946 | 0.64-1.41 | 0.787  |
| PC2_readable        | stage+age  | 148 |       1.12  | 0.72-1.76 | 0.619  |

## Strongest correlates of each axis

| axis           | feature                |    rho |        p |   n |
|:---------------|:-----------------------|-------:|---------:|----:|
| PC1_readable   | margin_TIL_density     |  0.923 | 1.32e-63 | 151 |
| PC1_readable   | sTIL_density           |  0.915 | 1.92e-60 | 151 |
| PC1_readable   | nuclei_per_mm2         |  0.911 | 2.48e-59 | 151 |
| PC1_readable   | lymph_share            |  0.903 | 1.46e-56 | 151 |
| PC1_readable   | frac_inflammatory      |  0.893 | 2.15e-53 | 151 |
| PC2_UNI        | sTIL_area_pct          |  0.545 | 4.49e-13 | 151 |
| PC2_UNI        | inflammatory_in_stroma |  0.541 | 7.59e-13 | 151 |
| PC1_UNI        | tumor_nuc_hstd         | -0.539 | 9.47e-13 | 151 |
| PC2_UNI        | frac_stroma            | -0.52  | 7.98e-12 | 151 |
| basal_axis_UNI | frac_stroma            | -0.482 | 3.65e-10 | 151 |
| PC2_UNI        | tumor_stroma_ratio     |  0.439 | 1.66e-08 | 151 |
| basal_axis_UNI | tumor_stroma_ratio     |  0.421 | 7.28e-08 | 151 |
| PC1_UNI        | frac_necrosis          | -0.415 | 1.2e-07  | 151 |
| PC2_UNI        | frac_inflammatory      |  0.413 | 1.33e-07 | 151 |
| PC1_UNI        | tumor_nuc_h            | -0.408 | 2.03e-07 | 151 |
| PC1_UNI        | frac_tumor             | -0.351 | 9.83e-06 | 151 |
| PC1_UNI        | frac_inflammatory      |  0.317 | 7.45e-05 | 151 |
| basal_axis_UNI | frac_tumor             |  0.299 | 0.000197 | 151 |
| basal_axis_UNI | inflammatory_in_stroma |  0.282 | 0.000451 | 151 |
| basal_axis_UNI | sTIL_area_pct          |  0.28  | 0.0005   | 151 |

## Cases far from their label (worth a visual review)

| patient      | institution   | group   |   basal_axis_UNI |   basal_axis_readable |   PC1_UNI |
|:-------------|:--------------|:--------|-----------------:|----------------------:|----------:|
| TCGA-E9-A5FL | E9            | Basal   |            -4.04 |                 -0.2  |      0.14 |
| TCGA-BH-A0WA | BH            | Basal   |            -3.28 |                 -0.77 |     -0.16 |
| TCGA-A2-A0YE | A2            | Basal   |            -3.2  |                 -0.12 |      0.24 |
| TCGA-E2-A158 | E2            | Basal   |            -3.16 |                 -0.95 |      0.02 |
| TCGA-D8-A27M | D8            | Basal   |            -1.61 |                 -1.03 |     -0.16 |
| TCGA-GM-A2DH | GM            | Her2    |             5.48 |                  2.34 |      0.19 |
| TCGA-GM-A2DB | GM            | Her2    |             4.18 |                  0.1  |     -0.45 |
| TCGA-AO-A0J2 | AO            | Her2    |             3.14 |                  0.2  |      0.24 |
| TCGA-EW-A1P7 | EW            | Normal  |             3.02 |                  0.47 |      0.36 |
| TCGA-LL-A5YO | LL            | Her2    |             2.67 |                  1.11 |     -0.11 |
