# UNI vs tissue-aware nuclei GNN vs UNI+GNN (BCSS / TCGA TNBC)

151 ROIs (one per patient), unet tissue masks. Each space: standardise -> PCA 32 -> L2 normalise; combined = both concatenated with equal weight. GNN trained without labels (Deep Graph Infomax).
UNI is pooled the same way as the GNN (whole ROI + tumour + stroma + inflammatory) so both see the same regions.

## What each space captures

Pseudo-F: separation of TCGA sites / PAM50 groups (permutation p). Basal AUC: logistic regression, out-of-fold by site (labels used only for this evaluation). R2: how well each readable feature is predicted from the space (ridge, out-of-fold by site).

| space                 |   site pseudo-F |   site p |   PAM50 pseudo-F |   PAM50 p | basal AUC (OOF, by site)   |   R2 frac_inflammatory |   R2 sTIL_density |   R2 frac_stroma |   R2 frac_necrosis |   R2 tumor_nuc_diam |   R2 tumor_nuc_diam_cv |
|:----------------------|----------------:|---------:|-----------------:|----------:|:---------------------------|-----------------------:|------------------:|-----------------:|-------------------:|--------------------:|-----------------------:|
| UNI                   |            3.4  |   0.0005 |             1.67 |    0.0015 | 0.758 ± 0.027              |                  0.518 |             0.622 |            0.235 |             0.0776 |               0.537 |                  0.243 |
| GNN                   |            2.05 |   0.0005 |             1.13 |    0.274  | 0.635 ± 0.035              |                  0.813 |             0.793 |            0.739 |             0.483  |               0.851 |                  0.257 |
| UNI+GNN               |            2.68 |   0.0005 |             1.4  |    0.0255 | 0.726 ± 0.034              |                  0.773 |             0.762 |            0.652 |             0.494  |               0.83  |                  0.309 |
| GNN untrained (check) |            2.62 |   0.0005 |             1.11 |    0.32   | 0.638 ± 0.049              |                  0.769 |             0.85  |            0.61  |             0.438  |               0.841 |                  0.224 |

## Agreement between spaces

| pair                 |   linear CKA |   10-NN overlap |   cluster ARI (each at its chosen k) |   cluster ARI (both k=4) |
|:---------------------|-------------:|----------------:|-------------------------------------:|-------------------------:|
| UNI vs GNN           |        0.516 |           0.282 |                                0.059 |                    0.133 |
| UNI vs UNI+GNN       |        0.821 |           0.560 |                                0.426 |                    0.392 |
| GNN vs UNI+GNN       |        0.913 |           0.637 |                                0.122 |                    0.252 |
| GNN vs GNN untrained |        0.741 |           0.523 |                              nan     |                  nan     |

## Cluster scan (k-medoids, k = 2..8)

Chosen k per space = highest bootstrap ARI x silhouette with every cluster >= 5 ROIs.

| space   |   k |   silhouette |   seed ARI |   bootstrap ARI |   bootstrap ARI sd |   smallest cluster |
|:--------|----:|-------------:|-----------:|----------------:|-------------------:|-------------------:|
| UNI     |   2 |        0.075 |      1.000 |           0.542 |              0.241 |                 75 |
| UNI     |   3 |        0.066 |      1.000 |           0.400 |              0.186 |                 45 |
| UNI     |   4 |        0.059 |      0.433 |           0.325 |              0.121 |                 27 |
| UNI     |   5 |        0.052 |      0.320 |           0.346 |              0.114 |                 12 |
| UNI     |   6 |        0.053 |      0.313 |           0.285 |              0.100 |                 11 |
| UNI     |   7 |        0.050 |      0.367 |           0.274 |              0.072 |                 14 |
| UNI     |   8 |        0.057 |      0.358 |           0.342 |              0.106 |                  7 |
| GNN     |   2 |        0.104 |      0.584 |           0.332 |              0.299 |                 71 |
| GNN     |   3 |        0.101 |      0.315 |           0.317 |              0.205 |                 42 |
| GNN     |   4 |        0.119 |      0.505 |           0.372 |              0.117 |                 26 |
| GNN     |   5 |        0.115 |      0.443 |           0.353 |              0.099 |                 26 |
| GNN     |   6 |        0.119 |      0.445 |           0.358 |              0.078 |                 21 |
| GNN     |   7 |        0.114 |      0.584 |           0.433 |              0.088 |                 11 |
| GNN     |   8 |        0.102 |      0.356 |           0.326 |              0.061 |                 12 |
| UNI+GNN |   2 |        0.081 |      0.928 |           0.617 |              0.308 |                 69 |
| UNI+GNN |   3 |        0.082 |      0.826 |           0.426 |              0.231 |                 35 |
| UNI+GNN |   4 |        0.069 |      0.432 |           0.363 |              0.113 |                 35 |
| UNI+GNN |   5 |        0.060 |      0.295 |           0.305 |              0.083 |                 20 |
| UNI+GNN |   6 |        0.065 |      0.350 |           0.336 |              0.077 |                 10 |
| UNI+GNN |   7 |        0.072 |      0.368 |           0.308 |              0.039 |                 11 |
| UNI+GNN |   8 |        0.069 |      0.373 |           0.330 |              0.063 |                 13 |

## Do clusters follow PAM50 or TCGA site?

| space   |   k |   PAM50 Cramer V |   PAM50 p |   site Cramer V |   site p |
|:--------|----:|-----------------:|----------:|----------------:|---------:|
| UNI     |   2 |           0.063  |     0.929 |           0.607 | 0.000999 |
| GNN     |   7 |           0.199  |     0.581 |           0.456 | 0.000999 |
| UNI+GNN |   2 |           0.0645 |     0.924 |           0.568 | 0.000999 |

## Cluster profiles (medians)

| space   |   cluster |   n |   basal % |   non-basal n |   top site % |   inflammation (fraction) |   stromal TILs |   stroma |   necrosis |   tumour nuclear size |   nuclear size variability |
|:--------|----------:|----:|----------:|--------------:|-------------:|--------------------------:|---------------:|---------:|-----------:|----------------------:|---------------------------:|
| UNI     |         1 |  76 |      80.3 |            14 |         19.7 |                    0.172  |       4.86e+03 |    0.37  |   0.0036   |                  7.19 |                      0.168 |
| UNI     |         2 |  75 |      81.8 |            12 |         16   |                    0.0394 |       1.8e+03  |    0.304 |   0.0623   |                  7.43 |                      0.176 |
| GNN     |         1 |  19 |      66.7 |             6 |         31.6 |                    0.0793 |       3.37e+03 |    0.451 |   0.0202   |                  6.58 |                      0.157 |
| GNN     |         2 |  22 |      77.8 |             4 |         13.6 |                    0      |       0        |    0.292 |   0.0565   |                  7    |                      0.162 |
| GNN     |         3 |  21 |      84.2 |             3 |         23.8 |                    0.116  |       5.22e+03 |    0.287 |   0.0491   |                  7.58 |                      0.182 |
| GNN     |         4 |  30 |      76   |             6 |         13.3 |                    0.0786 |       3.7e+03  |    0.401 |   0.0449   |                  7.35 |                      0.176 |
| GNN     |         5 |  23 |      87   |             3 |         17.4 |                    0.278  |       8.61e+03 |    0.278 |   0.000321 |                  6.64 |                      0.178 |
| GNN     |         6 |  25 |      87.5 |             3 |         28   |                    0.208  |       4.86e+03 |    0.376 |   0.00662  |                  7.98 |                      0.173 |
| GNN     |         7 |  11 |      90   |             1 |         36.4 |                    0.0354 |     527        |    0.267 |   0.000339 |                  7.52 |                      0.164 |
| UNI+GNN |         1 |  82 |      81.8 |            14 |         18.3 |                    0.154  |       4.8e+03  |    0.353 |   0.0036   |                  7.21 |                      0.169 |
| UNI+GNN |         2 |  69 |      80   |            12 |         15.9 |                    0.067  |       2.48e+03 |    0.33  |   0.0544   |                  7.37 |                      0.174 |

## Gradients: strongest readable correlates of PC1 / PC2 in each space

| space   | axis   | feature            |    rho |        p |
|:--------|:-------|:-------------------|-------:|---------:|
| UNI+GNN | PC1    | tumor_nuc_hstd     | -0.764 | 3.88e-30 |
| UNI+GNN | PC1    | tumor_nuc_h        | -0.753 | 6.83e-29 |
| GNN     | PC2    | tumor_nuc_hstd     |  0.645 | 3.99e-19 |
| GNN     | PC2    | tumor_nuc_h        |  0.616 | 3.82e-17 |
| UNI     | PC1    | tumor_nuc_hstd     | -0.575 | 1.13e-14 |
| UNI     | PC1    | tumor_nuc_h        | -0.56  | 7.65e-14 |
| UNI+GNN | PC2    | lymph_share        | -0.495 | 1.06e-10 |
| UNI+GNN | PC2    | sTIL_density       | -0.473 | 8.72e-10 |
| GNN     | PC1    | tumor_nuc_hstd     | -0.471 | 1.05e-09 |
| GNN     | PC1    | tumor_nuc_h        | -0.466 | 1.57e-09 |
| UNI     | PC2    | tumor_stroma_ratio |  0.455 | 4.52e-09 |
| UNI     | PC2    | tumor_nuc_h        | -0.447 | 8.99e-09 |
| UNI+GNN | PC2    | frac_inflammatory  | -0.44  | 1.58e-08 |
| UNI     | PC2    | frac_stroma        | -0.42  | 7.85e-08 |
| GNN     | PC1    | tumor_nuc_aspect   |  0.297 | 0.000213 |
| UNI     | PC1    | tumor_nuc_diam_cv  | -0.289 | 0.00032  |
| GNN     | PC2    | tumor_stroma_ratio |  0.255 | 0.00156  |
| UNI+GNN | PC1    | tumor_nuc_diam_cv  | -0.25  | 0.00197  |
