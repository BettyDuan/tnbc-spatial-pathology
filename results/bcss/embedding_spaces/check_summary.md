# Check: does the GNN learn spatial structure beyond composition and stain?

Controls (same pooling: whole ROI + tumour + stroma + inflammatory nodes, same PCA-32 + L2 preparation):
* **bag of nuclei**: the GNN's input features averaged, no graph at all = pure composition + morphology.
* **untrained GNN**: same architecture, random weights.
* **GNN on shuffled graphs**: nuclei randomly reassigned to graph positions within each ROI before training, so
  composition is identical but who-neighbours-whom is destroyed.
* **no stain**: nuclear colour features (h_mean, h_std, e_mean, darkness) removed from the node features.

Spatial targets are computed from the real graphs as log2(observed / expected from composition), so composition alone cannot predict them: tumour-lymphocyte mixing, lymphocyte clustering, tumour cohesion, and the share of lymphocytes touching a tumour nucleus. R2 = ridge, out-of-fold by site. Basal AUC and OS C-index: out-of-fold by site.

| space                             |   site pseudo-F |   PAM50 p |   basal AUC |   OS C-index |   R2 frac_stroma |   R2 frac_necrosis |   R2 sTIL_density |   R2 tumor_nuc_diam |   R2 tumour-lymphocyte mixing |   R2 lymphocyte clustering |   R2 tumour cohesion |   R2 lymphocytes touching tumour |   mean R2 composition |   mean R2 spatial |
|:----------------------------------|----------------:|----------:|------------:|-------------:|-----------------:|-------------------:|------------------:|--------------------:|------------------------------:|---------------------------:|---------------------:|---------------------------------:|----------------------:|------------------:|
| UNI                               |           3.395 |     0.002 |       0.754 |        0.482 |            0.235 |              0.078 |             0.622 |               0.537 |                         0.439 |                      0.240 |                0.469 |                            0.368 |                 0.368 |             0.379 |
| bag of nuclei (all features)      |           2.342 |     0.360 |       0.608 |        0.541 |            0.679 |              0.551 |             0.763 |               0.811 |                         0.604 |                      0.405 |                0.782 |                            0.580 |                 0.701 |             0.593 |
| GNN (all features)                |           2.048 |     0.262 |       0.630 |        0.647 |            0.739 |              0.483 |             0.793 |               0.851 |                         0.613 |                      0.470 |                0.748 |                            0.563 |                 0.717 |             0.598 |
| GNN untrained (all features)      |           2.622 |     0.313 |       0.613 |        0.548 |            0.610 |              0.438 |             0.850 |               0.841 |                         0.541 |                      0.406 |                0.720 |                            0.520 |                 0.685 |             0.547 |
| bag of nuclei (no stain)          |           1.721 |     0.143 |       0.606 |        0.535 |            0.696 |              0.587 |             0.678 |               0.841 |                         0.619 |                      0.402 |                0.794 |                            0.572 |                 0.700 |             0.597 |
| GNN untrained (no stain)          |           1.729 |     0.123 |       0.637 |        0.511 |            0.699 |              0.564 |             0.857 |               0.878 |                         0.651 |                      0.390 |                0.814 |                            0.594 |                 0.750 |             0.612 |
| GNN (no stain, seed 0)            |           1.602 |     0.032 |       0.695 |        0.509 |            0.744 |              0.552 |             0.843 |               0.885 |                         0.686 |                      0.368 |                0.831 |                            0.619 |                 0.756 |             0.626 |
| GNN (no stain, seed 1)            |           1.657 |     0.045 |       0.670 |        0.562 |            0.753 |              0.569 |             0.801 |               0.877 |                         0.663 |                      0.430 |                0.832 |                            0.605 |                 0.750 |             0.633 |
| GNN on shuffled graphs (no stain) |           1.608 |     0.028 |       0.639 |        0.503 |            0.710 |              0.625 |             0.827 |               0.861 |                         0.599 |                      0.413 |                0.833 |                            0.588 |                 0.756 |             0.608 |

## Agreement

| comparison                                                  |   linear CKA |   10-NN overlap |   k=4 cluster ARI |
|:------------------------------------------------------------|-------------:|----------------:|------------------:|
| GNN no-stain seed 0 vs seed 1                               |        0.928 |           0.735 |             0.307 |
| GNN (no stain, seed 0) vs bag of nuclei (no stain)          |        0.770 |           0.532 |             0.189 |
| GNN (no stain, seed 0) vs GNN untrained (no stain)          |        0.825 |           0.594 |             0.213 |
| GNN (no stain, seed 0) vs GNN on shuffled graphs (no stain) |        0.755 |           0.534 |             0.313 |
| GNN (no stain, seed 0) vs UNI                               |        0.390 |           0.216 |             0.069 |
| GNN (all features) vs bag of nuclei (all features)          |        0.781 |           0.540 |             0.222 |

## Clusters vs TCGA site and PAM50

| space                    |   chosen k |   silhouette |   bootstrap ARI |   site Cramer V |   site p |   PAM50 Cramer V |   PAM50 p |
|:-------------------------|-----------:|-------------:|----------------:|----------------:|---------:|-----------------:|----------:|
| GNN (all features)       |          7 |       0.114  |           0.433 |           0.456 | 0.000999 |           0.199  |     0.581 |
| GNN (no stain, seed 0)   |          2 |       0.135  |           0.694 |           0.497 | 0.004    |           0.106  |     0.666 |
| bag of nuclei (no stain) |          2 |       0.195  |           0.872 |           0.451 | 0.045    |           0.0675 |     0.903 |
| UNI                      |          2 |       0.0748 |           0.546 |           0.607 | 0.000999 |           0.063  |     0.929 |
