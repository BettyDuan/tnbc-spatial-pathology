# U-Net tissue segmentation, fold0

Held-out BCSS institutions: AR, C8, E2, GI, S3. Dice per compartment over all held-out pixels, with the ROI resampled to each BreakHis magnification's pixel size.

| magnification (um/px) | tumor | stroma | inflammatory | necrosis | fat | normal_glands | other | mean | pixel acc |
|---|---|---|---|---|---|---|---|---|---|
| 400x (0.25) | 0.894 | 0.828 | 0.778 | 0.803 | 0.795 | 0.309 | 0.414 | 0.689 | 0.838 |
| 200x (0.5) | 0.893 | 0.826 | 0.783 | 0.827 | 0.813 | 0.179 | 0.421 | 0.677 | 0.840 |
| 100x (1.0) | 0.887 | 0.822 | 0.783 | 0.827 | 0.760 | 0.165 | 0.343 | 0.655 | 0.833 |
| 40x (2.5) | 0.865 | 0.793 | 0.746 | 0.770 | 0.740 | 0.059 | 0.207 | 0.597 | 0.804 |
