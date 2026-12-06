# TCGA-BRCA labels for the 151 BCSS ROIs

Source: cBioPortal public API, studies `brca_tcga` (receptor status, histology, survival, stage)
and `brca_tcga_pan_can_atlas_2018` (PAM50 `SUBTYPE`), fetched 2026-12-05. One ROI per patient.

Columns: file (BCSS mask/rgb name), patient, institution (TCGA tissue-source-site code),
histology, ER_ihc, PR_ihc, HER2_ihc, HER2_fish, stage, stage_group, age, os_months, os_event,
pam50, basal (1 = PAM50 Basal, 0 = other PAM50 call, empty = no call).

Key fact: every BCSS case is ER-/PR- and none is HER2-positive, i.e. BCSS is a
triple-negative cohort. Receptor-status prediction is therefore not possible within BCSS.

Counts: histology 129 ductal, 5 lobular, 5 metaplastic, 3 medullary, 7 other, 1 NOS, 1 missing;
PAM50 111 Basal, 12 Her2, 9 Normal, 4 LumA, 1 LumB, 14 missing; OS 23 deaths / 151,
median follow-up 28 months; stage mostly II (97), I (28), III (22), IV (1).
