# NHANES public-data research protocol

## Research question
Can laboratory features improve classification of **self-reported history of a professional diabetes diagnosis** (DIQ010) over age/sex and age/sex/HbA1c baselines? This is cross-sectional, not prediction of future disease or detection of undiagnosed diabetes. Type 1 and type 2 are not distinguished. Label may reflect access to care and treatment.

## Data sources
CDC public-use cycles [2015–2016](https://wwwn.cdc.gov/nchs/nhanes/search/DataPage.aspx?Cycle=2015-2016) and [2017–2018](https://wwwn.cdc.gov/nchs/nhanes/search/DataPage.aspx?Cycle=2017-2018). Review [NCHS data user agreement](https://www.cdc.gov/nchs/policy/data-user-agreement.html). Download official XPT files DEMO, DIQ, CBC, BIOPRO, TCHOL, HDL, GHB for each cycle. Record SHA-256 and source row counts; merge one-to-one by SEQN within cycle only. See [DIQ_J](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DIQ_J.htm), [CBC_J](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/CBC_J.htm), [BIOPRO_J](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BIOPRO_J.htm), [GHB_J](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/GHB_J.htm). Source column mappings are explicit in nhanes.py.

## Cohort and features
Age >=20, positive MEC weight, documented sex code, DIQ010 yes/no (exclude borderline, unknown, refused and missing), and at least one non-HbA1c laboratory measurement. Missing labs remain NaN. Raw source units already match the selected research features; no invented reference intervals, no temporal features. Omit glucose and triglycerides: fasting reference assays require separate subsample designs. Use 15 laboratory measures and six deterministic ratios/differences, including NLR from NHANES segmented neutrophil counts. These features are not claimed to be universally interchangeable across laboratory methods. No SEQN, survey weights, strata, PSU or target variables enter predictors. No medication or diagnosis-derived questionnaire features. Survey age is top-coded; sex is the recorded NHANES field.

## Evaluation
2015–2016 development: stratified 75/25 fitting and calibration split, seed 42. 2017–2018 independent temporal holdout, no tuning against test. Fixed logistic regression, histogram gradient boosting, optionally CatBoost, XGBoost and LightGBM. Age/sex and age/sex/HbA1c logistic baselines; lab models with and without HbA1c. Unweighted model fitting; MEC-weighted logistic recalibration of raw log-odds. Report unweighted and MEC-weighted descriptive AUROC, average precision and Brier score before/after calibration. No confidence intervals, complex-survey variance estimation, nonresponse adjustment, formal subgroup fairness or external clinical-site validation. No population prevalence claims. See [CDC analytic guidelines](https://wwwn.cdc.gov/nchs/nhanes/QualityAnalysesGuidelines.aspx).

## Privacy and publication
Only aggregate results and source hashes/row counts may be published. Do not release respondent rows, individual scores, fitted artifacts or attempt reidentification. The demo remains synthetic. Results cannot be used to guide patient care; clinical collaboration, Brazilian independent validation, governance and regulatory review remain necessary.

## Advanced experiment
The original protocol is retained for reproducibility. See [advanced research protocol](nhanes-advanced.md) for the separate v2 experiment, new development split and first-use 2021–2023 holdout. The old 2017–2018 results were inspected before v2 design, so reuse is exploratory.
