# V7c — Adaptive availability experts and nested stability

Same outcomes, data, cohort eligibility and partition roles as V7a/V7b; all historical holdouts inspected and exploratory. No new data, outcomes or patient-level output.

- Matched six-model fixed OOF ensemble reference, sigmoid calibration and independent thresholds.
- Nested grouped cross-validation inside fit partition: three outer folds, three inner folds. For NHANES split by survey cycle; for hospital tasks use recorded groups. Inner comparison of nine family/feature-arm combinations (CatBoost, XGBoost, LightGBM x original, engineered, stable-selected). Stable selection inside each inner fit; two-group fallback uses two folds. Score mean of per-validation-fold AUC/AP utility minus half its standard deviation; NHANES utility averaged across cycles in each fold. This is a stability heuristic, not a guarantee of transfer to a new hospital. Choose top three, convex OOF weights; outer evaluation of this procedure, final selection/refit within fit partition. Two seeds in outer refits, three in final refit (inner OOF single seed), so outer estimate is not exact for final three-seed model. No test selection.
- Compare sigmoid, isotonic and regularized beta calibration using grouped CV on separate calibration partition, choose minimum weighted log loss and refit on calibration. Beta calibration is unconstrained and may not preserve ranking. Threshold and conformal quantile use separate partitions. No clinical operating threshold claims.
- Diabetes availability routing: full cohort has all/no HbA1c experts; fasting cohort has all/no HbA1c/no fasting/neither. Experts trained on full fit cohort with respective raw feature schema, engineered features recomputed after block exclusion. Route only on availability of HbA1c and fasting glucose. Each expert's calibration and threshold estimated on full development partitions with matching reduced feature schema, not only naturally missing rows. Report natural route counts and simulated missingness stress vs masked fixed reference. No assumption that synthetic masking represents natural missingness.
- Paired intervals against fixed reference for fixed-schema nested ensemble; routed model descriptive only. No claim of independent clinical validation; no formal survey inference or clinical safety.
- TabPFN/TabICL remain gated on compatible licensed local checkpoints. No new autoencoder complexity; V7b negative transfer motivates stability-first selection. Other existing outcomes unchanged.

## Run
`python -m pip install -e ".[research,boosting,advanced,dev]"`
`python -m biomarker_modeling.experts_v7c --task diabetes_fasting`
Other tasks: diabetes_full, sepsis, readmission. Sepsis uses existing public S3 files downloaded as in workflow. Results pending.
