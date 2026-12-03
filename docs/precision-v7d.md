# V7d — Precision Refinement

No new endpoints or datasets. Same four configurations, eligibility and historical test cohorts as V7a–c. Other existing outcomes unchanged. All test evaluations exploratory reuse; no individual outputs, clinical validation or label modifications.

## Matched experiments

- Fixed six-family convex ensemble on original predictors (same folds, preprocessing and sigmoid calibration as V7a).
- Error-focused features: reuse V7b endpoint-specific transformations; append observed missingness fraction. Residual branch additionally sees the baseline score and its distance from 0.5. No label or ID used as feature.
- Hard Example Mining: within each outer training fold, cross-fit baseline predictors on three inner grouped folds. Assign each row weight proportional to 1 + 2 * |y - p|^2, normalized to mean 1 separately within each recorded class. Bounded emphasis avoids unbounded outlier weights or accidental shifts in class proportions. No deletion or correction of labels. Compare CatBoost on identical engineered features with uniform versus hard weights. Inner ensemble weights are fit on inner OOF, so inner residual scores are not fully independent of labels through the meta-weights; outer predictions for refinement candidates exclude all outer validation rows.
- Residual correction: fit regularized HGB regression to y - inner OOF baseline probability, using only engineered predictors, baseline score and distance from 0.5. Apply fixed half-strength probability correction and clip to [1e-6, 1-1e-6]. Not a causal model or clinical risk.
- Focal-loss ablation: matched MLP architecture, seed, preprocessing and training budget; gamma=0 gives BCE, gamma=2 focal modulation, no additional class alpha weighting. Train only on each outer fit partition and final development fit. No oversampling.
- Convex and Bayesian mixtures: use candidate outer OOF predictions, including reference OOF, to fit convex log-loss weights and TPE search (40 trials) on simplex-normalized weights maximizing mean AUC/AP. Keep convex weights when search does not improve development objective. The fixed reference weights are fit on pooled reference OOF, so the reference component of the meta-search is not nested; report development scores as optimistic, not an unbiased estimate of the final mixture. Choose champion on separate calibration partition before test scoring. Independent sigmoid calibration, threshold and conformal partition; paired conditional bootstrap intervals versus fixed reference.
- Label disagreement audit: count recorded positives with baseline score <=0.1 and recorded negatives >=0.9 in development; same aggregate audit for calibrated development-chosen champion in test. Suppress cells <20 or label denominator <100. Disagreement may reflect biological overlap, treatment, model error, recording or other factors; no conclusion about which labels are wrong. Test audit is descriptive, not training feedback.

## Reproduction

Install CPU PyTorch then `python -m pip install -e ".[research,boosting,advanced,dev]"`.
Run `python -m biomarker_modeling.precision_v7d --task diabetes_fasting --neural` (or diabetes_full, sepsis, readmission). Sepsis uses same S3 public data downloaded by workflow. Aggregate report only. TabPFN and TabICL still require licensed local checkpoints. No performance claim until verification.
