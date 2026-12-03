# V7d.1 — Strength optimization and residual repair

No new outcomes, datasets or individual predictions. Same cohorts, partitions and historical exploratory test comparisons. Original V7d source and successful artifacts preserved.

## Repair

V7d run 47171260068 completed three tasks; sepsis failed while fitting HistGradientBoostingRegressor in residual branch with "window shape cannot be larger than input array shape". V7d.1 filters all-missing, nonfinite, constant and single-observed-value columns using the residual fit partition only; freezes identical mask for prediction. This addresses the likely binning cause without changing target, eligibility or timing. Regression tests include all-missing and singleton observed predictors, prediction schema and fit-only filtering. Real sepsis validation pending.

## Ablations

- Fixed reference, corrected V7d six-member convex and 40-trial Bayesian reference, and new expanded candidate mixtures. V7d reproduction is matched algorithmic control, not bitwise guarantee; residual filtering can affect predictions.
- Hard-example strength grid 0, 0.5, 1, 2, 4, 8; same CatBoost and inputs for every candidate; weights proportional to 1 + strength * abs(y - p)^2 then class-normalized. Labels retained unchanged. Weight ratio within a class bounded by 1 + strength.
- Residual correction grid 0.25, 0.5, 0.75, 1.0. Fit one regularized residual model per fold, compare correction coefficients on identical model outputs. Clip probabilities. Inner grouped cross-fit and outer refinement OOF retained.
- Retain matched BCE/focal MLP only for legacy reference and candidate comparison; no extra neural architectures. Two deterministic TPE runs (40 trials per seed, 80 total) search simplex weights; compare also convex solution and single-model vertices. Optimize mean outer-fold AUC/AP utility minus 0.25 times its standard deviation. Champion chosen on separate calibration partition. The fixed-reference OOF meta-weights and ensemble search reuse development OOF, so search scores remain optimistic.
- Paired conditional intervals for all candidates vs fixed baseline and direct comparisons: each hard strength vs uniform CatBoost; each alternative residual coefficient vs 0.5; expanded mixtures vs corrected V7d Bayesian comparator. Same participants. Multiple exploratory comparisons, no multiplicity correction; NHANES approximate survey PSU method, hospital grouped bootstrap.
- Independent sigmoid calibration, operating thresholds and conformal subset unchanged. Report discrimination, calibration and classification; never equate ROC-AUC with accuracy. Keep prior records unless a prespecified comparison demonstrates improvement. Historical holdouts already inspected; no independent clinical validation.

## Run

Install CPU PyTorch, then `python -m pip install -e ".[research,boosting,advanced,dev]"`.
`python -m biomarker_modeling.precision_v7d1 --task diabetes_fasting --neural`
Other tasks: diabetes_full, sepsis, readmission. Sepsis uses same S3 downloads as prior workflow. Other outcomes unchanged. TabPFN/TabICL checkpoints remain unavailable. Results pending CI.
