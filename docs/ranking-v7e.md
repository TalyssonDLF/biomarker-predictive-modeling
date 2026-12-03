# V7e — Ranking & Explainable Intelligence

No new data sources or outcomes. Extend the V7 accuracy investigation to the seven previously studied binary configurations beyond the four V7a–d.1 configurations: hypertension, kidney history, coronary history, liver history, low hemoglobin proxy in recorded adult males, 48-hour ICU in-hospital mortality and fixed 60-month mortality. Time-to-event survival is left unchanged, because its censoring-aware metrics require a separate protocol. All historical test cohorts already inspected; no independent clinical validation.

## Matched models

- Six-family fixed OOF convex reference, same original schema and grouped split as previous study where applicable.
- Regularized additive logistic spline model: training-only median imputation with missing indicators, min-max scaling with clipping and fixed degree-2 spline knots in [0,1]. Matched quantile GAM replaces min-max scaling with a training-only empirical quantile transform. No spline interaction terms.
- EBM with zero interactions vs five pairwise interactions (interpret-core, four bags, 500 rounds, 64 main bins and 16 interaction bins, learning rate .035). Training-only removal of uninformative columns. Report global term importance only, not individual attribution or fitted term curves. Fixed architecture budget, not hyperparameter search.
- Convex probability ensemble of all families, equal-rank ensemble, optimized rank mixture and correlation-regularized rank mixture. Each model score is transformed by an empirical CDF fitted on development OOF (midranks for ties, interpolation between observed scores, clipped outside support). No test-batch rank computation; predictions invariant to evaluation batch membership. Fit simplex weights by sampled pairwise logistic ranking surrogate with weighted positive/negative sampling. Diversity penalty 0.02 * a^T C a where C is the Gram matrix of centered normalized OOF rank scores; not independent residual correlation.
- Uncertainty-region gate: choose OOF balanced threshold of fixed ensemble; radius is 35th percentile of absolute margin. Fit separate rank weights for the near region if each class has at least 40 records, otherwise global fallback. Smoothly blend local and global rank scores using 1 - distance/radius clipped to [0,1]. Heuristic, not a measure of clinical safety or formal uncertainty.
- OOF rank transformations and ensemble weights reuse development OOF; reported test comparisons exploratory. Champion selected on separate calibration partition, sigmoid calibration, independent thresholds and conformal subset; paired intervals vs fixed reference. No statistical claim comparing unmatched protocols.

## Existing cohorts
Core tasks use existing V7 loader. Five additional NHANES binary endpoints use V4c endpoint eligibility, specialized schema and 2005/2011 test cycles; low-hemoglobin proxy excludes prior CBC feature block. ICU48 uses V6 temporal loader and tabular schema, A/B development, C previously inspected test; no new temporal neural network. Mortality60 uses V5b development and 2013 test, excludes unknown early-censored horizon status after partitions; no IPCW, not a survival model. No new outcomes or data sources.

## Run
`pip install -e ".[research,boosting,advanced,dev]" "interpret-core>=0.6,<1"` (CPU torch for ICU, lifelines for mortality).
`python -m biomarker_modeling.ranking_v7e --task diabetes_fasting`
See workflow matrix for all 11 configurations. Aggregate reports only. TabPFN/TabICL remain gated on licensed local checkpoints. Results pending CI.
