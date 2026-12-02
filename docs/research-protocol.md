# Research protocol (draft)

## Intended scope
Retrospective methodological research, initially structured laboratory observations and a synthetic endpoint. No patient-level clinical use. The first real endpoint, population, index time, prediction horizon, label ascertainment, and exclusions must be prespecified with clinical collaborators before training.

## Evaluation plan
- Establish statistical and guideline-based comparators; add gradient boosting and other candidates only when justified.
- Define cohort and assess data quality, missingness, selection bias, label validity and temporal leakage.
- Partition by patient and by time; use institution-disjoint external validation.
- Fit transformations and tune hyperparameters within training partitions; keep calibration and final testing disjoint. Use grouped nested cross-validation where appropriate.
- Evaluate AUROC, average precision, calibration curve/intercept/slope, Brier score, clinically selected sensitivity and specificity, uncertainty intervals, and decision curve analysis.
- Evaluate subgroup and site performance and abstention on unsupported populations; select thresholds with clinicians before final testing.
- Report according to TRIPOD+AI. No model is clinically validated by synthetic data.
- Perform prospective silent validation and obtain relevant approvals before clinical deployment.

## Known limitations of v0.1.0
The synthetic benchmark is a smoke test, not a proxy for disease prevalence or clinical performance. It uses one held-out patient-disjoint split; no hyperparameter search, calibration fitting, confidence intervals, SHAP, or external validation is implemented. Only two explicitly coded mass-concentration measurements are supported. The research package is not a production service.

## References
- Collins et al. TRIPOD+AI. BMJ 2024;385:e078378. https://doi.org/10.1136/bmj-2023-078378
- LOINC: https://loinc.org/
- UCUM: https://ucum.org/
