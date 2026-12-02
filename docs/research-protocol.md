# Research protocol (draft)

## Intended scope
Retrospective methodological research, initially structured laboratory observations and a synthetic endpoint. No patient-level clinical use. The first real endpoint, population, index time, prediction horizon, label ascertainment, and exclusions must be prespecified with clinical collaborators before training.

## Current experiment (v0.2.0)
The integrated benchmark generates one artificial index panel per patient, with arbitrary latent-factor outcomes and randomly missing measurements. Reference bounds are simulation constants, not clinical thresholds. Compare logistic regression and histogram gradient boosting using raw versus engineered features on the same split. Fit logistic recalibration on log-odds from an independent calibration partition. Report test average precision, ROC-AUC and Brier score before and after calibration. This does not demonstrate clinical efficacy or a statistically significant benefit of feature engineering. Keep the original benchmark as a smoke test.

## v0.3.0 extension
The cross-sectional synthetic benchmark now covers 17 measurements and 40 attributes. An outer StratifiedGroupKFold evaluation reserves independent inner calibration groups and reports fold-level metrics and descriptive fold SD. Optional CatBoost, XGBoost and LightGBM use fixed hyperparameters on CPU. A separate temporal feature engine excludes results collected or released after the index timestamp; longitudinal modeling remains future work. Synthetic JSONL interchange is not an authorized cohort adapter.

## Evaluation plan for real data
- Establish statistical and guideline-based comparators; add gradient boosting and other candidates only when justified.
- Define cohort and assess data quality, missingness, selection bias, label validity and temporal leakage.
- Partition by patient and by time; use institution-disjoint external validation.
- Fit transformations and tune hyperparameters within training partitions; keep calibration and final testing disjoint. Use grouped nested cross-validation where appropriate.
- Evaluate AUROC, average precision, calibration curve/intercept/slope, Brier score, clinically selected sensitivity and specificity, uncertainty intervals, and decision curve analysis.
- Evaluate subgroup and site performance and abstention on unsupported populations; select thresholds with clinicians before final testing.
- Report according to TRIPOD+AI. No model is clinically validated by synthetic data.
- Perform prospective silent validation and obtain relevant approvals before clinical deployment.

## Limitations
Seventeen explicitly coded measurements are supported. Panel co-collection is a caller contract; timing, specimen identity and analytical method are not independently verified. No actual patient data, medical endpoints, hyperparameter search, external validation, uncertainty intervals, SHAP, or clinical thresholds are implemented. No production service. Synthetic identifier prefixes are a developer guardrail, not an anonymization mechanism.

## References
- Collins et al. TRIPOD+AI. BMJ 2024;385:e078378. https://doi.org/10.1136/bmj-2023-078378
- LOINC: https://loinc.org/
- UCUM: https://ucum.org/

## v0.4.0 extension
A separate artificial trajectory cohort has one index per synthetic patient, with a prior panel and arbitrary outcome correlated with a simulated latent change. Compare cross-sectional and combined longitudinal features on the same independent training, calibration and test groups. Report ROC, precision-recall, calibration curves and Brier score; optionally compute held-out aggregate native XGBoost TreeSHAP contributions in raw log-odds and verify additivity. This designed simulation cannot demonstrate clinical utility, real-world temporal generalization or causal explanation. No external data or clinical endpoint is used.

## v0.5.0 institutional demonstration
A local read-only dashboard exposes the previously defined artificial experiments and six separate fictional trajectories with no disease labels. Demonstration cases are not the benchmark test cohort. The application exposes no individual risk prediction, clinical advice or data-upload endpoint. The benchmark is fixed at startup. Presentation to stakeholders is for research collaboration, not a claim of efficacy or readiness for assisted care.

## v0.6.0 extension
Controlled synthetic PDFs exercise embedded text and local Tesseract OCR, with source hashes, row coordinates, strict parsing and exact verification against artificial fixture truth. Any ambiguous or mismatched row blocks normalization. No heterogeneous documents, clinical accuracy claims, external file ingestion or audited clinical review are supported.

## Public-data research extension
See [NHANES research protocol](nhanes-research.md) for the prespecified retrospective cross-sectional experiment. It is distinct from the synthetic web demonstration. A successful execution is not evidence of clinical diagnostic validity or future risk prediction.
