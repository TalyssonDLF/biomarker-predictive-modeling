# Biomarker Predictive Modeling

**An experimental framework for explainable, laboratory-based clinical prediction research.**

Version 0.6.0 | Research software | Python 3.11+

> **Research only.** No model in this repository has been clinically validated. Do not use it for diagnosis, triage, treatment or patient care. The web demonstration uses artificial data only. A separate NHANES public-data research experiment is available; its verified aggregate results are documented in [Empirical results](#20-empirical-results--nhanes-public-data-benchmarks), with full execution logs in GitHub Actions.

## Part I — Scientific overview

### 1. Motivation

Laboratory results contain quantitative signals that may support clinical research, but results differ across laboratories, units, analytical methods and reference intervals. Language models alone are not reliable numerical inference engines. This project investigates a modular approach that separates validated data processing, statistical inference and, in future work, evidence-grounded clinical communication.

### 2. Research question

Can explicit biomarker standardization and derived features improve the discrimination and calibration of prespecified prediction models compared with simple statistical baselines?

The intended contribution is a reproducible framework, not a claim of novel diagnostic algorithms or superior clinical accuracy. Real endpoints, populations, index times and validation criteria must be defined with clinical collaborators.

### 3. Proposed methodology

1. Accept structured quantitative laboratory observations; controlled synthetic PDF extraction preserves row-level source provenance.
2. Validate terminology, measurement units and reference intervals against a versioned catalog.
3. Construct fixed-schema features, preserving missingness and original measurements.
4. Compare logistic regression and gradient boosting; assess raw versus engineered features. Optional CatBoost, XGBoost and LightGBM backends are available.
5. Fit probability calibration on independent patient groups and measure on a separate held-out test set.
6. Use as-of-index longitudinal features and grouped cross-validation; in future work, evaluate external cohorts, subgroup performance, explanation stability, clinical utility and evidence retrieval.

### 4. Potential applications

Research into hematological, metabolic and renal patterns, longitudinal biomarker changes, and decision support for qualified clinicians. These are prospective research directions, not supported clinical indications. The current catalog covers 17 selected hematological, metabolic, renal and hepatic measurements.

### 5. Limitations and ethics

Synthetic endpoints do not correspond to diseases; benchmark scores must never be reported as clinical accuracy. Reference intervals are not diagnostic thresholds. Derived ratios are mathematical research features, not diagnoses. Real-data work requires authorized datasets, clinical collaboration, privacy and ethics review, temporal and external validation, and appropriate regulatory assessment before any clinical use.

## Part II — Technical documentation

### 6. Architecture

```mermaid
flowchart LR
    A[Structured observations] --> B[Validation and provenance]
    B --> C[Versioned LOINC / UCUM subset]
    C --> D[Fixed-schema panel features]
    D --> E[Patient-disjoint partitions]
    E --> F[Baseline and GBDT]
    F --> G[Independent sigmoid calibration]
    G --> H[Held-out evaluation]
    B --> I[Reject invalid inputs]
```

The implementation includes a modular research library, aggregate TreeSHAP explanations and a local read-only FastAPI demonstration. Controlled PDF and local OCR extraction are included; general document ingestion, production APIs, RAG, multi-tenant infrastructure and clinical safety rules remain future work.

### 7. Installation

```sh
git clone https://github.com/TalyssonDLF/biomarker-predictive-modeling.git
cd biomarker-predictive-modeling
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest
```

### 8. Reproduce experiments

```sh
python -m biomarker_modeling.benchmark
python -m biomarker_modeling.panel_benchmark
python -m biomarker_modeling.grouped_evaluation
# Optional model families:
python -m pip install -e ".[boosting]"
python -m biomarker_modeling.grouped_evaluation --extended
```

The first experiment is the original arbitrary-feature smoke test. The second generates artificial laboratory panels, runs them through the real normalization and feature pipeline, compares raw and engineered feature sets, and reports calibrated and uncalibrated metrics. Both emit JSON; neither exposes disease predictions.

### 9. Example: structured laboratory panel

```python
from biomarker_modeling.observations import Observation
from biomarker_modeling.panel import ResearchPanel, extract_features

panel = ResearchPanel(
    patient_id="synthetic-001",
    panel_id="synthetic-panel-001",
    observations=(
        Observation("718-7", 130, "g/L", "synthetic-source-1"),
        Observation("787-2", 82, "fL", "synthetic-source-2"),
        Observation("789-8", 4.6, "10*6/uL", "synthetic-source-3"),
    ),
)
features = extract_features(panel)
print(features)
```

Duplicate analytes, unsupported code/unit combinations and invalid quantities are rejected. Missing measurements remain missing. Ratios are computed only when their required components are present and mathematically valid. All observations in a panel must represent the same collection context; this is a caller contract, not verified by the current schema.

### 10. Terminology coverage

| LOINC | Measurement | Canonical unit |
| --- | --- | --- |
| 2345-7 | Glucose, serum/plasma, mass concentration | mg/dL |
| 718-7 | Hemoglobin, blood | g/dL |
| 787-2 | MCV, automated | fL |
| 789-8 | Erythrocytes, automated | 10*6/uL |
| 751-8 | Neutrophils, automated absolute count | 10*3/uL |
| 731-0 | Lymphocytes, automated absolute count | 10*3/uL |
| 777-3 | Platelets, automated absolute count | 10*3/uL |
| 2160-0 | creatinine | mg/dL |
| 3094-0 | bun | mg/dL |
| 2951-2 | sodium | mmol/L |
| 2823-3 | potassium | mmol/L |
| 1742-6 | alt | U/L |
| 1920-8 | ast | U/L |
| 2571-8 | triglycerides | mg/dL |
| 2093-3 | total cholesterol | mg/dL |
| 2085-9 | hdl cholesterol | mg/dL |
| 4548-4 | hba1c | % |

This is a curated subset, not a complete LOINC/UCUM implementation. No automatic inference of specimen, assay, fasting state, or conversion across mass/molar LOINC concepts is performed.

### 11. Longitudinal features and dataset interchange

The current catalog yields 17 raw measurements and 23 derived attributes (17 interval positions and 6 ratios/differences). The separate longitudinal engine adds 85 fixed-schema attributes (latest, previous, delta, elapsed days and delta/day per measurement). It excludes observations collected or made available after the index timestamp; mixed-patient histories and ambiguous equal-time observations are rejected. Comparability of assay methods must be established by the caller. A separate artificial trajectory experiment compares cross-sectional features against the combined 125-feature schema on the same patient-disjoint split.

The streaming JSONL adapter accepts synthetic identifiers only and rejects unknown fields. See [dataset contract](docs/dataset-contract.md). It remains synthetic-only. A separate research-only NHANES adapter does not use this synthetic contract.

### 12. Evaluation protocol

One synthetic index panel per patient; independent training, calibration and test sets. Models are fitted only on training groups. Calibration is fitted only on calibration groups. Raw and engineered feature configurations use identical splits. Report average precision, ROC-AUC and Brier score, with cohort sizes and prevalence. This is a demonstration, not a formal clinical validation or statistical superiority test. No tuning on test results.

Grouped evaluation also uses outer StratifiedGroupKFold and a separate inner calibration partition. It reports each fold and the mean and descriptive fold SD, not confidence intervals. No hyperparameter tuning is performed. The grouped experiment uses cross-sectional artificial panels, not longitudinal features.

### 13. Repository layout

```text
src/biomarker_modeling/
  observations.py       # immutable observation contract
  normalization.py      # versioned curated catalog
  features.py           # reference interval positioning
  panel.py              # panel validation and feature construction
  panel_benchmark.py    # integrated synthetic benchmark
  benchmark.py          # original baseline smoke test
  longitudinal.py       # as-of-index temporal features
  dataset_adapter.py    # synthetic JSONL reader
  model_registry.py     # optional CPU boosting backends
  grouped_evaluation.py # grouped CV + independent calibration
  longitudinal_benchmark.py # artificial trajectory experiment
  explainability.py     # native XGBoost TreeSHAP
  reporting.py          # aggregate HTML/JSON reports
  demo_data.py          # six independent artificial cases
  demo_api.py           # read-only FastAPI demo
  document_engine.py    # controlled PDF extraction, OCR and verification
  nhanes.py             # public survey research adapter and benchmark
  nhanes_advanced.py    # tuning, ensemble, threshold audit and fresh temporal evaluation
  web/                  # responsive Portuguese dashboard
tests/                  # unit and integration tests
docs/                   # scientific protocol and governance
.github/workflows/      # automated testing
CITATION.cff            # academic citation metadata
```

### 14. Roadmap

- [x] Research package and CI
- [x] Curated terminology and panel feature extraction
- [x] Integrated synthetic benchmark with held-out calibration
- [x] Public NHANES research adapter and prespecified cross-sectional endpoint
- [ ] Restricted cohort adapters and independent Brazilian validation
- [x] As-of-index longitudinal feature construction
- [x] Synthetic JSONL interchange adapter
- [x] Grouped cross-validation with inner calibration
- [x] Optional CatBoost, XGBoost and LightGBM
- [ ] External validation
- [x] Native XGBoost TreeSHAP (aggregate raw-margin contributions)
- [x] Artificial longitudinal model experiment
- [x] Standalone HTML and JSON research reports
- [ ] Additional explanation validation and model families
- [x] Controlled synthetic PDF extraction and local OCR with source provenance
- [ ] General document ingestion, heterogeneous template evaluation and manual correction
- [ ] Clinical safety and evidence modules
- [x] Local read-only research API and institutional demonstration
- [ ] Production deployment controls and prospective evaluation

### 15. Scientific reports and explainability

Run the synthetic longitudinal experiment and generate a standalone report:

```sh
python -m biomarker_modeling.reporting --patients 1000
# Include native XGBoost TreeSHAP (install the boosting extra first):
python -m biomarker_modeling.reporting --extended --patients 1000
```

Outputs: `artifacts/research-report/report.html` and `report.json`. The report includes ROC, precision–recall and calibration curves, raw/calibrated metrics and optional mean absolute TreeSHAP contributions from held-out artificial panels. TreeSHAP values explain uncalibrated model log-odds, not clinical causality or calibrated probabilities; additivity is checked. The artificial endpoint is deliberately generated from latent simulated trajectories. Any apparent longitudinal improvement is not clinical evidence. The cross-sectional grouped experiment remains separate.

### 16. Institutional demonstration (v0.6.0)

The Portuguese dashboard demonstrates the actual research pipeline without accepting patient data. It includes six independently generated fictional cases, normalized observations and their provenance, four historical panels per case, derived and longitudinal features, and an aggregate synthetic benchmark of 500 artificial subjects. The benchmark compares two feature schemas with logistic regression, histogram gradient boosting and XGBoost; the model registry additionally supports CatBoost and LightGBM in separate grouped experiments. The dashboard displays actual computed curves, calibrated metrics and XGBoost TreeSHAP summaries. It never produces individual disease predictions.

#### Run locally

```sh
python -m pip install -e ".[dev,demo]"
python -m uvicorn biomarker_modeling.demo_api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ for the dashboard or http://127.0.0.1:8000/docs for the OpenAPI interface. A fixed benchmark is computed once during application startup; subsequent requests read the in-memory result. No external APIs or database are needed.

For scanned PDF extraction, install the local Tesseract executable with English language data and ensure it is available on PATH. Without it, the scanned fixture is explicitly blocked; embedded text extraction remains available. Docker and CI include Tesseract.

#### Docker

```sh
docker build -t biomarker-research-demo .
docker run --rm -p 127.0.0.1:8000:8000 biomarker-research-demo
```

#### API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /api/health | Readiness and version |
| GET | /api/overview | Feature and experiment metadata |
| GET | /api/cases | List fictional cases |
| GET | /api/cases/{case_id} | Normalized history and features |
| GET | /api/experiment | Aggregate metrics, curves and explanations |
| GET | /api/experiment/report | Download HTML research report |
| GET | /api/documents | List controlled synthetic documents |
| GET | /api/documents/{kind}/pdf | Download original synthetic PDF |
| GET | /api/documents/{kind}/inspection | Parsed rows, source bounding boxes and verification |
| GET | /api/documents/{kind}/normalized | Verified synthetic normalization; 409 if blocked |

The API is local and read-only: no patient data ingestion, persistence, user accounts, authentication, or production inference. The dashboard and API share the same origin. Do not expose this prototype publicly. See [institutional demo guide](docs/institutional-demo.md).

### 17. Document intelligence (v0.6.0)

The dashboard includes a document module with two controlled fixtures: a text-based PDF and an image-only PDF. PyMuPDF extracts embedded text or renders a page for local Tesseract OCR. The deterministic parser accepts only a fixed five-field grammar and the curated code/unit combinations. Each row carries page number, PDF-point bounding box where available, captured text and OCR confidence when applicable. SHA-256 identifies the exact PDF bytes. Exact comparison against known fixture truth gates the normalization preview; missing, ambiguous or inconsistent rows block it. The UI offers a review acknowledgment before revealing the preview; it is not an audited clinical approval. No files can be uploaded, and no external model service is used.

This is a controlled-template experiment, not general laboratory OCR validation. OCR errors are expected and never silently corrected. The document module does not train or infer disease predictions. See [document extraction protocol](docs/document-extraction.md).

### 18. Public-data training experiment: NHANES

The separate research pipeline downloads official public CDC XPT files for 2015–2016 and 2017–2018. It learns a cross-sectional association with DIQ010 (self-reported history of professional diagnosis of diabetes), not incident diabetes or undiagnosed disease. It uses 2015–2016 for model fitting and independent calibration, and 2017–2018 as a fixed temporal holdout. Demographic and HbA1c baselines are compared with lab feature sets with and without HbA1c. Glucose and triglycerides are omitted to avoid mixing nonreference serum measurements and fasting subsample weights. Five model families can be evaluated; MEC-weighted metrics are descriptive point estimates, not complex-survey inference. No individual predictions or trained weights are distributed.

```sh
python -m pip install -e ".[research,boosting,dev]"
python -m biomarker_modeling.nhanes --extended
```

This command downloads public data into ignored local storage and produces only aggregate JSON at `artifacts/nhanes/report.json`. The dedicated [NHANES workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/workflows/nhanes.yml) also runs the experiment and publishes aggregate results if successful. Results are not assumed until the workflow completes. The synthetic dashboard is unchanged. See [NHANES research protocol](docs/nhanes-research.md) for sources, eligibility, ethics and limitations.

### 19. Advanced NHANES experiment (research protocol v2)

The original experiment completed successfully ([run 46922252767](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46922252767)). The best weighted ROC-AUC was 0.942379 (CatBoost); this is not accuracy. The advanced experiment adds two model families (spline logistic regression and Extra Trees), bounded three-fold hyperparameter search using weighted out-of-fold average precision, and a top-three equal-weight soft-voting ensemble. Models, calibrators and thresholds are frozen using distinct 2015–2016 development partitions (70/15/15). The previously examined 2017–2018 cycle is an exploratory comparison only. August 2021–August 2023 is a first-use temporal evaluation; its phlebotomy weights (WTPH2YR) are used rather than MEC weights.

Metrics include accuracy, balanced accuracy, sensitivity, specificity, precision, NPV, F1, confusion matrices, ROC-AUC, average precision and Brier score. Three prespecified operating points are evaluated: fixed 0.5, maximum balanced accuracy on the independent threshold subset, and highest threshold achieving at least 90% development sensitivity. Subgroup metrics by recorded sex and age, approximate 95% masked-PSU rescaled bootstrap intervals, and paired metric differences versus the age/sex/HbA1c baseline are included. These intervals are exploratory, not formal complex-survey domain inference or clinical guarantees. No optimization on either test cycle.

```sh
python -m pip install -e ".[research,boosting,dev]"
python -m biomarker_modeling.nhanes_advanced --extended --bootstrap 200
```

Outputs aggregate JSON only. See [advanced research protocol](docs/nhanes-advanced.md) and [workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/workflows/nhanes-v2.yml). The clinical endpoint and synthetic-only dashboard restrictions are unchanged.

### 20. Empirical results — NHANES public-data benchmarks

**Verified on December 2, 2026.** Both research workflows completed successfully. All results below are extracted from their recorded execution logs, using calibrated probabilities and the applicable survey weights for descriptive point estimates.

**Endpoint:** self-reported history of clinician-diagnosed diabetes (DIQ010). These results do not establish diagnostic accuracy for undiagnosed diabetes, future disease incidence, clinical utility or generalization to Brazilian patients.

#### Cohort and evaluation design

| NHANES cycle | Eligible participants | Role |
| --- | ---: | --- |
| 2015–2016 | 5,087 | Development; original experiment: 3,815 fit / 1,272 calibration; advanced experiment: 70/15/15 fit, calibration and threshold selection |
| 2017–2018 | 4,868 | Original temporal holdout; exploratory reuse in v2 |
| 2021–2023 | 5,576 | First-use temporal holdout in v2 |
| **Total** | **15,531** | Unique participants across the three survey cycles |

#### Advanced experiment — 2021–2023 first-use temporal holdout

- Highest ROC-AUC: **95.51%** (top-three soft voting).
- Highest conventional accuracy at the balanced operating point: **93.23%** (age/sex/HbA1c logistic reference).
- Highest balanced accuracy: **88.74%** (Extra Trees).
- Highest sensitivity at this operating point: **92.87%** (histogram gradient boosting).
- Highest average precision: **83.37%** (CatBoost), which also had the lowest Brier score (0.04094).

**Full laboratory features including HbA1c, plus reference baseline**

| Model | ROC-AUC ↑ | Accuracy ↑ | Balanced accuracy ↑ | Sensitivity ↑ | Specificity ↑ | Average precision ↑ | F1 ↑ | Brier ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top-3 soft voting | 95.51% | 84.26% | 87.78% | 92.41% | 83.15% | 83.25% | 58.59% | 0.04136 |
| Extra Trees | 95.35% | 90.79% | 88.74% | 86.04% | 91.44% | 82.17% | 69.25% | 0.04231 |
| Histogram gradient boosting | 95.32% | 82.26% | 86.84% | 92.87% | 80.81% | 82.24% | 55.79% | 0.04265 |
| XGBoost | 95.31% | 85.21% | 87.57% | 90.69% | 84.45% | 82.75% | 59.63% | 0.04261 |
| CatBoost | 95.30% | 85.33% | 88.08% | 91.71% | 84.46% | 83.37% | 60.10% | 0.04094 |
| LightGBM | 95.27% | 84.86% | 87.52% | 91.01% | 84.02% | 82.66% | 59.17% | 0.04263 |
| Logistic regression | 94.33% | 82.08% | 86.07% | 91.34% | 80.81% | 78.31% | 55.12% | 0.04626 |
| Spline logistic regression | 94.20% | 86.49% | 88.07% | 90.15% | 85.99% | 81.21% | 61.66% | 0.04460 |
| Logistic regression (age, sex, HbA1c baseline) | 94.14% | 93.23% | 87.11% | 79.04% | 95.17% | 77.86% | 73.78% | 0.04664 |

**Laboratory features excluding HbA1c**

| Model | ROC-AUC ↑ | Accuracy ↑ | Balanced accuracy ↑ | Sensitivity ↑ | Specificity ↑ | Average precision ↑ | F1 ↑ | Brier ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 83.45% | 77.07% | 75.78% | 74.07% | 77.49% | 44.37% | 43.78% | 0.08650 |
| Top-3 soft voting | 83.23% | 74.47% | 75.02% | 75.74% | 74.30% | 44.04% | 41.69% | 0.08692 |
| CatBoost | 82.82% | 75.79% | 74.92% | 73.78% | 76.06% | 43.02% | 42.34% | 0.08767 |
| LightGBM | 82.82% | 73.88% | 74.69% | 75.75% | 73.63% | 43.19% | 41.14% | 0.08702 |
| Extra Trees | 82.71% | 77.07% | 75.17% | 72.67% | 77.68% | 39.96% | 43.31% | 0.08763 |
| Histogram gradient boosting | 82.57% | 76.51% | 74.69% | 72.30% | 77.09% | 42.41% | 42.59% | 0.08802 |
| Spline logistic regression | 81.01% | 81.63% | 72.26% | 59.93% | 84.60% | 40.65% | 44.01% | 0.08830 |
| Logistic regression | 80.94% | 74.61% | 73.75% | 72.61% | 74.89% | 37.91% | 40.80% | 0.08899 |

All classification metrics shown use each model's balanced threshold selected on the separate development threshold partition, not the test set. Other prespecified operating points (0.5 and development sensitivity target of 90%) and subgroup results are in the aggregate report. ROC-AUC is a ranking metric, not the percentage of correct classifications. Conventional accuracy can favor a majority-class classifier; sensitivity, specificity, balanced accuracy and predictive values should be interpreted together.

#### Advanced experiment — 2017–2018 exploratory comparison

**With HbA1c, plus reference baseline**

| Model | ROC-AUC ↑ | Accuracy ↑ | Balanced accuracy ↑ | Sensitivity ↑ | Specificity ↑ | Average precision ↑ | F1 ↑ | Brier ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | 94.55% | 86.31% | 87.82% | 89.79% | 85.84% | 82.78% | 61.18% | 0.04295 |
| Top-3 soft voting | 94.51% | 85.24% | 87.75% | 91.06% | 84.45% | 82.74% | 59.71% | 0.04290 |
| XGBoost | 94.45% | 86.14% | 87.44% | 89.16% | 85.73% | 82.17% | 60.71% | 0.04369 |
| LightGBM | 94.37% | 85.46% | 87.33% | 89.78% | 84.87% | 81.93% | 59.73% | 0.04400 |
| Histogram gradient boosting | 94.35% | 81.96% | 85.94% | 91.18% | 80.70% | 81.79% | 54.83% | 0.04392 |
| Extra Trees | 94.17% | 91.28% | 88.88% | 85.71% | 92.04% | 82.29% | 70.25% | 0.04320 |
| Logistic regression | 94.04% | 82.89% | 86.01% | 90.12% | 81.91% | 77.32% | 55.86% | 0.04719 |
| Logistic regression (age, sex, HbA1c baseline) | 93.83% | 92.85% | 85.99% | 76.96% | 95.02% | 76.33% | 72.12% | 0.04779 |
| Spline logistic regression | 93.70% | 86.40% | 87.21% | 88.28% | 86.15% | 77.86% | 60.93% | 0.04673 |

**Without HbA1c**

| Model | ROC-AUC ↑ | Accuracy ↑ | Balanced accuracy ↑ | Sensitivity ↑ | Specificity ↑ | Average precision ↑ | F1 ↑ | Brier ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Extra Trees | 83.49% | 78.11% | 75.83% | 72.83% | 78.83% | 42.78% | 44.42% | 0.08536 |
| CatBoost | 83.01% | 76.35% | 74.56% | 72.22% | 76.91% | 44.15% | 42.31% | 0.08648 |
| Top-3 soft voting | 82.92% | 74.81% | 75.83% | 77.18% | 74.48% | 44.40% | 42.39% | 0.08712 |
| Histogram gradient boosting | 82.55% | 76.31% | 74.54% | 72.21% | 76.87% | 43.68% | 42.26% | 0.08765 |
| LightGBM | 82.50% | 73.80% | 75.13% | 76.87% | 73.39% | 44.25% | 41.34% | 0.08700 |
| XGBoost | 82.44% | 76.95% | 74.88% | 72.17% | 77.60% | 43.79% | 42.92% | 0.08818 |
| Spline logistic regression | 81.80% | 81.12% | 73.14% | 62.64% | 83.64% | 39.65% | 44.35% | 0.08944 |
| Logistic regression | 80.82% | 76.55% | 73.85% | 70.29% | 77.40% | 41.28% | 41.86% | 0.08703 |

#### Original experiment — 2017–2018

**With HbA1c, plus reference baseline**

| Model | ROC-AUC ↑ | Average precision ↑ | Brier ↓ |
| --- | ---: | ---: | ---: |
| CatBoost | 94.24% | 80.74% | 0.04514 |
| LightGBM | 94.18% | 81.20% | 0.04476 |
| Logistic regression | 94.02% | 77.27% | 0.04803 |
| Histogram gradient boosting | 93.86% | 79.77% | 0.04596 |
| Logistic regression (age, sex, HbA1c baseline) | 93.83% | 76.33% | 0.04907 |
| XGBoost | 93.26% | 78.64% | 0.04802 |

**Without HbA1c, plus demographic baseline**

| Model | ROC-AUC ↑ | Average precision ↑ | Brier ↓ |
| --- | ---: | ---: | ---: |
| CatBoost | 81.64% | 41.27% | 0.08826 |
| LightGBM | 81.33% | 41.55% | 0.08807 |
| Logistic regression | 80.57% | 40.68% | 0.08750 |
| Histogram gradient boosting | 80.38% | 41.12% | 0.08854 |
| XGBoost | 79.76% | 38.33% | 0.09022 |
| Logistic regression (age, sex baseline) | 75.51% | 25.74% | 0.09694 |

The original protocol did not report threshold-dependent accuracy. CatBoost's ROC-AUC changed from 94.24% to 94.55% on the reused 2017–2018 cycle (approximately +0.32 percentage points based on unrounded values). The new 2021–2023 ensemble result of 95.51% is from a different population/time period, so its difference from the original 94.24% is not an isolated estimate of architectural improvement.

#### Reproducibility and interpretation

- [Original verified workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46922252767) — [aggregate report artifact](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46922252767/artifacts/15628048142).
- [Advanced verified workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46924564963) — [aggregate report artifact](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46924564963/artifacts/15630123609).
- Advanced workflow: six specific automated tests passed. Artifacts are subject to the workflow's 14-day retention policy; the commands above reproduce the experiment.
- The advanced report includes approximate 95% bootstrap intervals and paired differences versus the HbA1c reference. These were generated successfully but their numeric bounds are not reproduced here; statistical superiority has not been established. Comparisons across many candidates are descriptive and exploratory. No clinical deployment or individual risk estimates are supported.

### 21. Expanded research experiment (protocol v3)

A separate experiment expands the harmonized survey features with anthropometry, mean measured blood pressure, urinary albumin/creatinine, smoking and sedentary time, plus waist/height, SII, FIB-4, race-free CKD-EPI 2021 eGFR, UACR and pulse pressure. A distinct positive-fasting-weight cohort adds fasting glucose, insulin, triglycerides, HOMA-IR, TyG, TyG-BMI and TG/HDL. Compare original versus expanded feature schemas **on identical eligible cohorts**, with and without HbA1c. Family history is excluded from the harmonized model because MCQ300C was dropped in 2021–2023. Diet and non-comparable physical activity questionnaires need separate harmonization. Blood pressure and laboratory assay protocols differ by cycle. The 2021–2023 triglyceride mapping uses LBXTLG rather than the earlier LBXTR, per the CDC codebook; assay shifts are not silently corrected. The first v3 execution passed its ten unit tests but failed on that source-schema change; the corrected run subsequently completed successfully.

Optuna TPE performs bounded **nested** training-only tuning of histogram gradient boosting, CatBoost, XGBoost and LightGBM; cross-fitted predictions train a regularized logistic stacking model. Extra Trees and spline logistic regression are included. Optional CPU FT-style feature transformer and autoencoder/logistic baselines train within each fold, without pretrained weights. Independent development subsets calibrate probabilities, select thresholds and estimate split-conformal prediction sets. The report evaluates discrimination, classification, subgroup metrics, empirical prediction-set coverage, abstention proxies and missing-feature-block stress. Conformal coverage is not guaranteed under temporal shift or complex survey sampling.

2015–2016 remains development. 2013–2014 is an earlier, previously unused historical holdout (not prospective validation); 2021–2023 is exploratory reuse. No claim of improved performance until successful execution, and no claim of clinical validity. See [protocol v3](docs/nhanes-v3.md).

```sh
python -m pip install -e ".[research,boosting,advanced,dev]"
python -m biomarker_modeling.nhanes_v3 --trials 3
# Optional local neural models: install the neural extra (CPU wheel recommended).
python -m biomarker_modeling.nhanes_v3 --trials 3 --neural
```

[Automated v3 workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/workflows/nhanes-v3.yml). Aggregate results only. The corrected v3 workflow completed successfully; verified results are summarized below.

### 22. Additional models and separate exploratory endpoints

A separate [research extensions workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/workflows/nhanes-extensions.yml) compares Explainable Boosting Machine and TabNet against logistic regression and CatBoost on the expanded diabetes schema. It also evaluates family history in the comparable older cycles (2015–2016 fit and 2013–2014 historical test), with matched feature ablation. TabPFN has an optional **local checkpoint only** adapter; install a compatible package separately and provide a lawfully obtained checkpoint after reviewing its terms. No checkpoint is downloaded automatically or supplied; no TabPFN benchmark has been verified.

Separate binary research endpoints use questionnaire reports of previously diagnosed hypertension (BPQ020), weak/failing kidneys (KIQ022), coronary heart disease (MCQ160C), and any liver condition (MCQ160L). These are not clinical diagnostic gold standards or incident disease prediction. A separate low-hemoglobin proxy (<13 g/dL) is evaluated only among adult recorded males with eligible diabetes-survey data, excluding all CBC predictors; this is not a clinical anemia diagnosis. All models use disjoint fit/calibration/threshold/conformal subsets, with 2013–2014 historical and 2021–2023 exploratory evaluations. Rare endpoints can be suppressed. See [extension protocol](docs/nhanes-extensions.md).

```sh
# Install CPU PyTorch first; then:
python -m pip install -e ".[research,boosting,advanced,extensions,dev]"
python -m biomarker_modeling.research_extensions
```

Results are aggregate-only; the corrected workflow completed successfully. Dietary intake, harmonized physical activity beyond sitting, real longitudinal patient data and independent Brazilian clinical validation still require additional work and/or access authorization.

### 23. Verified v3 and extension results

Verified December 2, 2026: [v3 workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46927330163) (11 specific tests passed), [v3 aggregate artifact](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46927330163/artifacts/15632382270), [extension workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46927330119) and [extension aggregate artifact](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46927330119/artifacts/15632176946).

| v3 feature schema | 2013–2014 historical first-use: best weighted ROC-AUC | 2021–2023 exploratory reuse: best weighted ROC-AUC |
| --- | ---: | ---: |
| Original | 94.46% | 95.34% |
| Expanded | 95.13% | 96.19% |
| Expanded without HbA1c | 86.85% | 86.90% |
| Fasting original | 95.92% | 96.14% |
| Fasting expanded | 96.71% | **96.87%** |
| Fasting without HbA1c | 95.15% | 95.05% |

Full cohort sizes: 5,233 and 5,576; fasting subsets: 2,503 and 3,147, respectively. In distinct configurations, highest observed conventional accuracy was 96.10% (CatBoost, historical fasting-expanded), average precision 85.92% (stacking, exploratory fasting-expanded), sensitivity 96.86% (FT-style transformer, exploratory fasting without HbA1c), and balanced accuracy 90.65% (CatBoost, exploratory fasting-original). These are not simultaneous properties of one classifier. Accuracy uses the development-selected balanced threshold. ROC-AUC is not accuracy. The v3 confidence intervals have not yet been implemented.

Extension results on 2021–2023 (best observed ROC-AUC): diabetes history 95.71%, coronary disease history 86.45%, weak/failing kidneys history 83.63%, hypertension history 79.26%, male low-hemoglobin proxy 78.46%, liver-condition history 68.81%. Family-history ablation in 2013–2014: CatBoost increased from 94.68% to 95.25% ROC-AUC on matched participants. TabNet did not outperform CatBoost. All results are exploratory, not evidence of diagnostic accuracy, prospective risk or clinical utility.

### 24. Multi-cycle dataset expansion (protocol v4a)

The new [v4a protocol](docs/nhanes-v4a.md) prioritizes larger development data: six public cycles (2007–08, 2009–10, 2013–14, 2015–16, 2017–18, 2021–23) and two previously unused historical holdouts (2005–06 and 2011–12). Compare a 2015–16-only control and pooled development using identical core features and fixed model configurations on the same holdouts. Includes five-fold cycle-grouped OOF stacking, separate bounded multiobjective Optuna CatBoost tuning, equal-cycle calibration/threshold weights, and approximate paired bootstrap intervals for fixed CatBoost and stacking. The actual cohort sizes and performance require successful execution. This is a historical benchmark; assay changes and survey design remain limitations.

```sh
python -m pip install -e ".[research,boosting,advanced,dev]"
python -m biomarker_modeling.nhanes_multicycle --trials 12 --bootstrap 200
```

[Multi-cycle workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/workflows/nhanes-v4a.yml). Expanded fasting harmonization, larger search budgets, foundation models and independent clinical validation are not part of this first v4a experiment.

### 25. Verified v4a results — increased development data

[Successful v4a workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46930598612), [aggregate artifact](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46930598612/artifacts/15632618513). Eight specific tests passed. 41,058 eligible participants: 31,694 in development (19,013 fit), 9,364 reserved across 2005–06 and 2011–12. Single-cycle control: 5,087 development (3,052 fit). All eight matched models improved weighted ROC-AUC, average precision and Brier in both historical holdouts with and without HbA1c. Classification metrics did not all improve simultaneously.

| Model, with HbA1c | 2005–06 single | 2005–06 pooled | 2011–12 single | 2011–12 pooled |
| --- | ---: | ---: | ---: | ---: |
| Stacking | 93.85% | 94.74% | 94.81% | 95.72% |
| XGBoost | 93.00% | 94.68% | 94.73% | 95.71% |
| CatBoost | 93.38% | 94.44% | 94.67% | 95.42% |
| Histogram gradient boosting | 92.84% | 94.67% | 94.21% | 95.60% |

ROC-AUC, not accuracy. Matched participants and unchanged fixed learner settings within each comparison. Pooled stacking without HbA1c reached 87.02% ROC-AUC on 2011–12 (85.38% control). These comparisons include diversity and recalibration effects, not a pure causal sample-size effect. Paired intervals are in the aggregate artifact; no superiority claim without review.

### 26. Expanded multi-cycle research (protocol v4b)

Combine six-cycle development with harmonized anthropometry, blood pressure, urinary albumin/creatinine, smoking and derived indices. A separate positive-fasting-weight cohort adds fasting glucose, insulin, triglycerides and metabolic indices. Older cycles use historical file mappings; non-comparable sedentary-time variable excluded. Compare 23, 38 and 45 features (and no-HbA1c variants) on matched cohorts. Reserve 2003–04 as a new historical holdout, with 2005–06 and 2011–12 now exploratory. Fixed OOF stacking, separate 30-trial Pareto CatBoost searches, availability specialists with independent router calibration/thresholds/conformal sets, block-missingness stress and approximate paired intervals. See [protocol v4b](docs/nhanes-v4b.md). Results pending successful execution; no clinical inference or clinical validation.

```sh
python -m pip install -e ".[research,boosting,advanced,dev]"
python -m biomarker_modeling.nhanes_v4b --trials 30 --bootstrap 200
```

[Automated v4b workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/workflows/nhanes-v4b.yml).

### 27. Verified v4b results

[Successful v4b workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46932252992) (five specific tests passed), [aggregate artifact](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46932252992/artifacts/15634024412). Nine cycles: 45,526 full-cohort participants, 31,694 development (19,013 fit); fasting development 15,746 (9,445 fit). 2003–04 first-use historical test; 2005–06 and 2011–12 exploratory reuse.

| Fasting test cycle | Original stacking ROC-AUC | Expanded stacking ROC-AUC | Fasting expanded stacking ROC-AUC | Availability router ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| 2003–04 | 94.33% | 95.11% | 94.62% | 94.62% |
| 2005–06 | 94.90% | 95.41% | 96.03% | 96.03% |
| 2011–12 | 96.07% | 96.20% | 96.89% | 96.89% |

Best observed ROC-AUC 96.89% (router, exploratory 2011–12 fasting); balanced accuracy 92.57% (LightGBM, same cohort); conventional accuracy 95.33% (CatBoost Pareto, historical 2003–04 fasting). These are distinct classifiers. Removal of both glycemic blocks in the 2011–12 router stress reduced specificity to 41.46% despite 97.63% sensitivity; high sensitivity alone is not reliability. Paired intervals are approximate and available in the artifact; numerical bounds not reviewed. No clinical validity.

### 28. Robust experts and foundation models (protocol v4c)

New [v4c protocol](docs/nhanes-v4c.md): independent expert calibration and operating thresholds, nonnegative OOF weighted stacking, actual upstream TabM, 100-trial multiobjective CatBoost searches, documented 2005–06 creatinine correction and recomputed indices, assay-drift audit and insulin/triglyceride-exclusion sensitivity analysis, aggregate FP/FN analysis and missingness stress. All existing test cycles are exploratory reuse. Additional endpoint matrix evaluates core versus condition-specific features across six development cycles. Local checkpoint-only TabPFN and TabICL adapters require compatible packages, licensed weights and offline execution; not benchmarked in automated CI. Broader assay harmonization and independent clinical validation remain incomplete. No performance claim until execution is verified.

```sh
# Install CPU PyTorch first, then:
python -m pip install -e ".[research,boosting,advanced,tabm,dev]"
python -m biomarker_modeling.nhanes_v4c --trials 100
python -m biomarker_modeling.nhanes_v4c_endpoints --target hypertension_history
```

[Main v4c workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/workflows/nhanes-v4c.yml) and [endpoint matrix](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/workflows/nhanes-v4c-endpoints.yml).

### 29. Verified v4c results

[Main workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46933561644) (four tests passed), [aggregate artifact](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46933561644/artifacts/15637430984), [five successful endpoint jobs](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46933561636). Best observed v4c ROC-AUC 96.90% (soft vote, 2011–12 fasting); balanced accuracy 92.76% (XGBoost glucose-only schema, same cohort); conventional accuracy 95.62% (TabM, 2003–04 fasting). Distinct configurations, all exploratory reuse. In the 2011–12 fasting cohort, removal of both glycemic blocks: specificity 41.46% -> 83.04%, balanced accuracy 69.54% -> 81.49%, sensitivity 97.63% -> 79.94%, PPV 14.67% -> 32.70%. This is a trade-off, not clinical reliability.

| Specialized endpoint, 2011–12 | Best core ROC-AUC | Best specialized ROC-AUC |
| --- | ---: | ---: |
| Hypertension history | 79.48% | 83.78% |
| Weak/failing kidneys history | 76.09% | 78.52% |
| Coronary disease history | 88.51% | 88.73% |
| Liver condition history | 74.23% | 75.92% |
| Low hemoglobin proxy (adult recorded males) | 83.60% | 86.21% |

These are descriptive best-candidate results, not a paired statistical superiority test. No clinical validity; v4c paired intervals not produced.

### 30. V5a — External-source longitudinal and hospital outcomes

[External research protocol](docs/external-research-v5.md). Two separately trained public-source experiments: PhysioNet ICU Challenge 2012 A/B (24h/48h longitudinal biomarker summaries and in-hospital mortality, C reserved), and UCI Diabetes 130-US Hospitals (patient-grouped 30-day readmission, discharge-time features). No pooling with NHANES labels; these are new outcome models, not external validation of the same diabetes-history model. Fixed OOF weighted ensemble, disjoint calibration/threshold/conformal partitions, leakage tests and aggregate-only reports. Source access/license and limitations documented. Results pending successful execution.

```sh
python -m pip install -e ".[research,boosting,advanced,dev]"
python -m biomarker_modeling.external_research --dataset icu
python -m biomarker_modeling.external_research --dataset readmission
```

[External research workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/workflows/external-research-v5.yml). CDC linked mortality, MIMIC-IV demo and credentialed clinical databases remain separate planned integrations.

### 31. V5a first execution and sparse-feature correction

[Initial workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46939149340): readmission succeeded; ICU failed during Histogram Gradient Boosting binning after warnings about all-missing features. Both jobs passed three original tests. The ICU run produced no completed aggregate report; do not infer its performance. Added per-estimator, per-fold training-only removal of columns with fewer than two distinct finite observations, including all-missing columns; final fit feature lists reported. Regression tests cover empty/constant columns and grouped evaluation. The corrected workflow is pending verification.

[Verified UCI readmission report](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46939149340/artifacts/15639475365): 49,247 fit encounters, 19,703 test encounters, 2,256 positive test outcomes (11.45%). Same test cohort, patient-disjoint splits. Best baseline ROC-AUC 62.83% (CatBoost); discharge-feature CatBoost 63.67% (+0.84 percentage points); maximum balanced accuracy 59.42% (XGBoost). Always-negative accuracy 88.55% with zero sensitivity. Modest discrimination, no clinical utility claim. These are original execution metrics; corrected rerun may differ. No comparison with NHANES diabetes-history AUC as the outcomes differ.

### 32. References and citation

- Collins et al. TRIPOD+AI, BMJ 2024;385:e078378. https://doi.org/10.1136/bmj-2023-078378
- LOINC terminology: https://loinc.org/
- Unified Code for Units of Measure: https://ucum.org/
- See [research protocol](docs/research-protocol.md), [data governance](docs/data-governance.md), and [CITATION.cff](CITATION.cff).

No third-party patient data or clinical model weights are distributed. No software license has been selected yet.
