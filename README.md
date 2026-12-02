# Biomarker Predictive Modeling

**An experimental framework for explainable, laboratory-based clinical prediction research.**

Version 0.6.0 | Research software | Python 3.11+

> **Research only.** No model in this repository has been clinically validated. Do not use it for diagnosis, triage, treatment or patient care. The web demonstration uses artificial data only. A separate NHANES public-data research experiment is available; its execution status and aggregate results are tracked in GitHub Actions.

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

### 20. References and citation

- Collins et al. TRIPOD+AI, BMJ 2024;385:e078378. https://doi.org/10.1136/bmj-2023-078378
- LOINC terminology: https://loinc.org/
- Unified Code for Units of Measure: https://ucum.org/
- See [research protocol](docs/research-protocol.md), [data governance](docs/data-governance.md), and [CITATION.cff](CITATION.cff).

No third-party patient data or clinical model weights are distributed. No software license has been selected yet.
