# Biomarker Predictive Modeling

**An experimental framework for explainable, laboratory-based clinical prediction research.**

Version 0.2.0 | Research software | Python 3.11+

> **Research only.** No model in this repository has been clinically validated. Do not use it for diagnosis, triage, treatment or patient care. All included experiments use artificial data and artificial outcomes.

## Part I — Scientific overview

### 1. Motivation

Laboratory results contain quantitative signals that may support clinical research, but results differ across laboratories, units, analytical methods and reference intervals. Language models alone are not reliable numerical inference engines. This project investigates a modular approach that separates validated data processing, statistical inference and, in future work, evidence-grounded clinical communication.

### 2. Research question

Can explicit biomarker standardization and derived features improve the discrimination and calibration of prespecified prediction models compared with simple statistical baselines?

The intended contribution is a reproducible framework, not a claim of novel diagnostic algorithms or superior clinical accuracy. Real endpoints, populations, index times and validation criteria must be defined with clinical collaborators.

### 3. Proposed methodology

1. Accept structured quantitative laboratory observations; future document extraction will preserve source provenance.
2. Validate terminology, measurement units and reference intervals against a versioned catalog.
3. Construct fixed-schema features, preserving missingness and original measurements.
4. Compare logistic regression and gradient boosting; assess raw versus engineered features.
5. Fit probability calibration on independent patient groups and measure on a separate held-out test set.
6. In future work, evaluate external cohorts, subgroup performance, explanation stability, clinical utility and evidence retrieval.

### 4. Potential applications

Research into hematological, metabolic and renal patterns, longitudinal biomarker changes, and decision support for qualified clinicians. These are prospective research directions, not supported clinical indications. The initial feature catalog covers selected hematology and glucose measurements only.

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

The current implementation is a modular Python research library, not a deployed clinical service. OCR, production APIs, RAG, SHAP, multi-tenant infrastructure and clinical safety rules are future modules.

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

This is a curated subset, not a complete LOINC/UCUM implementation. No automatic inference of specimen, assay, fasting state, or conversion across mass/molar LOINC concepts is performed.

### 11. Evaluation protocol

One synthetic index panel per patient; independent training, calibration and test sets. Models are fitted only on training groups. Calibration is fitted only on calibration groups. Raw and engineered feature configurations use identical splits. Report average precision, ROC-AUC and Brier score, with cohort sizes and prevalence. This is a demonstration, not a formal clinical validation or statistical superiority test. No tuning on test results.

### 12. Repository layout

```text
src/biomarker_modeling/
  observations.py       # immutable observation contract
  normalization.py      # versioned curated catalog
  features.py           # reference interval positioning
  panel.py              # panel validation and feature construction
  panel_benchmark.py    # integrated synthetic benchmark
  benchmark.py          # original baseline smoke test
tests/                  # unit and integration tests
docs/                   # scientific protocol and governance
.github/workflows/      # automated testing
CITATION.cff            # academic citation metadata
```

### 13. Roadmap

- [x] Research package and CI
- [x] Curated terminology and panel feature extraction
- [x] Integrated synthetic benchmark with held-out calibration
- [ ] Authorized dataset adapters and cohort specification
- [ ] Longitudinal features and external validation
- [ ] Additional model families and SHAP evaluation
- [ ] Document extraction with verified provenance
- [ ] Clinical safety and evidence modules
- [ ] Research API, deployment controls and prospective evaluation

### 14. References and citation

- Collins et al. TRIPOD+AI, BMJ 2024;385:e078378. https://doi.org/10.1136/bmj-2023-078378
- LOINC terminology: https://loinc.org/
- Unified Code for Units of Measure: https://ucum.org/
- See [research protocol](docs/research-protocol.md), [data governance](docs/data-governance.md), and [CITATION.cff](CITATION.cff).

No third-party patient data or clinical model weights are distributed. No software license has been selected yet.
