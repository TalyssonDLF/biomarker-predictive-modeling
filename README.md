# Biomarker Predictive Modeling

A research framework for reproducible, explainable laboratory-based clinical prediction.

**Research status: experimental (v0.1.0).** Not a medical device or a validated clinical decision support system. Do not use for diagnosis, treatment, triage or patient care. The included benchmark uses entirely synthetic data and cannot demonstrate clinical efficacy.

## Research question

Does explicit biomarker normalization and feature engineering improve prediction of a prespecified clinical outcome compared with conventional statistical baselines, under patient-disjoint and external validation?

## Architecture

```mermaid
flowchart LR
    A[Structured laboratory results] --> B[Validated data contract]
    B --> C[Curated terminology and units]
    C --> D[Feature construction]
    D --> E[Research model benchmark]
    E --> F[Discrimination and calibration metrics]
    B --> G[Reject unsupported observations]
```

Future modules: document extraction with provenance, longitudinal features, versioned clinical safety rules, explainability, evidence retrieval and clinician review. None is clinically validated.

## Quick start

Python 3.11 or 3.12.

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest
python -m biomarker_modeling.benchmark
```

The benchmark compares logistic regression with histogram gradient boosting on synthetic repeated observations. Patient groups are held out before fitting. It prints JSON metrics, not diagnostic predictions.

## Repository layout

- `src/biomarker_modeling/`: data contract, curated normalization and experimental benchmarking.
- `tests/`: unit tests and synthetic benchmark checks.
- `docs/research-protocol.md`: objectives, evaluation plan, limitations.
- `docs/data-governance.md`: data access and privacy constraints.
- `CITATION.cff`: software citation metadata.

## Scientific references

- Collins et al. TRIPOD+AI, BMJ 2024;385:e078378. https://doi.org/10.1136/bmj-2023-078378
- LOINC: https://loinc.org/
- UCUM: https://ucum.org/

No third-party clinical data or trained medical model is distributed. No software license has been selected yet.
