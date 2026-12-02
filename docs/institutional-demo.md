# Institutional demonstration guide

## Goal

Show a reproducible research pipeline for laboratory data processing and explainable statistical modeling. Request clinical collaborators and a governance review, not clinical adoption.

## Suggested walkthrough (5–8 minutes)

1. Open the dashboard at http://127.0.0.1:8000. Explain the research-only banner and the separation of data standardization, features, model evaluation and future clinical validation.
2. Open Biomarcadores e histórico. Choose an artificial case and an analyte. Show four historical collections, normalized units and derived features. No real laboratory report is required or accepted.
3. Open Laudos e extração. Download the artificial PDF, compare embedded text and local OCR, inspect source coordinates and review verification results. If OCR is blocked, explain the fail-closed behavior. Confirm the synthetic text fixture to display normalization.
4. Open Modelos e evidências. Compare the transverse and longitudinal configurations on the artificial test cohort. Show ROC, precision–recall and calibration curves. Select XGBoost to view native TreeSHAP importance and its additivity residual.
5. Download the report. Explain that all metrics are from an arbitrary simulated outcome and cannot support clinical claims.
6. Open Metodologia. Request support for a prespecified clinical research question, clinical review, ethics and legal assessment, authorized data and independent validation.

## Before presenting

- Install the demo extra and run automated tests; verify that the dashboard and all routes load.
- Run locally, bind to loopback, and use only built-in fictional cases. Do not upload or paste actual patient records.
- The startup benchmark may take time on some computers. Start the local server before the meeting.
- Do not describe synthetic scores as clinical accuracy or imply that the system is approved for patient care.

## Boundaries

No public deployment, authentication, databases, patient data ingestion, clinical safety thresholds, diagnostic recommendations or patient-specific probabilities. These require separate engineering, clinical and regulatory review.
