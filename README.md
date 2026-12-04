# Biomarker Predictive Modeling

**An experimental, reproducible framework for laboratory-based and longitudinal health-outcome research.**

Research protocol **V7f** | Python package **0.6.0** | Python 3.11+ | [GitHub Actions](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions)

> **Research only — not a medical device or a clinically validated model.** Do not use this software for diagnosis, screening, triage, treatment, discharge decisions or patient care. The web demonstration uses synthetic data only. Public-data experiments are separate offline research programs. No individual predictions, fitted clinical weights or source patient records are distributed.

## Contents

- [Scientific objective](#scientific-objective)
- [Architecture](#architecture)
- [Data and endpoints](#data-and-endpoints)
- [Verified empirical results](#verified-empirical-results)
- [V5b research protocol](#v5b-research-protocol)
- [V6 research protocol](#v6-research-protocol)
- [Installation and reproducibility](#installation-and-reproducibility)
- [Technical design](#technical-design)
- [Validation and limitations](#validation-and-limitations)
- [Repository guide](#repository-guide)
- [Roadmap](#roadmap)
- [References and attribution](#references-and-attribution)

## Scientific objective

Laboratory values are quantitative, time-dependent measurements, not isolated diagnoses. This project studies whether standardized biomarker features, explicit temporal context, calibrated statistical models and ensembles can improve outcome discrimination relative to simpler baselines. It separates deterministic data processing from statistical inference. Language-model interpretation, real clinical workflows and evidence retrieval are not implemented clinical functions.

There are three research tracks: (1) cross-sectional association with historical self-reported conditions in NHANES, (2) prediction of recorded hospital outcomes in separate public datasets, and (3) longitudinal population mortality linkage. These are different estimands and populations. A high ROC-AUC in one does not establish performance in another. A 99% ROC-AUC is not a validated performance target or a promise; improving generalization, error balance and calibration is the priority.

## Architecture

```mermaid
flowchart TD
    A[Curated structured observations / synthetic PDF] --> B[Validation, normalization, provenance]
    C[Public NHANES survey] --> D[Dataset-specific adapters and eligibility]
    E[PhysioNet ICU / UCI hospital encounters] --> D
    F[CDC linked mortality] --> D
    B --> G[Fixed-schema biomarker and temporal features]
    D --> G
    G --> H[Patient or record grouped partitions]
    H --> I[Tabular models / temporal networks / Cox survival]
    I --> J[OOF ensemble or independent models]
    J --> K[Independent calibration and threshold selection]
    K --> L[Held-out evaluation, uncertainty and error audit]
    L --> M[Aggregate reports only]
    B --> N[Synthetic-only local FastAPI demo]
```

No general patient-document upload or real-model clinical API is provided. Public source adapters use documented columns and source units; they do not automatically pass through the synthetic LOINC pipeline. The public benchmarks are not pooled across incompatible endpoints.

## Data and endpoints

| Source | Verified or published scale | Research target | Status |
| --- | ---: | --- | --- |
| Synthetic panels and trajectories | Generated locally | Artificial outcomes | Tested demonstration |
| NHANES, 2003–2023 | 45,526 eligible participants across nine cycles in V4b | Prior self-reported professional diabetes diagnosis; separate historical condition models | V4c verified |
| PhysioNet Challenge 2012 A/B | 8,000 ICU stays; 4,000 test | In-hospital death in stays of at least 48h | V5a verified |
| UCI Diabetes 130-US Hospitals | 101,766 published encounters before eligibility; 49,247 fit and 19,703 test in V5a | Recorded readmission <30 days after discharge | V5a verified |
| CDC 2019 Linked Mortality | Public NHANES linkage, follow-up through 2019 | All-cause mortality within 60 months, time-to-event | V5b verified |
| PhysioNet Sepsis 2019 | 40,336 published records, A/B | Shifted sepsis label at 12h | V6 and V7d.1 verified |
| MIMIC-IV demo | 100 patients published | Future adapter development | Planned |
| MIMIC-IV / eICU / UK Biobank | Restricted or application-based access | Future independent research | Authorization required |

NHANES fasting and full cohorts are overlapping subsets, not additional participants. UCI counts are encounters, not unique patients. PhysioNet identifiers are stays, not verified unique people. Never sum these counts as a single patient population.

## Verified empirical results

**Last verified: 2026-12-03.** Results below are observed aggregate benchmarks from successful Actions logs, not clinical accuracy estimates. NHANES estimates are survey-weighted descriptive point estimates. ICU/UCI metrics are unweighted encounter-level estimates. Threshold-dependent metrics use development-selected balanced operating thresholds unless otherwise stated.

### Cross-sectional NHANES: diabetes history

| Protocol | Best observed ROC-AUC | Key change |
| --- | ---: | --- |
| V1 | 94.24% | First public dataset, 2017–18 temporal test |
| V2 | 95.51% | Independent calibration, additional models and first-use 2021–23 test |
| V3 | 96.87% | Expanded fasting features, nested tuning and neural comparisons |
| V4a | 95.72% | Six development cycles, core features, historical tests |
| V4b | 96.89% | Expanded multi-cycle features and availability experts |
| V4c | 96.90% | TabM, convex ensemble and per-expert calibration |

These are best observed candidates from different cohorts and schemas, not a longitudinal improvement estimate. V3's 2013–14 historical test and V4a/V4b reserved historical tests are now inspected and cannot be claimed as new independent holdouts.

V4a: 41,058 eligible participants; 31,694 development, 19,013 fit, 9,364 historical test. Matched 2011–12 stacking ROC-AUC improved from 94.81% (single 2015–16 cycle) to 95.72% (pooled cycles). With no HbA1c, 85.38% to 87.02%. V4b added 2003–04 to testing (45,526 full participants), with fasting development 15,746 and fit 9,445.

V4c's 2011–12 fasting test (2,451 participants):

| Model/schema | ROC-AUC | Accuracy | Balanced accuracy | Sensitivity |
| --- | ---: | ---: | ---: | ---: |
| Soft vote, fasting expanded | 96.90% | 91.46% | 92.24% | 93.20% |
| Convex weighted stack, fasting expanded | 96.84% | 92.03% | 92.46% | 93.00% |
| HGB, fasting expanded | 96.82% | 91.85% | 92.39% | 93.06% |
| TabM, fasting expanded | 96.66% | 94.06% | 90.02% | 85.05% |
| XGBoost, glucose-only expanded | 96.62% | 92.30% | 92.76% | 93.34% |

Highest V4c conventional accuracy across configurations: 95.62% (TabM, 2003–04 fasting); not the same classifier as the AUC or balanced-accuracy record. V4c reused all previous holdouts.

**Missingness stress, 2011–12 fasting cohort, both glycemic blocks removed:**

| Metric | V4b global router | V4c per-expert router |
| --- | ---: | ---: |
| Specificity | 41.46% | 83.04% |
| Sensitivity | 97.63% | 79.94% |
| Balanced accuracy | 69.54% | 81.49% |
| Positive predictive value | 14.67% | 32.70% |

The trade-off reduces false positives but also reduces sensitivity. It is not clinical reliability. The 100-trial CatBoost search did not consistently outperform the 30-trial search. No V4c paired intervals were produced.

### Other NHANES endpoints

Matched 2011–12 comparison of best observed core and specialized candidates in V4c:

| Endpoint | Core ROC-AUC | Specialized ROC-AUC | Test n |
| --- | ---: | ---: | ---: |
| Coronary disease history | 88.51% | 88.73% | 5,026 |
| Low hemoglobin proxy (recorded adult males) | 83.60% | 86.21% | 2,433 |
| Hypertension history | 79.48% | 83.78% | 5,034 |
| Weak/failing kidneys history | 76.09% | 78.52% | 5,037 |
| Liver-condition history | 74.23% | 75.92% | 5,037 |

Low-hemoglobin proxy reached 89.19% in 2005–06. It is not a clinical anemia diagnosis. The remaining targets are prior self-reported diagnoses, not gold-standard adjudications. Best-candidate comparisons are descriptive, not statistical superiority claims.

### V5a: ICU mortality

PhysioNet A development: 4,000 stays, 2,800 fit. B test: 4,000 stays, 568 recorded hospital deaths; C unused. Corrected run succeeded after training-fold-only removal of all-missing/constant features.

| Configuration | Best ROC-AUC |
| --- | ---: |
| 24h last observations | 82.39% |
| 24h longitudinal summaries | 83.20% |
| 48h last observations | 85.80% |
| 48h longitudinal summaries | 86.34% |

48h longitudinal results:

| Model | ROC-AUC | AP | Balanced accuracy | Sensitivity |
| --- | ---: | ---: | ---: | ---: |
| Soft vote | 86.34% | 52.99% | 78.02% | 84.15% |
| Weighted stack | 86.27% | 52.63% | 78.52% | 85.74% |
| XGBoost | 85.84% | 51.35% | 77.68% | 82.75% |
| HGB | 85.50% | 50.21% | 77.67% | 84.68% |
| LightGBM | 85.41% | 49.99% | 78.33% | 85.04% |
| CatBoost | 85.36% | 51.97% | 77.31% | 85.39% |
| Extra Trees | 84.84% | 48.83% | 77.13% | 88.20% |
| Logistic regression | 83.34% | 46.40% | 75.35% | 74.82% |

Soft vote: TP 478, FN 90, FP 965, TN 2,467; PPV 33.13%, NPV 96.48%, accuracy 73.63%, Brier 0.08906. Always-negative accuracy 85.8%, zero sensitivity. Longitudinal gains are observed on matched stays, not statistically established. The 24h cohort is restricted to stays lasting at least 48h.

### V5a: readmission

UCI patient-grouped split, 49,247 fit encounters, 19,703 test, 2,256 positives. Best baseline AUC 62.83% (CatBoost); expanded discharge features 63.67% (CatBoost), best balanced accuracy 59.42% (XGBoost), always-negative accuracy 88.55% with zero sensitivity. Modest discrimination; no evidence of clinical utility.

### Execution evidence

| Experiment | Actions / aggregate artifact |
| --- | --- |
| NHANES V1 | [run](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46922252767) |
| NHANES V2 | [run](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46924564963) |
| NHANES V3 | [run](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46927330163) |
| NHANES V4a | [run](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46930598612) |
| NHANES V4b | [run](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46932252992) |
| NHANES V4c | [run](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46933561644), [endpoint matrix](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46933561636) |
| V5a corrected | [run](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46946102062), [ICU report](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46946102062/artifacts/15643476613), [UCI report](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46946102062/artifacts/15641732049) |

The corrected V5a passed five tests in each matrix job and core CI. Historical failed runs are retained in GitHub Actions. Artifacts are retained for 14 days; logs and documented point estimates may outlast the artifacts. [Complete prior README with historical detail](docs/README-history-v5a.md).

## V5b research protocol

**Verified execution.** See [V5b protocol](docs/research-v5b.md).

- ICU: hourly sequence tensors with observation masks, time-since-measurement and training-only scaling; LSTM, GRU-D-style learned decay, causal TCN, and TFT-inspired gated recurrent attention encoder (not the complete original forecasting TFT). Compare 24h/48h, include an independent tabular reference. No new clinical holdout; B is reused, C remains untouched.
- UCI: prespecified ICD-9 chapter proxies, medications/statuses, admission source/type, specialty, utilization and interactions; TabM comparator. Reuse identical patient-grouped split. These are discharge-time features, not admission-time predictors.
- Linked mortality: parse public fixed-width 2019 LMF, join by SEQN, exclude ineligible records; development 2005–12, test 2013–14 for this endpoint. Penalized Cox model with right censoring and 60-month truncation, compare CatBoost fixed-horizon classifier. Harrell C-index, fixed-horizon metrics on known outcomes, explicit early-censor exclusion counts. No IPCW or clinical deployment simulation.
- Conditional grouped bootstrap: 200 percentile replicates for AUC, AP, Brier and balanced accuracy on ICU stay and UCI patient groups. Not an independent external validation, not paired superiority intervals or a full survey variance estimator.

[New V5b workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/workflows/v5b-research.yml): ICU 24h, ICU 48h, readmission and mortality are independent jobs. All four jobs completed successfully; see results below.

### V5b verified results

[Successful V5b run](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46952611407), nine tests passed for PyTorch jobs, eight passed and one temporal test skipped in mortality. Temporal test B reused, n=4,000; sequence-only models omit static covariates included in tabular comparison.

| Model | 24h ROC-AUC | 48h ROC-AUC |
| --- | ---: | ---: |
| LSTM | 76.93% | 80.62% |
| GRU-D variant | 75.14% | 78.51% |
| TCN | 66.40% | 78.66% |
| TFT-inspired | 74.50% | 76.86% |
| Best V5a tabular ensemble | 83.20% | 86.34% |

Advanced UCI: same 19,703 test encounters, best weighted stack AUC 64.69%, balanced accuracy 60.00%, versus 63.67%/59.42% previous bests. Modest discrimination.

Linked mortality 2013–14: 5,356 known five-year outcomes, 336 events, 36 early-censored excluded. Cox weighted AUC 83.43%, Harrell C 83.31%; CatBoost weighted AUC 85.27%, unweighted AUC 86.56%, balanced accuracy 78.51%, AP 38.55%, Brier 0.04052. Distinct metrics, not clinical accuracy.

Artifacts: [ICU24](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46952611407/artifacts/15645925885), [ICU48](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46952611407/artifacts/15645219086), [UCI](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46952611407/artifacts/15645136390), [mortality](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/46952611407/artifacts/15644891374). Bootstrap bounds not reviewed.

## V6 research protocol

[Protocol V6](docs/research-v6.md) — implemented, execution pending. A/B development and first-use PhysioNet 2012 C holdout after freezing hybrid tabular/sequence OOF ensemble, static covariates in neural branch, paired stay-bootstrap AUC intervals, experimental OOD and selective abstention. New PhysioNet 2019 A/B fixed 12h shifted-label sepsis research, not official challenge utility or verified six-hour incident forecast. Censored survival: Cox, random survival forest, gradient boosting survival, DeepSurv-style neural Cox, IPCW concordance, time-dependent AUC and integrated Brier (12–36 months). All experiments export aggregate only.

[Automated V6 workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/workflows/v6-research.yml). Initial [V6 run](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47099388575) failed before producing performance metrics: DeepSurv packed NumPy strides and sepsis ICULOS timeline assumptions. Corrections use contiguous float32 fields and exact recorded hour-12 eligibility with documented exclusions, plus regression tests. Corrected run pending verification; no new performance claim. Semi-supervised learning, licensed foundation weights and restricted clinical datasets remain pending.

### V6 verified results (2026-12-03)

[Successful V6 run](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47101493602). ICU C first-use test n=4,000: hybrid ROC-AUC 87.14%, tabular 87.11%, neural 84.83%. Paired hybrid-minus-tabular AUC +0.031 percentage points, 95% conditional interval -0.227 to +0.276 pp; no superiority established. Hybrid sensitivity 89.74%, specificity 66.56%, balanced accuracy 78.15%, AP 58.62%. Tabular balanced accuracy 79.05%. Abstention 327/4,000; accepted balanced accuracy 77.82%, not improved. [ICU report](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47101493602/artifacts/15716697049).

Sepsis: 39,386 eligible records, B test n=19,468, 147 positive shifted labels at hour 12 (0.76%). Longitudinal CatBoost AUC 75.87%, balanced accuracy 68.65%, PPV 1.46%. No clinical six-hour forecast claim. [Sepsis report](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47101493602/artifacts/15717681356).

Survival: 20,679 fit, 2015–16 test n=5,196. Cox mean dynamic AUC 88.22%, 12-month AUC 90.99%, IBS 0.01819; DeepSurv Harrell C 86.38%, mean dynamic AUC 88.05%, IBS 0.01824. These are unweighted censoring-aware metrics, not binary accuracy. [Survival report](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47101493602/artifacts/15716812902). Five tests passed in ICU/survival jobs, two passed and three optional skipped in sepsis.

## V7a — Existing-endpoint accuracy optimization

Scope frozen: no new endpoints or datasets. [Accuracy-first protocol](docs/accuracy-v7.md). Initial round: diabetes full and fasting, sepsis and readmission. Compare fixed OOF ensemble against development-only tuned CatBoost/XGBoost/LightGBM, 12 trials each, class-weight search, independent calibration and threshold selection (including F2 and precision at development sensitivity >=50%), matched paired intervals. All historical holdouts are exploratory reuse. Other existing endpoints retained for subsequent targeted improvements. Survival remains evaluated with censored metrics. Results pending.

[Workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/workflows/accuracy-v7.yml).

### V7a verified results (2026-12-03)

[Successful V7a workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47144267224), four jobs, two specific tests passed in each. Fixed ensemble selected on development OOF in all four configurations; tuning did not surpass earlier AUC records.

| Configuration | V7a fixed ensemble AUC | Balanced accuracy | Test n |
| --- | ---: | ---: | ---: |
| Diabetes fasting, 2011–12 | 96.84% | 92.46% | 2,451 |
| Diabetes full, 2011–12 | 95.77% | 89.55% | 4,929 |
| Sepsis, B | 75.73% | 68.49% | 19,468 |
| Readmission | 64.59% | 60.13% | 19,703 |

Diabetes full tuned XGBoost balanced accuracy improved 86.72% to 89.14% (2003) and 86.45% to 89.11% (2005) versus matched fixed ensemble; paired approximate intervals +0.89 to +4.71 pp and +0.62 to +4.80 pp. In 2011 it fell to 88.82%. Fasting fixed ensemble high-precision operating point in 2011: PPV 92.52%, sensitivity 41.56%; not a general improvement. Sepsis tuned CatBoost AUC 68.08% vs fixed 75.73%; paired interval -11.26 to -3.55 pp. Readmission tuned candidates did not surpass fixed ensemble AUC. All are exploratory reused cohorts, not clinical validation.

Artifacts: [fasting](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47144267224/artifacts/15746187042), [full](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47144267224/artifacts/15746810242), [sepsis](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47144267224/artifacts/15746371273), [readmission](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47144267224/artifacts/15747130450).

## V7b — Feature Intelligence Engine

[Protocol](docs/feature-v7b.md). No new datasets or endpoints. Matched V7a fixed comparator, prespecified transformations and interactions, grouped stable feature selection inside each OOF training fold, adaptive top-six convex ensemble, regularized second-level stacking, masked-feature self-supervised representation and TabM. Development-frozen risk-coverage thresholds and aggregate error audits with small-group suppression. Paired intervals on identical test cohorts. No outcome-driven test tuning, no clinical claims. Results pending.

[Workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/workflows/feature-v7b.yml). Local: install CPU PyTorch, `pip install -e ".[research,boosting,advanced,dev,tabm]"`, then `python -m biomarker_modeling.feature_v7b --task diabetes_fasting --neural`. Other tasks: diabetes_full, sepsis, readmission. Foundation-model checkpoints remain a blocker; remaining existing endpoints are not modified.

### V7b verified results (2026-12-03)

[Successful workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47149616713); all four jobs passed six specific tests. Best observed candidates on previously inspected test cohorts:

| Configuration | Matched fixed AUC | Best V7b observed AUC |
| --- | ---: | ---: |
| Diabetes fasting, 2011–12 | 96.84% | 96.84% |
| Diabetes full, 2011–12 | 95.77% | 95.78% |
| Sepsis B | 75.73% | 76.96% |
| Readmission | 64.59% | 64.59% |

Fasting engineered ensemble in 2005–06 improved matched AUC 96.06% to 96.38%, approximate paired 95% interval +0.01 to +0.72 pp. In 2011–12 the historical 96.90% record remains unchanged. Selected fasting ensemble accepted 85.33% weighted coverage in 2011–12, conditional balanced accuracy 94.94%, sensitivity 96.10%; whole-cohort balanced accuracy 91.90%. Not equivalent to full-cohort improvement or clinical safety.

Sepsis adaptive ensemble AUC 76.96% (prior historical 75.87%), paired improvement vs fixed +1.22 pp, conditional 95% interval +0.22 to +2.44 pp. AP 3.38%, PPV 1.27%, balanced accuracy 67.46%. Development-selected masked autoencoder achieved only 65.63% AUC on B; test winner is not the prespecified champion. Severe class imbalance and transfer remain unresolved. Readmission selected schema reduced 173 expanded features to 113; balanced accuracy 60.42% vs 60.13%, interval crosses zero.

Artifacts: [fasting](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47149616713/artifacts/15748733828), [full](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47149616713/artifacts/15748053470), [sepsis](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47149616713/artifacts/15749392654), [readmission](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47149616713/artifacts/15750945766).

## V7c — Adaptive Mixture of Experts

[Protocol](docs/experts-v7c.md): nested grouped selection, stability-penalized candidate scoring, original/engineered/selected block ablation, top-three convex ensemble, three-seed final fits, development-only sigmoid/isotonic/beta calibration comparison. Availability experts for diabetes exclude unavailable glycemic blocks and recalculate derived features from remaining columns; natural routing and masked-block stress evaluation. Fixed-schema paired intervals; router descriptive. Same existing outcomes and cohorts. No new clinical claims. [Workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/workflows/experts-v7c.yml), results pending.

### V7c verified results (2026-12-03)

[Successful V7c workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47153322997): four jobs, nine specific tests passed and one optional PyTorch test skipped per job; core CI and V7b revalidation also passed.

| Configuration | Fixed reference AUC | Nested / routed AUC |
| --- | ---: | ---: |
| Diabetes fasting, 2011–12 | 96.84% | 96.81% routed |
| Diabetes full, 2011–12 | 95.77% | 95.78% routed |
| Sepsis B | 75.73% | 74.46% nested |
| Readmission | 64.59% | 64.42% nested |

Fasting 2011–12 routed accuracy 93.58%, sensitivity 88.93%, specificity 94.06%, PPV 60.68%, balanced accuracy 91.50%. Fixed reference 92.03%, 93.00%, 91.92%, 54.29%, 92.46% respectively. Trade-off, not general superiority.

Fasting simulated missingness in 2011–12: without HbA1c AUC 95.62% vs masked reference 94.60%; without fasting block 96.05% vs 95.84%; without both 89.45% vs 81.37%. Historical V4c both-block missingness AUC 89.64% remains higher. Routed comparisons are descriptive; natural missingness may differ. Readmission nested balanced accuracy 59.35% versus reference 60.13%, approximate paired interval -1.46 to -0.15 pp. No historical AUC record exceeded.

Artifacts: [fasting](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47153322997/artifacts/15750202130), [full](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47153322997/artifacts/15751705280), [sepsis](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47153322997/artifacts/15750193833), [readmission](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47153322997/artifacts/15751142725).

## V7d — Precision Refinement

[Protocol](docs/precision-v7d.md): bounded class-normalized hard-example weights from inner OOF, matched uniform-weight CatBoost control, half-strength additive probability residual model, matched BCE/focal-loss MLP, convex and Bayesian simplex ensemble search, aggregate high-confidence label disagreement audit without relabeling. Outer grouped folds hold out refinement validation rows; pooled OOF reference weights make meta-search development scores optimistic. Champion selected in separate calibration partition, frozen before test evaluation. Same four configurations and historical tests, no new outcomes or data. [Workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/workflows/precision-v7d.yml), results pending.

### V7d verified partial results (2026-12-03)

[Workflow 47171260068](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47171260068) completed with three successful jobs and one failure (sepsis residual HGB binning). Seven specific tests passed in each job; core CI passed. No V7d sepsis metric.

| Configuration | Fixed AUC | Best V7d observed AUC | Development-selected Bayesian AUC |
| --- | ---: | ---: | ---: |
| Diabetes fasting 2011–12 | 96.8388% | **96.9857%** | 96.9857% |
| Diabetes full 2011–12 | 95.7679% | 95.7679% | 95.7416% |
| Readmission | 64.5893% | **64.7947%** | 64.7378% |
| Sepsis B | — | Not completed | — |

Fasting Bayesian new historical observed record (V4c 96.8963%); paired delta vs fixed +0.1469 pp (approximate 95% interval +0.0595 to +0.2629 pp). AP 84.54%, balanced accuracy 91.62%, sensitivity 91.38%, PPV 53.68%; not general superiority or significant improvement versus V4c. Hard mining AUC exceeds matched uniform CatBoost in all three fasting cycles: 94.91 vs 94.50%, 96.51 vs 96.38%, 96.93 vs 96.79%. Direct paired comparison not yet computed.

Readmission convex refined ensemble 64.7947% AUC vs prior historical best 64.6882%; paired delta vs fixed +0.2054 pp, conditional interval +0.0095 to +0.3822 pp. Bayesian development champion 64.7378%, interval +0.0342 to +0.2572 pp vs fixed. Convex balanced accuracy 60.51%, sensitivity 56.56%, PPV 17.07%. False positives 6,201 vs 6,868 fixed, false negatives 980 vs 911. Historical observed test winner is not the development champion. Focal loss did not improve AUC in the three completed configurations. All historical evaluations exploratory, not clinical validation.

Artifacts: [fasting](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47171260068/artifacts/15758737323), [full](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47171260068/artifacts/15759780170), [readmission](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47171260068/artifacts/15760545378).

## V7d.1 — Strength optimization and residual repair

[Protocol](docs/precision-v7d1.md). Preserve V7d original. Fit-only residual feature mask to address sparse-column binning failure; compare six hard-weight strengths (0, 0.5, 1, 2, 4, 8) and four residual strengths (0.25, 0.5, 0.75, 1). Corrected V7d legacy convex/Bayesian controls, 80-trial two-seed stability-penalized simplex search, convex and single-model candidates. Direct paired bootstrap intervals for hard mining, residual and ensemble ablations. Same cohorts and endpoints; historical exploratory test reuse. [Workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/workflows/precision-v7d1.yml), results pending.

### V7d.1 verified results (2026-12-03)

[Successful workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47177498862); all four jobs and ten specific tests per job passed, core CI passed. Residual sparse-column repair resolved sepsis execution.

| Configuration | Fixed AUC | Best V7d.1 AUC | Development-selected AUC |
| --- | ---: | ---: | ---: |
| Diabetes fasting 2011–12 | 96.8388% | 96.9636% | 96.9329% |
| Diabetes full 2011–12 | 95.7679% | 95.7679% | 95.7513% |
| Sepsis B | 75.7345% | 75.7345% | 74.5414% |
| Readmission | 64.5893% | **64.8021%** | 64.8021% |

Fasting historical V7d 96.9857% remains higher. V7d.1 stable Bayesian AUC 96.9636%; paired delta vs fixed +0.1248 pp (95% interval +0.0182 to +0.2596 pp), vs corrected legacy Bayesian interval -0.0087 to +0.0725 pp. Hard strength 4 had highest individual CatBoost AUC 96.8753% in fasting 2011; all direct hard-mining AUC intervals cross zero. Strength 8 performed worse. Legacy fasting Bayesian reproduced at 96.9333%, not bitwise identical to V7d. Readmission stable Bayesian achieved new observed record 64.8021%, balanced accuracy 60.23%, AP 21.43%, PPV 16.51%; paired interval vs fixed +0.0810 to +0.3367 pp, vs legacy Bayesian crosses zero. Sepsis adaptive V7b 76.96% remains historical best, severe imbalance unresolved. All comparisons exploratory, no independent clinical validation.

Artifacts: [fasting](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47177498862/artifacts/15762670886), [full](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47177498862/artifacts/15762931164), [sepsis](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47177498862/artifacts/15762573902), [readmission](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47177498862/artifacts/15761254786).

## V7e — Ranking & Explainable Intelligence

[Protocol](docs/ranking-v7e.md): additive spline GAM with fold-local scaling and matched quantile transformation, EBM main effects vs five interactions, frozen OOF empirical ranks, pairwise ranking loss, correlation-regularized simplex weights and low-margin uncertainty gate. Eleven existing binary configurations including five previously studied NHANES endpoints, ICU48 and fixed 60-month mortality; no new data or outcomes. Censoring-aware survival protocol unchanged. Historical test reuse, exploratory only. [Workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/workflows/ranking-v7e.yml), [completed execution](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47184613244).

## V7f — Sepsis selection stability

[Protocol](docs/sepsis-v7f.md) and [workflow](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/workflows/sepsis-v7f.yml). Compare four existing candidates on repeated grouped development folds using paired average precision against the fixed ensemble. Reserve separate partitions for calibration and threshold selection. Cohort B is an exploratory historical test. [Successful run](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47371108917) and [aggregate report](https://github.com/TalyssonDLF/biomarker-predictive-modeling/actions/runs/47371108917/artifacts/15861488695). The rule retained the fixed ensemble. The expanded probability ensemble won 3 of 6 development folds with a mean AP delta of −0.15 percentage points. The rank ensemble won 1 of 6, with a mean AP delta of −0.49 points.

On historical B (19,468 records, 147 positives), the fixed ensemble scored 75.73% ROC-AUC and 2.67% AP. The expanded probability ensemble scored 76.10% and 3.16%, respectively. Its paired 95% AP difference interval spans −0.30 to +1.47 percentage points. At their separately selected thresholds, sensitivity was 72.11% for the fixed ensemble and 45.58% for the expanded probability ensemble. These are exploratory results on a previously inspected cohort.

## Installation and reproducibility

```bash
git clone https://github.com/TalyssonDLF/biomarker-predictive-modeling.git
cd biomarker-predictive-modeling
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest
```

For public tabular research:

```bash
python -m pip install -e ".[research,boosting,advanced,dev]"
python -m biomarker_modeling.nhanes --extended
python -m biomarker_modeling.nhanes_multicycle --trials 12 --bootstrap 200
python -m biomarker_modeling.nhanes_v4b --trials 30 --bootstrap 200
python -m biomarker_modeling.nhanes_v4c --trials 100 --no-tabm
python -m biomarker_modeling.external_research --dataset icu --output artifacts/icu/report.json
python -m biomarker_modeling.external_research --dataset readmission --output artifacts/readmission/report.json
```

For V5b, install CPU PyTorch as appropriate for your platform, then:

```bash
python -m pip install -e ".[research,boosting,advanced,dev,survival,tabm]"
python -m pytest tests/test_external_research.py tests/test_v5b.py
python -m biomarker_modeling.temporal_icu --hours 24 --output artifacts/icu24/report.json
python -m biomarker_modeling.temporal_icu --hours 48 --output artifacts/icu48/report.json
python -m biomarker_modeling.advanced_readmission --tabm
python -m biomarker_modeling.linked_mortality
```

Public source downloads require network access; downloaded records remain under ignored `data/`. Reports contain aggregate metrics and source hashes. Do not upload restricted datasets into CI. Dependency ranges are not a frozen environment; exact reproducibility across future releases is not guaranteed.

### Synthetic local demonstration

```bash
python -m pip install -e ".[demo,boosting]"
uvicorn biomarker_modeling.demo_api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 and the API documentation at /docs. Local-only, read-only demo with fictional cases and controlled PDF fixtures; install Tesseract separately for OCR. No public clinical upload. See [demo walkthrough](docs/institutional-demo.md) and [document extraction](docs/document-extraction.md).

### V6 reproduction

Install CPU PyTorch, then:

```bash
python -m pip install -e ".[research,boosting,advanced,dev,survival,neural]"
python -m pytest tests/test_v6.py
python -m biomarker_modeling.hybrid_icu --hours 48
# Download official public sepsis directories via the workflow's AWS S3 commands.
python -m biomarker_modeling.sepsis_research
python -m biomarker_modeling.survival_v6
```

## Technical design

### Deterministic normalization and features

The curated structured observation catalog contains 17 LOINC concepts, including hemoglobin, glucose, MCV, RBC, leukocyte subsets, platelets, creatinine, BUN, sodium, potassium, ALT, AST, triglycerides, total/HDL cholesterol and HbA1c. Units are explicitly normalized; unsupported concepts and incompatible units are rejected. This is not a full LOINC/UCUM implementation.

Reference-interval position: `(value - lower) / (upper - lower)`; not a z-score. Derived features include Mentzer, NLR, PLR, AST/ALT, BUN/creatinine and non-HDL. NHANES expanded research adds BMI, waist, blood pressure, urinary albumin/creatinine, eGFR, FIB-4, SII, HOMA-IR, TyG and related ratios. Missing required components yield missing derived values. Reference intervals are not diagnostic cutoffs.

Synthetic longitudinal engine adds 85 attributes (latest, previous, delta, elapsed days and rate) to 40 cross-sectional attributes. Collection and availability time must be no later than the index time. The ICU research adapter uses recorded measurement times; true release times are not supplied.

### Models and mathematical approach

Logistic regression, histogram gradient boosting, CatBoost, XGBoost, LightGBM, Extra Trees, spline logistic regression, EBM, TabNet, FT-style transformer, autoencoder and TabM have been compared across earlier research protocols. Not every model is trained in every experiment.

For convex OOF stacking, learn nonnegative weights whose sum is 1 by minimizing weighted log loss plus L2 regularization using out-of-fold predictions; evaluate the frozen ensemble on separate held-out data. The V4c Pareto CatBoost optimization uses development-only cycle-grouped AUC, AP and Brier objectives. TabPFN/TabICL local adapters exist, but licensed compatible checkpoints have not been supplied or benchmarked.

Calibration uses independent development partitions, with sigmoid mapping. Thresholds selected on a separate partition (balanced Youden J, 0.5 and development sensitivity target 90%). A conformal subset estimates nominal coverage; observed coverage under distribution shift is not guaranteed. V4c uses separate expert calibration/thresholds based on exam availability.

### Structured observation example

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
print(extract_features(panel))
```

Controlled PDF extraction preserves row coordinates and hashes; OCR confidence is not a clinical accuracy measure. General document ingestion is not validated. TreeSHAP demonstration explanations are model contributions, not causal explanations.

## Validation and limitations

- Separate fit, calibration, threshold, conformal and test roles. Fit preprocessing on training rows only, including OOF folds. UCI grouped by patient; ICU grouped by stay, with patient overlap unknowable. NHANES participants disjoint by cycle.
- ROC-AUC measures ranking, not accuracy. AP depends on prevalence. Balanced accuracy averages sensitivity and specificity; report PPV, NPV, F1, Brier and confusion counts. High accuracy in imbalanced cohorts can be misleading.
- NHANES historical diagnosis labels can be affected by treatment, access to care and misclassification. Recorded history does not imply incident disease prediction. Some historical assay shifts unresolved; age top-coding and survey weights differ. Public mortality follow-up may be perturbed.
- Earlier held-out results have been inspected; further tuning and reuse are exploratory. New prospective/independent cohorts are needed. No independent clinical or Brazilian validation, no clinical utility assessment, no complete regulatory/ethics review.
- No causal inference, clinical triage, safety guarantee or use in patient care. No patient identifiers as predictors; no row-level prediction exports. Credentialed sources require approvals and secure infrastructure.

## Repository guide

| Area | Main files |
| --- | --- |
| Core deterministic library | `observations.py`, `normalization.py`, `features.py`, `panel.py`, `longitudinal.py`, `dataset_adapter.py` |
| Synthetic research | `benchmark.py`, `panel_benchmark.py`, `grouped_evaluation.py`, `longitudinal_benchmark.py`, `reporting.py`, `explainability.py` |
| Synthetic demo | `demo_api.py`, `demo_data.py`, `document_engine.py`, `web/` |
| NHANES protocols | `nhanes.py`, `nhanes_advanced.py`, `nhanes_expanded.py`, `nhanes_v3.py`, `nhanes_multicycle.py`, `nhanes_v4b.py`, `nhanes_v4c.py` |
| Endpoint / model extensions | `research_extensions.py`, `nhanes_v4c_endpoints.py`, `tabular_neural.py`, `foundation_models.py` |
| V5 hospital research | `external_research.py`, `temporal_icu.py`, `advanced_readmission.py` |
| V5 mortality linkage | `linked_mortality.py` |
| V6 | `hybrid_icu.py`, `sepsis_research.py`, `survival_v6.py`, `deep_survival.py` |
| V7 accuracy research | `accuracy_v7.py`, `feature_v7b.py`, `experts_v7c.py`, `precision_v7d.py`, `precision_v7d1.py`, `ranking_v7e.py` |
| Tests and CI | `tests/`, `.github/workflows/` |
| Protocols | `docs/`, `CITATION.cff` |

All Python modules are under `src/biomarker_modeling/`. Detailed historical methods and metrics remain in [archived README](docs/README-history-v5a.md), [NHANES V4c](docs/nhanes-v4c.md), [V5a](docs/external-research-v5.md), [V5b](docs/research-v5b.md), [research protocol](docs/research-protocol.md) and [data governance](docs/data-governance.md).

## Roadmap

| State | Work |
| --- | --- |
| Verified | Deterministic normalization, synthetic demo, NHANES V1–V4c, V5a public hospital outcome baselines |
| Verified | V5b sequence models, expanded readmission, survival linkage and grouped bootstrap |
| Verified | V6 hybrid ICU, sepsis, censored survival, OOD and paired stay bootstrap |
| Verified | V7a accuracy optimization for existing diabetes, sepsis and readmission |
| Verified | V7b feature engineering, stability selection, adaptive ensemble, masked reconstruction, risk-coverage |
| Verified | V7c nested selection, availability experts, multiseed ensembles and calibration |
| Partially verified | V7d hard-example mining, residual correction, focal-loss ablation, Bayesian mixtures (sepsis failed) |
| Verified | V7d.1 residual repair, strength ablation and stability-penalized mixture |
| Executed | V7e rank ensemble, GAM/EBM, quantile ablation and uncertainty region mixture |
| Executed | V7f grouped selection stability for sepsis |
| Planned | Targeted optimization of remaining existing endpoints, rare-event calibration, risk-coverage and survival ensemble; no expansion of disease scope |
| Conditional on access | MIMIC-IV/eICU clinical records, TabPFN/TabICL checkpoints and license review |
| Requires institutional review | Independently adjudicated outcomes, Brazilian validation, prospective protocols, clinical safety and regulatory evaluation |

## References and attribution

- CDC NHANES [public data and documentation](https://wwwn.cdc.gov/nchs/nhanes/), [2019 linked mortality files](https://ftp.cdc.gov/pub/health_statistics/nchs/datalinkage/linked_mortality/).
- Silva et al. Predicting Mortality of ICU Patients: PhysioNet/CinC Challenge 2012. [Dataset DOI 10.13026/C2N30K](https://doi.org/10.13026/C2N30K), ODC-BY 1.0.
- Clore et al. Diabetes 130-US Hospitals for Years 1999–2008. [Dataset DOI 10.24432/C5230J](https://doi.org/10.24432/C5230J), CC BY 4.0.
- Che et al. Recurrent neural networks for multivariate time series with missing values. Scientific Reports (2018), DOI 10.1038/s41598-018-24271-9.
- Lim et al. Temporal Fusion Transformers for interpretable multi-horizon time series forecasting. International Journal of Forecasting (2021), DOI 10.1016/j.ijforecast.2021.03.012. V5b is inspired by this architecture, not its complete implementation.
- Collins et al. TRIPOD+AI. BMJ 2024;385:e078378. DOI 10.1136/bmj-2023-078378.
- [LOINC](https://loinc.org/), [UCUM](https://ucum.org/), [TabM](https://github.com/yandex-research/tabm), [lifelines](https://lifelines.readthedocs.io/).

No software license has been selected for this repository. Third-party dataset/software terms apply independently. See [CITATION.cff](CITATION.cff). No third-party patient records or clinical model weights distributed.
