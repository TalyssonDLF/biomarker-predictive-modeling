# V6 — Hybrid clinical research

Experimental, not a clinical tool. Three independent tasks, no pooling of incompatible endpoints.

## Hybrid ICU
PhysioNet 2012 A/B development; 48h primary fixed landmark. All weights, preprocessing, calibration, thresholds, OOD threshold and conformal quantiles frozen before loading C (first project use). C is not independent of the original challenge source; unique patient linkage unavailable. Fit grouped OOF logistic/HGB/CatBoost/XGB/LGBM/Extra Trees and LSTM, GRU-D variant, TCN, TFT-inspired models with static covariates. Convex weights fitted separately for tabular, temporal and joint ensemble. 200 stay-level conditional bootstrap intervals and paired ROC-AUC differences against tabular ensemble, no selection on C. OOD heuristic mean log robust deviation plus missing fraction, 95th percentile on calibration. Accept only singleton conformal sets and within OOD threshold; classification conditional on acceptance and coverage reported. Neither OOD nor conformal ensures clinical safety. No clinical utility or prospective validation. No further tuning on C.

## Sepsis
[PhysioNet Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) (Reyna et al., DOI 10.13026/v64v-d857, CC BY 4.0), 20,336 A and 20,000 B published subjects. Official public S3 sync, validate file counts; no raw records in artifacts. Fixed 12-hour landmark, compare last measurement and longitudinal summary features using only first 12 hourly rows. Target is the official shifted SepsisLabel at hour 12; may include existing sepsis, not a verified incident prediction 6h ahead and not the official hourly utility competition. Exclude records shorter than 12h; source A development and B first-use test, disjoint recorded identifiers, calibrated OOF ensemble and grouped bootstrap. Do not claim clinical warning capability.

## Survival
[scikit-survival](https://scikit-survival.readthedocs.io/en/stable/user_guide/evaluating-survival-models.html): Cox, random survival forest, gradient boosting survival and small DeepSurv-style neural Cox model (Breslow ties, learned baseline cumulative hazard). Train on 2005–12, test 2013 (exploratory reuse) and 2015 (first use for mortality endpoint). Administrative cap 72 months, time grid 12–36 months; estimate censoring distribution exclusively on development. Report Harrell C, Uno IPCW C at 36 months, dynamic AUC, Brier by time and integrated Brier. Unweighted, not population-representative; no extrapolation beyond observed support. Censoring assumptions may fail under cycle shift; time perturbation and overlapping calendar follow-up remain. No claim of prospective clinical validation. No fitted weights exported.

## Deferred
Semisupervised learning requires a prespecified unlabeled cohort and separate validation. TabPFN/TabICL require licensed local weights and compatibility checks. MIMIC/eICU require access approvals. Formal clinical safety, utility and independent clinical validation remain open.
