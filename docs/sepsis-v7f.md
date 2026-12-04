# V7f sepsis selection stability

The benchmark reuses the PhysioNet 2019 fixed-hour shifted-label endpoint, input
features and candidate recipes from V7e. The four candidates are logistic
regression, the fixed six-model probability ensemble, the expanded probability
ensemble and the optimized ensemble of frozen empirical ranks.

- Use the original fit split of cohort A for two repeats of three stratified
  group folds (seeds 42 and 73). For each outer fold, fit preprocessing, base
  estimators, rank transformations and ensemble weights inside its training
  rows. Inner group folds produce the out-of-fold predictions used by the
  ensemble recipes.
- Prefer a challenger only when it improves average precision (AP) over the
  fixed ensemble on at least four of the six outer folds and has a positive
  mean paired AP difference. Among eligible challengers, choose the highest
  mean difference. Otherwise keep the fixed ensemble. The repeated folds
  overlap and the win count is descriptive.
- Refit on the original A fit split. Use the reserved A calibration split for
  sigmoid calibration and the reserved A threshold split to maximize precision
  subject to at least 50% sensitivity in that split. Then load and evaluate B.
  Treat B as an exploratory historical benchmark.
- Report AP, ROC-AUC, Brier, prevalence, sensitivity, precision and confusion
  counts. Paired group bootstrap intervals compare AP, ROC-AUC and balanced
  accuracy with the fixed ensemble. Only aggregate results are exported.

Run the [V7f workflow](../.github/workflows/sepsis-v7f.yml), or install
`.[research,boosting,advanced,dev]` and `interpret-core>=0.6,<1`, download the two public sets as
shown in the workflow, and run `python -m biomarker_modeling.sepsis_v7f`.
