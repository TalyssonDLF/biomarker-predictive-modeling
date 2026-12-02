"""Explicit model factories; optional CPU boosting backends."""
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_MODELS = ("logistic_regression", "hist_gradient_boosting")
OPTIONAL_MODELS = ("catboost", "xgboost", "lightgbm")


def build_model(name, seed=42):
    if name == "logistic_regression":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(max_iter=100, random_state=seed)
    if name == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=100, depth=4, verbose=False,
                                  random_seed=seed, thread_count=1, allow_writing_files=False)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=100, max_depth=4, tree_method="hist",
                             random_state=seed, n_jobs=1, eval_metric="logloss")
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=100, max_depth=4, num_leaves=15,
                              random_state=seed, n_jobs=1, verbosity=-1)
    raise ValueError("Unsupported model")
