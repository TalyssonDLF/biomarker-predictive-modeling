"""Public NHANES research benchmark. Separate from the synthetic demo.

No individual predictions or trained weights are exported. No clinical use.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from .model_registry import build_model, BASE_MODELS, OPTIONAL_MODELS
from .panel_benchmark import _logits

CYCLES = {2003: "C", 2005: "D", 2007: "E", 2009: "F", 2011: "G", 2013: "H", 2015: "I", 2017: "J", 2021: "L"}
# CDC codebooks; source values already use the listed canonical scales.
TABLES = {
    "DEMO": {"RIDAGEYR": "age", "RIAGENDR": "sex_code", "WTMEC2YR": "weight",
             "SDMVSTRA": "stratum", "SDMVPSU": "psu"},
    "DIQ": {"DIQ010": "label"},
    "CBC": {"LBXHGB": "hemoglobin", "LBXMCVSI": "mcv", "LBXRBCSI": "rbc",
            "LBDNENO": "neutrophils", "LBDLYMNO": "lymphocytes", "LBXPLTSI": "platelets"},
    "BIOPRO": {"LBXSCR": "creatinine", "LBXSBU": "bun", "LBXSNASI": "sodium",
               "LBXSKSI": "potassium", "LBXSATSI": "alt", "LBXSASSI": "ast"},
    "TCHOL": {"LBXTC": "total_cholesterol"},
    "HDL": {"LBDHDD": "hdl_cholesterol"},
    "GHB": {"LBXGH": "hba1c"},
}
LABS = tuple(v for table, mapping in TABLES.items() if table not in ("DEMO","DIQ")
             for v in mapping.values())
CONTEXT = ("age", "sex_code")
DERIVED = ("mentzer_index", "neutrophil_lymphocyte_ratio",
           "platelet_lymphocyte_ratio", "ast_alt_ratio", "bun_creatinine_ratio",
           "non_hdl_cholesterol")
SCHEMAS = {
    "demographic_baseline": CONTEXT,
    "hba1c_baseline": CONTEXT + ("hba1c",),
    "lab_without_hba1c": CONTEXT + tuple(x for x in LABS if x != "hba1c") + DERIVED,
    "lab_with_hba1c": CONTEXT + LABS + DERIVED,
}


def source_url(year, component):
    return (f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/"
            f"{component}_{CYCLES[year]}.xpt")


def fetch_xpt(year, component, cache, columns=None):
    path = cache / f"{component}_{CYCLES[year]}.xpt"
    url = source_url(year, component)
    if not path.exists():
        for attempt in range(3):
            try:
                request = Request(url, headers={"User-Agent": "BiomarkerResearch/0.7"})
                with urlopen(request, timeout=45) as response:
                    data = response.read(40_000_001)
                if len(data) > 40_000_000 or not data.startswith(b"HEADER RECORD"):
                    raise ValueError("Unexpected XPT response")
                path.write_bytes(data)
                break
            except (OSError, ValueError):
                if attempt == 2:
                    raise RuntimeError(f"CDC download failed: {component}_{CYCLES[year]}") from None
                time.sleep(2 ** attempt)
    data = path.read_bytes()
    if not data.startswith(b"HEADER RECORD"):
        raise ValueError("Invalid cached XPT")
    frame = pd.read_sas(path, format="xport", encoding="utf-8")
    mapping = dict(TABLES[component] if columns is None else columns)
    if year == 2021 and component == "CBC" and columns is None:
        mapping["WTPH2YR"] = "phlebotomy_weight"
    fields = ["SEQN", *mapping]
    if not set(fields).issubset(frame.columns):
        raise ValueError(f"Missing documented columns in {component}_{CYCLES[year]}: {sorted(set(fields)-set(frame.columns))}")
    frame = frame[fields].rename(columns=mapping)
    if frame.SEQN.isna().any() or frame.SEQN.duplicated().any():
        raise ValueError("Invalid survey linkage key")
    return frame, {"file": path.name, "url": url, "sha256": sha256(data).hexdigest(),
                   "source_rows": len(frame)}


def prepare(frames):
    merged = frames["DEMO"]
    for component in TABLES:
        if component != "DEMO":
            merged = merged.merge(frames[component], on="SEQN", how="left", validate="one_to_one")
    if "phlebotomy_weight" in merged:
        merged = merged.assign(weight=merged.phlebotomy_weight)
    total = len(merged)
    eligible = merged.age.ge(20) & merged.label.isin([1, 2]) & merged.weight.gt(0)
    eligible &= merged.sex_code.isin([1, 2])
    cohort = merged.loc[eligible].copy()
    cohort[list(LABS)] = cohort[list(LABS)].where(
        np.isfinite(cohort[list(LABS)]) & cohort[list(LABS)].ge(0))
    # Require at least one observed non-HbA1c lab for a consistent comparison population.
    non_glycemic = [name for name in LABS if name != "hba1c"]
    cohort = cohort.loc[cohort[non_glycemic].notna().any(axis=1)].copy()
    cohort["label"] = cohort.label.eq(1).astype(int)
    cohort["sex_code"] = cohort.sex_code.eq(2).astype(int)
    for name, num, den in (
        ("mentzer_index","mcv","rbc"),
        ("neutrophil_lymphocyte_ratio","neutrophils","lymphocytes"),
        ("platelet_lymphocyte_ratio","platelets","lymphocytes"),
        ("ast_alt_ratio","ast","alt"),
        ("bun_creatinine_ratio","bun","creatinine"),
    ):
        cohort[name] = cohort[num] / cohort[den].where(cohort[den].gt(0))
    non_hdl = cohort.total_cholesterol - cohort.hdl_cholesterol
    cohort["non_hdl_cholesterol"] = non_hdl.where(non_hdl.ge(0))
    cohort[list(DERIVED)] = cohort[list(DERIVED)].replace([np.inf,-np.inf], np.nan)
    if cohort.label.nunique() != 2:
        raise ValueError("Both outcome classes required")
    return cohort, {"source_demographics": total, "included": len(cohort),
                    "excluded": total-len(cohort)}


def load_cycle(year, cache):
    frames, sources = {}, []
    for component in TABLES:
        frames[component], source = fetch_xpt(year, component, cache)
        sources.append(source)
    cohort, counts = prepare(frames)
    return cohort, counts, sources


def metrics(y, p, weight=None):
    return {
        "roc_auc": float(roc_auc_score(y, p, sample_weight=weight)),
        "average_precision": float(average_precision_score(y, p, sample_weight=weight)),
        "brier_score": float(brier_score_loss(y, p, sample_weight=weight)),
    }


def cohort_summary(frame):
    return {"n": len(frame), "positive": int(frame.label.sum()),
            "prevalence_unweighted": float(frame.label.mean()),
            "prevalence_weighted_descriptive": float(np.average(frame.label, weights=frame.weight)),
            "missing_fraction": {name: float(frame[name].isna().mean()) for name in LABS}}


def evaluate(development, test, seed=42, extended=False):
    if set(development.SEQN) & set(test.SEQN):
        raise ValueError("Survey participant overlap across cycles")
    train, cal = train_test_split(development, test_size=.25, random_state=seed,
                                 stratify=development.label)
    output = {}
    for schema, names in SCHEMAS.items():
        # Baselines use logistic regression only; other schemas compare all requested models.
        models = ("logistic_regression",) if schema.endswith("baseline") else (
            BASE_MODELS + OPTIONAL_MODELS if extended else BASE_MODELS)
        x_train, x_cal, x_test = (part[list(names)].to_numpy(dtype=float)
                                  for part in (train,cal,test))
        for name in models:
            model = build_model(name, seed)
            model.fit(x_train, train.label.to_numpy())
            raw_cal = model.predict_proba(x_cal)[:,1]
            # Recalibration weights normalized to mean 1; training deliberately unweighted.
            w_cal = cal.weight.to_numpy() / cal.weight.mean()
            calibrator = LogisticRegression(max_iter=1000, random_state=seed)
            calibrator.fit(_logits(raw_cal), cal.label.to_numpy(), sample_weight=w_cal)
            raw = model.predict_proba(x_test)[:,1]
            calibrated = calibrator.predict_proba(_logits(raw))[:,1]
            y, w = test.label.to_numpy(), test.weight.to_numpy()
            output[f"{name}:{schema}"] = {
                "n_features": len(names), "feature_names": list(names),
                "raw_unweighted": metrics(y,raw),
                "raw_weighted_descriptive": metrics(y,raw,w),
                "calibrated_unweighted": metrics(y,calibrated),
                "calibrated_weighted_descriptive": metrics(y,calibrated,w),
            }
    return {"train": cohort_summary(train), "calibration": cohort_summary(cal),
            "test": cohort_summary(test), "models": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/nhanes"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/nhanes/report.json"))
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    dev, dev_flow, dev_sources = load_cycle(2015, args.cache)
    test, test_flow, test_sources = load_cycle(2017, args.cache)
    with threadpool_limits(limits=1):
        report = evaluate(dev,test,extended=args.extended)
    report.update({
        "scope": "public_nhanes_cross_sectional_research_not_clinical_validation",
        "target": "DIQ010 self-reported history of clinician-diagnosed diabetes",
        "development_cycle": "2015-2016", "test_cycle": "2017-2018", "seed": 42,
        "cohort_flow": {"development":dev_flow,"test":test_flow},
        "sources": dev_sources+test_sources,
        "limitations": [
            "Self-reported prior diagnosis, not incident or undiagnosed diabetes.",
            "Treatment and access to diagnosis may affect predictors and labels.",
            "MEC weighted point estimates are descriptive; complex survey variance and nonresponse adjustment not modeled.",
            "US survey cycles, not independent Brazilian clinical validation.",
            "No individual predictions or trained models exported.",
        ],
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({"scope":report["scope"],"train_n":report["train"]["n"],
                      "calibration_n":report["calibration"]["n"],"test_n":report["test"]["n"],
                      "models":{key:value["calibrated_weighted_descriptive"]
                                for key,value in report["models"].items()}},indent=2))


if __name__ == "__main__":
    main()
