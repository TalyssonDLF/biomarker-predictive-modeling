"""V4a: matched data-volume ablation and cycle-grouped model search.

All endpoints are cross-sectional research targets, not clinical diagnoses.
No individual predictions, patient rows, or trained models are published.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import optuna
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .nhanes import load_cycle, metrics, cohort_summary, SCHEMAS
from .nhanes_advanced import factory, fit_calibrator, apply_calibrator, thresholds, classification, subgroup_report, uncertainty
from .nhanes_v3 import partitions, search_space, tuned_model, conformal_quantile, conformal_summary

DEVELOPMENT=(2007,2009,2013,2015,2017,2021)
HOLDOUT=(2005,2011)
SEED=42
FAMILIES=("logistic_regression","hist_gradient_boosting","catboost","xgboost","lightgbm","extra_trees")
SCHEMA_NAMES=("lab_with_hba1c","lab_without_hba1c")


def check_cohorts(cohorts):
    seen=set()
    for year,frame in cohorts.items():
        ids=set(frame.SEQN)
        if len(ids)!=len(frame) or seen&ids:
            raise ValueError(f"Participant overlap or duplicate: {year}")
        if frame.label.nunique()!=2 or not np.isfinite(frame.weight).all() or not frame.weight.gt(0).all():
            raise ValueError(f"Invalid cohort: {year}")
        seen.update(ids)


def equal_cycle_weights(frame):
    # Equal contribution per cycle, not a pooled nationally representative estimate.
    weights=frame.weight.to_numpy(float).copy()
    cycles=frame.cycle.to_numpy()
    for year in np.unique(cycles):
        mask=cycles==year
        weights[mask]/=weights[mask].sum()
    return weights/weights.mean()


def split_cycles(cohorts):
    blocks=[[] for _ in range(4)]
    for year,frame in sorted(cohorts.items()):
        for i,part in enumerate(partitions(frame.assign(cycle=year))):
            blocks[i].append(part)
    result=tuple(pd.concat(group,ignore_index=True) for group in blocks)
    check_cohorts({i:f for i,f in enumerate(result)})
    return result


def folds_for(frame):
    y=frame.label.to_numpy()
    groups=frame.cycle.to_numpy()
    n=len(np.unique(groups))
    if n>1:
        return list(GroupKFold(n_splits=min(5,n)).split(frame,y,groups)), "cycle_grouped"
    return list(StratifiedKFold(3,shuffle=True,random_state=SEED).split(frame,y)), "participant_stratified"


def crossfit(builder,x,y,folds):
    p=np.full(len(y),np.nan)
    for a,b in folds:
        model=builder()
        model.fit(x[a],y[a])
        p[b]=model.predict_proba(x[b])[:,1]
    if not np.isfinite(p).all():
        raise ValueError("Incomplete OOF predictions")
    return p


def mean_cycle_objectives(frame,p):
    scores=[]
    for _,g in frame.assign(_p=p).groupby("cycle"):
        m=metrics(g.label,g._p,g.weight)
        scores.append([m["roc_auc"],m["average_precision"],m["brier_score"]])
    return np.mean(scores,axis=0)


def tune_catboost(frame,names,folds,trials):
    x=frame[list(names)].to_numpy(float);y=frame.label.to_numpy()
    study=optuna.create_study(directions=["maximize","maximize","minimize"],
        sampler=optuna.samplers.NSGAIISampler(seed=SEED,population_size=10))
    def objective(trial):
        params=search_space(trial,"catboost")
        p=crossfit(lambda:tuned_model("catboost",params),x,y,folds)
        return tuple(float(v) for v in mean_cycle_objectives(frame,p))
    study.optimize(objective,n_trials=trials,show_progress_bar=False)
    # Prespecified Pareto selection: AP first, then AUC, then Brier.
    chosen=sorted(study.best_trials,key=lambda t:(-t.values[1],-t.values[0],t.values[2],t.number))[0]
    return search_space(optuna.trial.FixedTrial(chosen.params),"catboost"), {
        "trials":trials,"selected_trial":chosen.number,"objectives":list(chosen.values),
        "pareto":[{"trial":t.number,"objectives":list(t.values),"params":t.params} for t in study.best_trials]}


def fit_arm(parts,names,extended=True,trials=0):
    train,cal,threshold,conf=parts
    x=train[list(names)].to_numpy(float); y=train.label.to_numpy()
    folds,fold_type=folds_for(train)
    families=FAMILIES if extended else ("logistic_regression","hist_gradient_boosting","extra_trees")
    models={};oof=[]
    for family in families:
        builder=lambda family=family:factory(family,1)
        oof.append(crossfit(builder,x,y,folds))
        model=builder();model.fit(x,y);models[family]=model
    meta=LogisticRegression(C=.1,max_iter=1000,random_state=SEED).fit(
        np.column_stack(oof),y,sample_weight=equal_cycle_weights(train))
    tune_report=None
    # Tuned model is kept separate: never fit a stack on OOF predictions selected by
    # the same tuning folds. Fixed-family OOF stack remains leakage controlled.
    if trials:
        if not extended:
            raise ValueError("CatBoost search requires extended models")
        params,tune_report=tune_catboost(train,names,folds,trials)
        model=tuned_model("catboost",params);model.fit(x,y)
        models["catboost_pareto"]=model
        tune_report["selected_params"]=params

    def predict(frame):
        a=frame[list(names)].to_numpy(float)
        p=np.column_stack([models[k].predict_proba(a)[:,1] for k in families])
        out={k:p[:,i] for i,k in enumerate(families)}
        out["stacking"]=meta.predict_proba(p)[:,1]
        out["soft_vote"]=p.mean(axis=1)
        if "catboost_pareto" in models:
            out["catboost_pareto"]=models["catboost_pareto"].predict_proba(a)[:,1]
        return out

    a,b,c=predict(cal),predict(threshold),predict(conf)
    frozen={}
    for key in a:
        calibrator=fit_calibrator(a[key],cal.label.to_numpy(),equal_cycle_weights(cal))
        cut=thresholds(threshold.label.to_numpy(),apply_calibrator(calibrator,b[key]),equal_cycle_weights(threshold))
        q=conformal_quantile(conf.label.to_numpy(),apply_calibrator(calibrator,c[key]))
        frozen[key]=(calibrator,cut,q)
    return predict,frozen,{"partitions":dict(zip(("fit","calibration","threshold","conformal"),[len(p) for p in parts])),
        "development_n":sum(map(len,parts)),"fold_type":fold_type,
        "stacking_coefficients":{k:float(v) for k,v in zip(families,meta.coef_[0])},
        "pareto_search":tune_report}


def evaluate(cohorts,development=DEVELOPMENT,holdout=HOLDOUT,extended=True,trials=12,repetitions=200):
    check_cohorts(cohorts)
    if 2015 not in development or set(development)&set(holdout):
        raise ValueError("Invalid cycle separation")
    dev={y:cohorts[y] for y in development}
    arms={"single_cycle_2015":split_cycles({2015:dev[2015]}),"pooled":split_cycles(dev)}
    result={"cohort_sizes":{str(y):len(f) for y,f in cohorts.items()},
        "development_cycles":list(development),"holdout_cycles":list(holdout),"schemas":{}}
    for schema in SCHEMA_NAMES:
        names=SCHEMAS[schema]
        fitted={}
        for arm,parts in arms.items():
            fitted[arm]=fit_arm(parts,names,extended,trials if arm=="pooled" else 0)
        report={"features":list(names),"arms":{k:v[2] for k,v in fitted.items()},"tests":{}}
        for year in holdout:
            test=cohorts[year];y=test.label.to_numpy();w=test.weight.to_numpy()
            records={};ps={};cuts={}
            for arm,(predict,frozen,_) in fitted.items():
                raw=predict(test)
                for model,(cal,cut,q) in frozen.items():
                    key=f"{arm}:{model}"
                    p=apply_calibrator(cal,raw[model])
                    ps[key]=p;cuts[key]=cut["balanced"]
                    records[key]={"weighted_descriptive":metrics(y,p,w),"unweighted":metrics(y,p),
                        "classification":{label:{"weighted_descriptive":classification(y,p,t,w),
                                                  "unweighted":classification(y,p,t)} for label,t in cut.items()},
                        "thresholds":cut,"conformal":conformal_summary(y,p,q),
                        "subgroups":subgroup_report(test,p,cut["balanced"])}
            pairs={}
            # Common test cohort and unchanged model hyperparameters: isolate data-volume protocol.
            for model in fitted["single_cycle_2015"][1]:
                a=records["single_cycle_2015:"+model]["weighted_descriptive"]
                b=records["pooled:"+model]["weighted_descriptive"]
                pairs[model]={k:b[k]-a[k] for k in a}
            # Paired bootstrap is conditional on fitted models and observed survey domain.
            fixed={k:p for k,p in ps.items() if k.endswith(":catboost") or k.endswith(":stacking")}
            interval={}
            for model in ("catboost","stacking"):
                base="single_cycle_2015:"+model;other="pooled:"+model
                if base in fixed:
                    interval[model]=uncertainty(test,{base:fixed[base],other:fixed[other]},
                        {base:cuts[base],other:cuts[other]},base,repetitions)
            report["tests"][str(year)]={"n":len(test),"models":records,"paired_point_deltas":pairs,
                "paired_bootstrap_selected":interval}
            print(json.dumps({"schema":schema,"holdout":year,"n":len(test),"development_n":{
                k:v[2]["development_n"] for k,v in fitted.items()},"fit_n":{
                k:v[2]["partitions"]["fit"] for k,v in fitted.items()},"models":{
                k:{**v["weighted_descriptive"],**{m:z for m,z in v["classification"]["balanced"]["weighted_descriptive"].items() if m!="confusion"}}
                for k,v in records.items()},"paired_point_deltas":pairs},allow_nan=False),flush=True)
        result["schemas"][schema]=report
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=Path("data/nhanes"))
    parser.add_argument("--output",type=Path,default=Path("artifacts/nhanes-v4a/report.json"))
    parser.add_argument("--trials",type=int,default=12)
    parser.add_argument("--bootstrap",type=int,default=200)
    args=parser.parse_args()
    if not 0<=args.trials<=150 or not 30<=args.bootstrap<=1000:
        raise ValueError("Invalid search budget")
    args.cache.mkdir(parents=True,exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cohorts={};sources=[];flow={}
    for year in sorted(DEVELOPMENT+HOLDOUT):
        frame,count,src=load_cycle(year,args.cache)
        cohorts[year]=frame;sources+=src;flow[str(year)]=count
        print(json.dumps({"cycle":year,"eligible":len(frame),"positive":int(frame.label.sum())}),flush=True)
    with threadpool_limits(limits=1):
        report=evaluate(cohorts,trials=args.trials,repetitions=args.bootstrap)
    report.update({"scope":"cross_sectional_public_survey_research_only","target":"DIQ010 self-reported prior professional diabetes diagnosis",
        "sources":sources,"cohort_flow":flow,"protocol":"v4a",
        "limitations":["2005–06 and 2011–12 are previously unused historical holdouts, not prospective validation.",
            "Cycle-specific assay shifts are not silently adjusted. Core features only; fasting expansion deferred.",
            "Fit unweighted; calibration and threshold selection equalize cycle contribution. Per-cycle test weights descriptive.",
            "Conformal coverage is empirical, not guaranteed under shift. Bootstrap approximate conditional on fitted models.",
            "No clinical validation or individual predictions."]})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
