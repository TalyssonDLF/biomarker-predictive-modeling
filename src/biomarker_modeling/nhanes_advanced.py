"""Research experiment v2: tuning, nonlinear models, ensemble and threshold audit.

2015-16 development only; 2017-18 reused exploratory comparison;
2021-23 first-use temporal evaluation. No clinical inference or weight export.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from .model_registry import build_model
from .nhanes import SCHEMAS, load_cycle, cohort_summary, metrics
from .panel_benchmark import _logits

SCHEMA_NAMES = ("lab_without_hba1c", "lab_with_hba1c")
SEED = 42


def factory(name, variant, seed=SEED):
    if name == "spline_logistic":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
            SplineTransformer(n_knots=4 if variant==0 else 6, degree=2, extrapolation="constant"),
            StandardScaler(), LogisticRegression(C=.1 if variant==0 else 1, max_iter=2000))
    if name == "extra_trees":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
            ExtraTreesClassifier(n_estimators=160, min_samples_leaf=5 if variant==0 else 15,
                max_features=.8, random_state=seed, n_jobs=1))
    model=build_model(name,seed)
    if variant==0:
        return model
    params={
        "logistic_regression":{"logisticregression__C":.1},
        "hist_gradient_boosting":{"max_iter":180,"max_leaf_nodes":7,"learning_rate":.05,"l2_regularization":2},
        "catboost":{"iterations":300,"depth":3,"learning_rate":.035,"l2_leaf_reg":8},
        "xgboost":{"n_estimators":300,"max_depth":3,"learning_rate":.035,"subsample":.85,"colsample_bytree":.85,"reg_lambda":5},
        "lightgbm":{"n_estimators":300,"max_depth":3,"num_leaves":7,"learning_rate":.035,"min_child_samples":30,"reg_lambda":3},
    }
    return model.set_params(**params[name])


def split_development(frame,seed=SEED):
    train, rest=train_test_split(frame,test_size=.30,random_state=seed,stratify=frame.label)
    cal, threshold=train_test_split(rest,test_size=.5,random_state=seed+1,stratify=rest.label)
    parts=(train,cal,threshold)
    if any(len(set(p.SEQN))!=len(p) or p.label.nunique()!=2 for p in parts):
        raise ValueError("Invalid development partition")
    if any(set(parts[i].SEQN)&set(parts[j].SEQN) for i,j in ((0,1),(0,2),(1,2))):
        raise ValueError("Participant leakage")
    return parts


def tune(x,y,w,extended=True,seed=SEED):
    families=["logistic_regression","hist_gradient_boosting","spline_logistic","extra_trees"]
    if extended:
        families+=["catboost","xgboost","lightgbm"]
    folds=list(StratifiedKFold(3,shuffle=True,random_state=seed).split(x,y))
    selected={}
    for family in families:
        scores=[]
        for variant in (0,1):
            pred=np.zeros(len(y))
            for a,b in folds:
                model=factory(family,variant,seed)
                model.fit(x[a],y[a])
                pred[b]=model.predict_proba(x[b])[:,1]
            scores.append(float(average_precision_score(y,pred,sample_weight=w)))
        best=int(np.argmax(scores))
        selected[family]={"variant":best,"cv_average_precision":scores[best],
                          "candidate_scores":scores}
    return selected


def fit_calibrator(p,y,w):
    return LogisticRegression(max_iter=1000,random_state=SEED).fit(
        _logits(p),y,sample_weight=w/np.mean(w))


def apply_calibrator(model,p):
    return model.predict_proba(_logits(p))[:,1]


def thresholds(y,p,w):
    fpr,tpr,cut=roc_curve(y,p,sample_weight=w,drop_intermediate=False)
    valid=np.flatnonzero(np.isfinite(cut)&(cut>=0)&(cut<=1))
    if not len(valid):
        raise ValueError("No finite threshold")
    # Tie: choose the highest threshold (roc_curve returns descending cutoffs).
    best=valid[np.argmax((tpr-fpr)[valid])]
    sens=valid[tpr[valid]>=.90]
    return {"balanced":float(cut[best]),"fixed_0_5":.5,
            "sensitivity_90":float(cut[sens[0]]) if len(sens) else 0.0}


def classification(y,p,threshold,w=None):
    y=np.asarray(y); pred=np.asarray(p)>=threshold
    w=np.ones(len(y)) if w is None else np.asarray(w)
    tp=float(w[(y==1)&pred].sum()); fn=float(w[(y==1)&~pred].sum())
    tn=float(w[(y==0)&~pred].sum()); fp=float(w[(y==0)&pred].sum())
    def div(a,b):
        return a/b if b>0 else None
    sensitivity=div(tp,tp+fn); specificity=div(tn,tn+fp)
    return {"accuracy":div(tp+tn,tp+tn+fp+fn),
            "balanced_accuracy":(sensitivity+specificity)/2 if sensitivity is not None and specificity is not None else None,
            "sensitivity":sensitivity,"specificity":specificity,"precision":div(tp,tp+fp),
            "npv":div(tn,tn+fn),"f1":div(2*tp,2*tp+fp+fn),
            "confusion":{"tn":tn,"fp":fp,"fn":fn,"tp":tp}}


def score(y,p,threshold,w):
    result=metrics(y,p,w)
    result.update(classification(y,p,threshold,w))
    result.pop("confusion")
    return result


def subgroup_report(frame,p,cut):
    result={}
    masks={"recorded_male":frame.sex_code.eq(0),"recorded_female":frame.sex_code.eq(1),
           "age_20_39":frame.age.between(20,39),"age_40_59":frame.age.between(40,59),
           "age_60_plus":frame.age.ge(60)}
    for key,mask in masks.items():
        a=mask.to_numpy(); y=frame.label.to_numpy()[a]
        if len(y)<100 or min(np.sum(y==0),np.sum(y==1))<20:
            result[key]={"suppressed":True}
            continue
        result[key]={"n":len(y),"positive":int(y.sum()),
                     "weighted_descriptive":score(y,p[a],cut,frame.weight.to_numpy()[a])}
    return result


def replicate_weights(frame, repetitions, seed=SEED):
    """Approximate rescaled PSU bootstrap, conditional on observed cohort.
    Not a full NHANES domain-analysis variance implementation.
    """
    w=frame.weight.to_numpy()
    strata=frame.stratum.to_numpy(); psu=frame.psu.to_numpy()
    if not np.isfinite(strata).all() or not np.isfinite(psu).all():
        raise ValueError("Missing survey design variables")
    groups=[]
    for s in np.unique(strata):
        ids=np.unique(psu[strata==s])
        if len(ids)<2:
            raise ValueError("Singleton stratum: survey interval unavailable")
        groups.append([np.flatnonzero((strata==s)&(psu==g)) for g in ids])
    rng=np.random.default_rng(seed)
    for _ in range(repetitions):
        rw=np.zeros(len(w))
        for indices in groups:
            k=len(indices)
            sampled=rng.integers(0,k,k-1)
            counts=np.bincount(sampled,minlength=k)
            for j,ix in enumerate(indices):
                rw[ix]=w[ix]*counts[j]*k/(k-1)
        yield rw


def uncertainty(frame, predictions, cuts, baseline, repetitions=200):
    y=frame.label.to_numpy()
    values={key:[] for key in predictions}
    paired={key:[] for key in predictions if key!=baseline}
    keys=("roc_auc","average_precision","brier_score","accuracy","balanced_accuracy",
          "sensitivity","specificity","f1")
    try:
        for rw in replicate_weights(frame,repetitions):
            if min(rw[y==0].sum(),rw[y==1].sum())<=0:
                continue
            keep=rw>0
            scores={key:score(y[keep],p[keep],cuts[key],rw[keep])
                    for key,p in predictions.items()}
            for key,record in scores.items():
                values[key].append([record[m] for m in keys])
                if key!=baseline:
                    paired[key].append([record[m]-scores[baseline][m]
                        if record[m] is not None and scores[baseline][m] is not None else np.nan for m in keys])
    except ValueError as exc:
        return {"status":"unavailable","reason":str(exc)}
    def intervals(rows):
        if len(rows)<max(30,int(repetitions*.8)):
            return {}
        a=np.asarray(rows,dtype=float)
        out={}
        for j,key in enumerate(keys):
            column=a[:,j];column=column[np.isfinite(column)]
            if len(column)>=max(30,int(repetitions*.8)):
                out[key]=[float(v) for v in np.quantile(column,[.025,.975])]
        return out
    return {"status":"exploratory_approximation","replicates_requested":repetitions,
            "replicates_valid":len(values[baseline]),
            "method":"rescaled masked-PSU bootstrap within observed strata; conditional on fitted models and eligible cohort, percentile intervals; not full survey domain inference",
            "intervals_95":{k:intervals(v) for k,v in values.items()},
            "paired_delta_vs_baseline_95":{k:intervals(v) for k,v in paired.items()},
            "baseline":baseline}


def evaluate(development, tests, extended=True, repetitions=200):
    train,cal,threshold=split_development(development)
    if any(set(development.SEQN)&set(frame.SEQN) for frame in tests.values()):
        raise ValueError("Development/test participant overlap")
    if len(tests)>1:
        frames=list(tests.values())
        if set(frames[0].SEQN)&set(frames[1].SEQN):
            raise ValueError("Test cycles overlap")
    report={"development":{"fit":cohort_summary(train),"calibration":cohort_summary(cal),
                           "threshold":cohort_summary(threshold)},"schemas":{}}
    # Fit and freeze ALL models, calibration and thresholds before scoring either test cycle.
    frozen={}
    for schema in ("hba1c_baseline",)+SCHEMA_NAMES:
        names=list(SCHEMAS[schema])
        x=train[names].to_numpy(float);y=train.label.to_numpy();w=train.weight.to_numpy()
        selected=tune(x,y,w,extended) if schema in SCHEMA_NAMES else {
            "logistic_regression":{"variant":0,"cv_average_precision":None}}
        models={}
        for name,setting in selected.items():
            model=factory(name,setting["variant"]);model.fit(x,y)
            models[name]=model
        leaders=sorted(selected,key=lambda k: -(selected[k]["cv_average_precision"] or 0))[:3]
        def raw_all(frame):
            a=frame[names].to_numpy(float)
            out={key:m.predict_proba(a)[:,1] for key,m in models.items()}
            if schema in SCHEMA_NAMES:
                out["soft_vote_top3"]=np.mean([out[key] for key in leaders],axis=0)
            return out
        cal_raw=raw_all(cal); threshold_raw=raw_all(threshold)
        for name in cal_raw:
            calibration=fit_calibrator(cal_raw[name],cal.label.to_numpy(),cal.weight.to_numpy())
            p=apply_calibrator(calibration,threshold_raw[name])
            cuts=thresholds(threshold.label.to_numpy(),p,threshold.weight.to_numpy())
            # Freeze separate raw models and names rather than capture loop variables.
            frozen[f"{name}:{schema}"]=(names,models.copy(),leaders.copy(),name,calibration,cuts)
        report["schemas"][schema]={"features":names,"tuning":selected,
                                   "ensemble_members":leaders if schema in SCHEMA_NAMES else []}
    for cycle,frame in tests.items():
        y=frame.label.to_numpy(); w=frame.weight.to_numpy()
        results={}; preds={}; cuts={}
        for key,(names,models,leaders,name,calibration,threshold_set) in frozen.items():
            x=frame[names].to_numpy(float)
            raw=(np.mean([models[k].predict_proba(x)[:,1] for k in leaders],axis=0)
                 if name=="soft_vote_top3" else models[name].predict_proba(x)[:,1])
            p=apply_calibrator(calibration,raw);preds[key]=p;cuts[key]=threshold_set["balanced"]
            results[key]={"probability_weighted_descriptive":metrics(y,p,w),
                          "probability_unweighted":metrics(y,p),
                          "thresholds":threshold_set,"classification":{},
                          "subgroups_balanced_threshold":subgroup_report(frame,p,cuts[key])}
            for label,cut in threshold_set.items():
                results[key]["classification"][label]={
                    "unweighted":classification(y,p,cut),
                    "weighted_descriptive":classification(y,p,cut,w)}
        baseline="logistic_regression:hba1c_baseline"
        report[cycle]={"cohort":cohort_summary(frame),"models":results,
                       "all_negative_baseline_accuracy_weighted":float(np.average(y==0,weights=w)),
                       "uncertainty":uncertainty(frame,preds,cuts,baseline,repetitions)}
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=Path("data/nhanes"))
    parser.add_argument("--output",type=Path,default=Path("artifacts/nhanes-v2/report.json"))
    parser.add_argument("--bootstrap",type=int,default=200)
    parser.add_argument("--extended",action="store_true")
    args=parser.parse_args()
    if not 30<=args.bootstrap<=1000:
        raise ValueError("Bootstrap repetitions must be 30–1000")
    args.cache.mkdir(parents=True,exist_ok=True)
    dev,flow,sources=load_cycle(2015,args.cache)
    old,oldflow,oldsrc=load_cycle(2017,args.cache)
    fresh,newflow,newsrc=load_cycle(2021,args.cache)
    with threadpool_limits(limits=1):
        report=evaluate(dev,{"2017_2018_exploratory":old,"2021_2023_first_use":fresh},
                        extended=args.extended,repetitions=args.bootstrap)
    report.update({"scope":"cross_sectional_research_not_clinical_validation",
        "experiment_version":2,"target":"DIQ010 self-reported prior professional diabetes diagnosis",
        "cohort_flow":{"2015_2016":flow,"2017_2018":oldflow,"2021_2023":newflow},
        "sources":sources+oldsrc+newsrc,"seed":SEED,
        "weights":"2015–18 MEC; 2021–23 WTPH2YR phlebotomy; descriptive only",
        "limitations":["2017–18 metrics previously inspected; exploratory reuse.",
                       "2021–23 first-use temporal evaluation, not a Brazilian clinical validation.",
                       "Confidence intervals approximate, conditional on fixed models and observed cohort; no full domain variance or multiplicity adjustment.",
                       "Sensitivity target is selected in development only, not guaranteed on test.",
                       "No individual scores or fitted artifacts are exported."]})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    for cycle in ("2017_2018_exploratory","2021_2023_first_use"):
        print(json.dumps({"cycle":cycle,"n":report[cycle]["cohort"]["n"],
            "uncertainty_status":report[cycle]["uncertainty"]["status"],
            "models":{k:{**v["probability_weighted_descriptive"],
                          **{m:x for m,x in v["classification"]["balanced"]["weighted_descriptive"].items() if m!="confusion"}}
                      for k,v in report[cycle]["models"].items()}},indent=2,allow_nan=False))


if __name__=="__main__":
    main()
