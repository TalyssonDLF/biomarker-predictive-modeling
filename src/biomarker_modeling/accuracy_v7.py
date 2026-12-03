"""V7a: optimize existing endpoints only, using development-only search.

No new endpoints, datasets, clinical claims, or individual exports.
"""
import argparse,io,json,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import optuna
from sklearn.metrics import precision_recall_curve,roc_auc_score,average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from .nhanes import metrics
from .nhanes_advanced import factory,fit_calibrator,apply_calibrator,thresholds,classification,uncertainty
from .nhanes_v3 import search_space,tuned_model,conformal_quantile,conformal_summary
from .nhanes_multicycle import crossfit,split_cycles,folds_for,equal_cycle_weights,DEVELOPMENT,check_cohorts
from .nhanes_v4c import convex_weights,harmonize
from .external_research import FoldSafeEstimator,split_grouped,group_bootstrap,download,UCI
from .nhanes_v4b import load_harmonized,FAST_SCHEMAS,FULL_SCHEMAS,HOLDOUT
from .advanced_readmission import augment
from . import sepsis_research as sepsis

FAMILIES=("catboost","xgboost","lightgbm")
FIXED=("logistic_regression","hist_gradient_boosting","catboost","xgboost","lightgbm","extra_trees")


def operational_thresholds(y,p,w):
    out=thresholds(y,p,w)
    precision,recall,cuts=precision_recall_curve(y,p,sample_weight=w)
    # Final PR point has no finite threshold; exclude it.
    a,b=precision[:-1],recall[:-1]
    f2=np.divide(5*a*b,4*a+b,out=np.zeros_like(a),where=(4*a+b)>0)
    out["f2"]=float(cuts[np.argmax(f2)])
    valid=np.flatnonzero(b>=.5)
    if len(valid):out["precision_at_sensitivity_50"]=float(cuts[valid[np.argmax(a[valid])]])
    return out


def paired_group(y,groups,p,cuts,repetitions=200):
    ids,inv=np.unique(groups,return_inverse=True);rng=np.random.default_rng(42)
    base="fixed_ensemble";rows={k:[] for k in p if k!=base}
    def score(w,k):
        v=metrics(y,p[k],w)
        v.update(classification(y,p[k],cuts[k],w))
        return np.array([v["roc_auc"],v["average_precision"],v["balanced_accuracy"]])
    keys=("roc_auc","average_precision","balanced_accuracy")
    for _ in range(repetitions):
        w=np.bincount(rng.integers(0,len(ids),len(ids)),minlength=len(ids))[inv]
        if min(w[y==0].sum(),w[y==1].sum())==0:continue
        b=score(w,base)
        for k in rows:rows[k].append(score(w,k)-b)
    return {k:{name:np.quantile(np.asarray(v)[:,i],[.025,.975]).tolist()
            for i,name in enumerate(keys)} for k,v in rows.items() if len(v)>=max(20,repetitions//2)}


def fit_optimized(parts,names,survey=False,trials=12,extended=True):
    train,cal,th,conf=parts
    y=train.label.to_numpy()
    x=lambda f:f[list(names)].to_numpy(float)
    w=lambda f:equal_cycle_weights(f) if survey else np.ones(len(f))
    weights=w(train)
    folds=folds_for(train)[0] if survey else list(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(train,y,train.group))
    # All search objectives and ensemble weights are development-only.
    def objective(p):
        return .5*roc_auc_score(y,p,sample_weight=weights)+.5*average_precision_score(y,p,sample_weight=weights)
    fixed={};columns=[]
    for k in (FIXED if extended else ("logistic_regression","hist_gradient_boosting")):
        make=lambda k=k:FoldSafeEstimator(factory(k,1))
        columns.append(crossfit(make,x(train),y,folds));fixed[k]=make().fit(x(train),y)
    mix=convex_weights(np.column_stack(columns),y,weights)
    oof={"fixed_ensemble":np.column_stack(columns)@mix}
    models={};settings={}
    ratio=float(np.sum(y==0)/np.sum(y==1))
    for family in (FAMILIES if extended and trials else ()):
        def builder(params,power):
            k={"catboost":"scale_pos_weight","xgboost":"scale_pos_weight","lightgbm":"scale_pos_weight"}[family]
            return FoldSafeEstimator(tuned_model(family,{**params,k:max(1.,ratio**power)}))
        study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=42))
        def trial_score(trial):
            params=search_space(trial,family);power=trial.suggest_categorical("positive_weight_power",[0.,.25,.5,.75,1.])
            return objective(crossfit(lambda:builder(params,power),x(train),y,folds))
        study.optimize(trial_score,n_trials=trials,show_progress_bar=False)
        trial=optuna.trial.FixedTrial(study.best_params)
        params=search_space(trial,family);power=trial.suggest_categorical("positive_weight_power",[0.,.25,.5,.75,1.])
        key="tuned_"+family
        oof[key]=crossfit(lambda:builder(params,power),x(train),y,folds)
        models[key]=builder(params,power).fit(x(train),y)
        settings[key]={"params":params,"positive_weight":max(1.,ratio**power),"search_score":float(study.best_value)}
    # Champion chosen before any test predictions. Search scores are optimistic development scores.
    champion=max(oof,key=lambda k:objective(oof[k]))
    def raw(f):
        a=x(f);p=np.column_stack([m.predict_proba(a)[:,1] for m in fixed.values()])
        return {"fixed_ensemble":p@mix,**{k:m.predict_proba(a)[:,1] for k,m in models.items()}}
    a,b,c=map(raw,(cal,th,conf));frozen={}
    for k in a:
        m=fit_calibrator(a[k],cal.label.to_numpy(),w(cal))
        cut=operational_thresholds(th.label.to_numpy(),apply_calibrator(m,b[k]),w(th))
        q=conformal_quantile(conf.label.to_numpy(),apply_calibrator(m,c[k]))
        frozen[k]=(m,cut,q)
    def score(test,repetitions=200):
        group="SEQN" if survey else "group"
        if any(set(f[group])&set(test[group]) for f in parts):raise ValueError("Test overlap")
        p0=raw(test);yt=test.label.to_numpy();wt=test.weight.to_numpy() if survey else np.ones(len(test))
        pred={};cuts={};out={}
        for k,(m,cut,q) in frozen.items():
            p=apply_calibrator(m,p0[k]);pred[k]=p;cuts[k]=cut["balanced"]
            out[k]={"probability":metrics(yt,p,wt),"unweighted":metrics(yt,p),
                    "classification":{name:classification(yt,p,t,wt) for name,t in cut.items()},
                    "conformal":conformal_summary(yt,p,q),"thresholds":cut}
        intervals=uncertainty(test,pred,cuts,"fixed_ensemble",repetitions) if survey else paired_group(yt,test.group.to_numpy(),pred,cuts,repetitions)
        return {"n":len(test),"positive":int(yt.sum()),"all_negative_accuracy":float(np.average(yt==0,weights=wt)),
                "models":out,"paired_intervals":intervals}
    return score,{"champion":champion,"development_scores":{k:objective(p) for k,p in oof.items()},
           "fixed_weights":dict(zip(fixed,map(float,mix))),"tuning":settings,"partitions":list(map(len,parts)),
           "features":list(names)}


def load_task(task,cache):
    if task.startswith("diabetes"):
        fasting=task=="diabetes_fasting";cohorts={};sources=[]
        for year in sorted(DEVELOPMENT+HOLDOUT):
            a,b,s=load_harmonized(year,cache);cohorts[year]=harmonize(b if fasting else a,year);sources+=s
        check_cohorts(cohorts)
        parts=split_cycles({y:cohorts[y] for y in DEVELOPMENT})
        names=FAST_SCHEMAS["fasting_expanded"] if fasting else FULL_SCHEMAS["expanded"]
        return parts,{str(y):cohorts[y] for y in HOLDOUT},names,True,sources
    if task=="sepsis":
        a,s,flow=sepsis.load("A",cache);b,t,flow2=sepsis.load("B",cache)
        names=sepsis.STATIC+tuple(k+"_"+v for k in sepsis.SERIES for v in sepsis.STATS)
        return split_grouped(a,external=True),{"B":b},names,False,[s,t]
    if task=="readmission":
        raw,src=download(UCI,cache,"uci-diabetes.zip")
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names=[x for x in z.namelist() if Path(x).name=="diabetic_data.csv"]
            if len(names)!=1 or z.getinfo(names[0]).file_size>40_000_000:raise ValueError("Invalid archive")
            frame=pd.read_csv(z.open(names[0]),keep_default_na=False,na_values=["?"])
        f,names=augment(frame);*parts,test=split_grouped(f)
        return parts,{"grouped_test":test},names,False,[src]
    raise ValueError("Unsupported existing task")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=["diabetes_fasting","diabetes_full","sepsis","readmission"],required=True)
    p.add_argument("--trials",type=int,default=12);p.add_argument("--cache",type=Path,default=Path("data/accuracy-v7"))
    p.add_argument("--output",type=Path,default=Path("artifacts/v7a/report.json"))
    a=p.parse_args();a.cache.mkdir(parents=True,exist_ok=True)
    if not 1<=a.trials<=100:raise ValueError("Invalid search budget")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with threadpool_limits(limits=1):
        parts,tests,names,survey,sources=load_task(a.task,a.cache)
        score,settings=fit_optimized(parts,names,survey,a.trials)
        results={k:score(f) for k,f in tests.items()}
    report={"task":a.task,"scope":"exploratory reuse of existing test cohorts, no new endpoints","settings":settings,
        "sources":sources,"tests":results,"limitations":["All test cohorts previously examined; no independent clinical validation.",
        "Champion selected on development OOF; search scores optimistic. Paired intervals conditional on fitted models.",
        "NHANES weights descriptive, no formal survey inference; hospital groups follow prior protocols.",
        "Sepsis target is shifted label at exact hour 12, not clinical six-hour incident prediction.",
        "Class weighting and threshold optimization do not establish clinical utility."]}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    for k,v in results.items():
        print(json.dumps({"task":a.task,"test":k,"n":v["n"],"positive":v["positive"],"champion":settings["champion"],
          "models":{m:{**r["probability"],"balanced":r["classification"]["balanced"],"f2":r["classification"]["f2"],"precision_at_sensitivity_50":r["classification"].get("precision_at_sensitivity_50")} for m,r in v["models"].items()},"paired_intervals":v["paired_intervals"]},allow_nan=False),flush=True)
if __name__=="__main__":main()
