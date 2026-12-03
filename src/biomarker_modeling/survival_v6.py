"""Unweighted censored survival benchmark, separate from binary NHANES models."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sksurv.util import Surv
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest,GradientBoostingSurvivalAnalysis
from sksurv.metrics import concordance_index_censored,concordance_index_ipcw,cumulative_dynamic_auc,integrated_brier_score,brier_score
from threadpoolctl import threadpool_limits
from .linked_mortality import load,FEATURES
from .nhanes_multicycle import check_cohorts

DEVELOPMENT=(2005,2007,2009,2011)
HOLDOUT=(2013,2015)
CAP=72.
TIMES=np.array([12.,18.,24.,30.,36.])


def survival_target(frame):
    # Strict cap: events at cap censored, avoids censoring-support boundary.
    return Surv.from_arrays((frame.event.eq(1)&frame.months.lt(CAP)).to_numpy(),frame.months.clip(lower=.5,upper=CAP).to_numpy(float))


def fit_models(train,extended=True):
    imp=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True);sc=StandardScaler()
    a=sc.fit_transform(imp.fit_transform(train[list(FEATURES)]));keep=a.std(axis=0)>1e-8
    x=lambda f:sc.transform(imp.transform(f[list(FEATURES)]))[:,keep]
    yt=survival_target(train)
    models={"cox":CoxPHSurvivalAnalysis(alpha=.1)}
    if extended:models.update(random_survival_forest=RandomSurvivalForest(n_estimators=100,min_samples_leaf=20,max_features="sqrt",max_depth=9,n_jobs=1,random_state=42),
        gradient_boosting_survival=GradientBoostingSurvivalAnalysis(n_estimators=150,max_depth=2,learning_rate=.05,random_state=42))
    if extended:
        from .deep_survival import DeepSurv
        models["deep_surv"]=DeepSurv()
    for m in models.values():m.fit(a[:,keep],yt)
    return models,x,yt


def evaluate(models,x,yt,test,times=TIMES):
    y=survival_target(test)
    # Restrict evaluation to prespecified interior time grid. No silent extrapolation.
    if times[-1]>=min(yt["time"].max(),y["time"].max()) or times[0]<y["time"].min():raise ValueError("Insufficient follow-up support")
    out={}
    for k,m in models.items():
        p=np.asarray([fn(times) for fn in m.predict_survival_function(x(test))])
        risk=m.predict(x(test))
        auc,mean=cumulative_dynamic_auc(yt,y,1-p,times)
        _,bs=brier_score(yt,y,p,times)
        out[k]={"harrell_c":float(concordance_index_censored(y["event"],y["time"],risk)[0]),
           "uno_c_tau36":float(concordance_index_ipcw(yt,y,risk,tau=36.)[0]),
           "auc_by_month":dict(zip(map(str,times),map(float,auc))),"mean_dynamic_auc":float(mean),
           "brier_by_month":dict(zip(map(str,times),map(float,bs))),"integrated_brier":float(integrated_brier_score(yt,y,p,times))}
    return {"n":len(test),"events_before72":int(y["event"].sum()),"models":out}


def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=Path("data/nhanes"))
    p.add_argument("--output",type=Path,default=Path("artifacts/survival-v6/report.json"));a=p.parse_args();a.cache.mkdir(parents=True,exist_ok=True)
    cohorts={};sources=[]
    for year in DEVELOPMENT+HOLDOUT:
        cohorts[year],s=load(year,a.cache);sources+=s
    check_cohorts(cohorts)
    train=pd.concat([cohorts[y] for y in DEVELOPMENT],ignore_index=True)
    with threadpool_limits(limits=1):
        models,x,yt=fit_models(train)
        tests={str(y):evaluate(models,x,yt,cohorts[y]) for y in HOLDOUT}
    report={"n_fit":len(train),"tests":tests,"sources":sources,"scope":"unweighted survival metrics; 2013 exploratory, 2015 first use for mortality endpoint",
        "limitations":["IPCW estimates censoring distribution in development; independent censoring and overlap assumptions may fail under cycle shift.",
         "72-month administrative cap; 12–36 month integrated Brier and AUC grid, not 60-month binary metrics.",
         "Public mortality time perturbation; no formal survey variance, clinical utility or independent prospective validation.",
         "Development outcomes can overlap later enrollment; no patient-level outputs."]}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps({"n_fit":len(train),"tests":tests},allow_nan=False),flush=True)
if __name__=="__main__":main()
