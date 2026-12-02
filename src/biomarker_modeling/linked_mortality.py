"""CDC 2019 linked mortality: time-to-event and fixed 60-month research."""
import argparse,io,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from threadpoolctl import threadpool_limits
from .nhanes import TABLES,SCHEMAS,fetch_xpt,prepare,metrics
from .external_research import download
from .nhanes_multicycle import check_cohorts,split_cycles,equal_cycle_weights
from .nhanes_advanced import factory,fit_calibrator,apply_calibrator,thresholds,classification
from .nhanes_v3 import conformal_quantile,conformal_summary

BASE="https://ftp.cdc.gov/pub/health_statistics/nchs/datalinkage/linked_mortality/"
DEVELOPMENT=(2005,2007,2009,2011)
TEST=(2013,)
HORIZON=60
FEATURES=SCHEMAS["lab_with_hba1c"]


def parse_lmf(raw):
    f=pd.read_fwf(io.BytesIO(raw),colspecs=[(0,6),(14,15),(15,16),(45,48)],
             names=["SEQN","eligstat","event","months"],header=None,na_values=["."],dtype=float)
    if f.SEQN.isna().any() or f.SEQN.duplicated().any():raise ValueError("Invalid mortality linkage")
    f=f.loc[f.eligstat.eq(1)&f.event.isin([0,1])&f.months.notna()&f.months.ge(0)].copy()
    return f


def load(year,cache):
    name=f"NHANES_{year}_{year+1}_MORT_2019_PUBLIC.dat"
    raw,src=download(BASE+name,cache,name);lmf=parse_lmf(raw)
    frames={};sources=[src]
    for component in TABLES:
        if component=="DIQ":continue
        frames[component],s=fetch_xpt(year,component,cache);sources.append(s)
    # prepare expects two labels; use mortality status, NOT diabetes questionnaire eligibility.
    frames["DIQ"]=lmf[["SEQN","event"]].rename(columns={"event":"label"}).assign(label=lambda f:np.where(f.label.eq(1),1,2))
    frame,_=prepare(frames)
    frame=frame.merge(lmf[["SEQN","months","event"]],on="SEQN",validate="one_to_one")
    if year==2005:
        frame["creatinine"]=(-.016+.978*frame.creatinine).where(lambda x:x.gt(0))
        frame["bun_creatinine_ratio"]=frame.bun/frame.creatinine.where(frame.creatinine.gt(0))
    frame["event_horizon"]=(frame.event.eq(1)&frame.months.le(HORIZON)).astype(int)
    frame["known_horizon"]=frame.event_horizon.eq(1)|frame.months.ge(HORIZON)
    frame["duration"]=frame.months.clip(lower=.5,upper=HORIZON)
    # Splits stratified on observed event by horizon; censored early retained for survival fit.
    frame["label"]=frame.event_horizon
    return frame,sources


def known(f):return f.loc[f.known_horizon].copy()


def experiment(cohorts,development=DEVELOPMENT,holdout=TEST):
    check_cohorts(cohorts)
    if set(development)&set(holdout):raise ValueError("Cycle overlap")
    train,cal,th,conf=split_cycles({y:cohorts[y] for y in development})
    imp=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)
    scale=StandardScaler()
    z=scale.fit_transform(imp.fit_transform(train[list(FEATURES)]));keep=z.std(axis=0)>1e-8
    names=["x"+str(i) for i in range(int(keep.sum()))]
    def x(f):return pd.DataFrame(scale.transform(imp.transform(f[list(FEATURES)]))[:,keep],columns=names)
    cox=CoxPHFitter(penalizer=.1)
    t=pd.DataFrame(z[:,keep],columns=names);t["duration"]=train.duration.to_numpy();t["event"]=train.event_horizon.to_numpy()
    cox.fit(t,duration_col="duration",event_col="event")
    def risk(f):return 1-cox.predict_survival_function(x(f),times=[HORIZON]).iloc[0].to_numpy()
    # Separate classifier baseline trained on complete fixed-horizon status only.
    kt=known(train);m=factory("catboost",1);m.fit(kt[list(FEATURES)].to_numpy(float),kt.label.to_numpy())
    builders={"cox":risk,"catboost_fixed_horizon":lambda f:m.predict_proba(f[list(FEATURES)].to_numpy(float))[:,1]}
    records={}
    for name,predict in builders.items():
        a,b,c=map(known,(cal,th,conf))
        calibrator=fit_calibrator(predict(a),a.label.to_numpy(),equal_cycle_weights(a))
        cut=thresholds(b.label.to_numpy(),apply_calibrator(calibrator,predict(b)),equal_cycle_weights(b))
        q=conformal_quantile(c.label.to_numpy(),apply_calibrator(calibrator,predict(c)))
        records[name]={}
        for year in holdout:
            alltest=cohorts[year];test=known(alltest);p=apply_calibrator(calibrator,predict(test));y=test.label.to_numpy()
            row={"n":len(test),"early_censored_excluded":len(alltest)-len(test),"positive":int(y.sum()),
                 "weighted_descriptive":metrics(y,p,test.weight),"unweighted":metrics(y,p),
                 "classification":{k:classification(y,p,v,test.weight) for k,v in cut.items()},
                 "conformal":conformal_summary(y,p,q)}
            if name=="cox":
                row["harrell_c_unweighted"]=float(concordance_index(alltest.duration,-cox.predict_partial_hazard(x(alltest)).to_numpy(),alltest.event_horizon))
            records[name][str(year)]=row
            print(json.dumps({"model":name,"cycle":year,**row},allow_nan=False),flush=True)
    return {"development_n":sum(map(len,(train,cal,th,conf))),"fit_n":len(train),"models":records}


def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=Path("data/nhanes"))
    p.add_argument("--output",type=Path,default=Path("artifacts/linked-mortality/report.json"))
    a=p.parse_args();a.cache.mkdir(parents=True,exist_ok=True);cohorts={};sources=[]
    for year in DEVELOPMENT+TEST:
        cohorts[year],s=load(year,a.cache);sources+=s
    with threadpool_limits(limits=1):report=experiment(cohorts)
    report.update({"scope":"public mortality linkage research only","horizon_months":HORIZON,"sources":sources,
        "development_cycles":list(DEVELOPMENT),"test_cycles":list(TEST),
        "limitations":["Public mortality follow-up months may be perturbed. Not independent clinical validation.",
        "Cox uses administrative truncation at 60 months and observed censoring; tied months and zero month mapped to .5.",
        "Fixed-horizon evaluation excludes early-censored unknown outcomes; no IPCW or formal survey inference.",
        "Earlier-cycle outcome follow-up may overlap later baseline dates; not a prospective deployment simulation.",
        "MEC weights descriptive, not mortality-linkage adjusted; fit unweighted.",
        "No clinical decision, individual predictions or model export."]})
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":main()
