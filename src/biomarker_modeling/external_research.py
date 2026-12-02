"""Public external-source benchmarks: ICU mortality and diabetes readmission.

Separate endpoints. No clinical inference, individual prediction or model export.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
import zipfile
from urllib.request import Request,urlopen
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from .nhanes import metrics
from .nhanes_advanced import factory,fit_calibrator,apply_calibrator,thresholds,classification
from .nhanes_v3 import conformal_quantile,conformal_summary
from .nhanes_v4c import convex_weights
from .nhanes_multicycle import crossfit

PHYSIONET="https://physionet.org/files/challenge-2012/1.0.0/"
UCI="https://archive.ics.uci.edu/static/public/296/diabetes%2B130-us%2Bhospitals%2Bfor%2Byears%2B1999-2008.zip"
STATIC=("Age","Gender","Height","ICUType")
LABS=("Albumin","ALP","ALT","AST","Bilirubin","BUN","Cholesterol","Creatinine","Glucose","HCO3","HCT","K","Lactate","Mg","Na","PaCO2","PaO2","pH","Platelets","TropI","TropT","WBC")
VITALS=("HR","MAP","NIMAP","RespRate","Temp","SaO2","SysABP","DiasABP","NISysABP","NIDiasABP","GCS")
SERIES=LABS+VITALS
BASE_MODELS=("logistic_regression","hist_gradient_boosting","catboost","xgboost","lightgbm","extra_trees")
STATS=("last","first","min","max","mean","delta","slope_per_hour","count")


def download(url,cache,name,limit=40_000_000):
    path=cache/name
    if not path.exists():
        with urlopen(Request(url,headers={"User-Agent":"BiomarkerResearch/1.0"}),timeout=90) as r:
            data=r.read(limit+1)
        if not data or len(data)>limit:raise ValueError("Source size outside bounds")
        path.write_bytes(data)
    data=path.read_bytes()
    if not data or len(data)>limit:raise ValueError("Invalid cached source size")
    return data,{"url":url,"sha256":hashlib.sha256(data).hexdigest(),"bytes":len(data)}


def summarize_icu(frame,hours=48):
    if hours not in (24,48):raise ValueError("Unsupported landmark")
    if not {"Time","Parameter","Value"}.issubset(frame.columns):raise ValueError("Invalid ICU record schema")
    vals=pd.to_numeric(frame.Value,errors="coerce")
    times=frame.Time.astype(str).str.extract(r"^(\d+):([0-5]\d)$")
    minutes=pd.to_numeric(times[0],errors="coerce")*60+pd.to_numeric(times[1],errors="coerce")
    f=frame.assign(value=vals,minute=minutes)
    f=f.loc[np.isfinite(f.value)&f.value.ge(0)&f.minute.between(0,hours*60)].copy()
    ids=f.loc[f.Parameter.eq("RecordID"),"value"].unique()
    if len(ids)!=1 or ids[0]!=int(ids[0]):raise ValueError("Invalid ICU record id")
    out={"record_id":int(ids[0])}
    for key in STATIC:
        a=f.loc[f.Parameter.eq(key)&f.minute.eq(0),"value"]
        out[key]=float(a.iloc[-1]) if len(a) else np.nan
    for key in SERIES:
        a=f.loc[f.Parameter.eq(key),["minute","value"]].groupby("minute",as_index=False).value.mean().sort_values("minute")
        x=a.value.to_numpy();t=a.minute.to_numpy()
        d={s:np.nan for s in STATS};d["count"]=len(x)
        if len(x):
            d.update(last=float(x[-1]),first=float(x[0]),min=float(x.min()),max=float(x.max()),mean=float(x.mean()))
        if len(x)>1 and t[-1]>t[0]:
            d.update(delta=float(x[-1]-x[0]),slope_per_hour=float((x[-1]-x[0])*60/(t[-1]-t[0])))
        out.update({key+"_"+s:v for s,v in d.items()})
    return out


def read_icu(which,cache):
    if which not in ("a","b"):raise ValueError("Only public A/B selected; reserve C")
    name="set-"+which+".tar.gz"
    raw,s=download(PHYSIONET+name,cache,name)
    outcome,o=download(PHYSIONET+"Outcomes-"+which+".txt",cache,"Outcomes-"+which+".txt")
    labels=pd.read_csv(io.BytesIO(outcome))[["RecordID","In-hospital_death"]].rename(columns={"RecordID":"record_id","In-hospital_death":"label"})
    if labels.record_id.duplicated().any() or not labels.label.isin([0,1]).all():raise ValueError("Invalid outcome table")
    rows={24:[],48:[]}
    # Read member streams only; do not extract archive paths.
    with tarfile.open(fileobj=io.BytesIO(raw),mode="r:gz") as t:
        for m in t:
            if not m.isfile() or not m.name.endswith(".txt"):continue
            if m.size>500_000:raise ValueError("Unexpected ICU record size")
            v=pd.read_csv(t.extractfile(m))
            for hours in rows:rows[hours].append(summarize_icu(v,hours))
    frames={}
    for hours,records in rows.items():
        f=pd.DataFrame(records)
        if f.record_id.duplicated().any() or set(f.record_id)!=set(labels.record_id):raise ValueError("Incomplete or duplicated ICU linkage")
        f=f.merge(labels,on="record_id",validate="one_to_one")
        f["group"]=f.record_id
        frames[hours]=f
    return frames,[s,o]


def read_uci(cache):
    raw,s=download(UCI,cache,"uci-diabetes.zip")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=[x for x in z.namelist() if Path(x).name=="diabetic_data.csv"]
        if len(names)!=1 or z.getinfo(names[0]).file_size>40_000_000:raise ValueError("Invalid UCI archive")
        f=pd.read_csv(z.open(names[0]),keep_default_na=False,na_values=["?"])
    return prepare_uci(f),s


UCI_BASE=("age_lower","recorded_female","number_outpatient","number_emergency","number_inpatient")
UCI_EXTRA=("time_in_hospital","num_lab_procedures","num_procedures","num_medications","number_diagnoses","a1c_category","glucose_category")


def prepare_uci(f):
    f=f.copy()
    fields={"encounter_id","patient_nbr","readmitted","age","gender","discharge_disposition_id","A1Cresult","max_glu_serum",*UCI_BASE[2:],*UCI_EXTRA[:-2]}
    if not fields.issubset(f.columns) or f.encounter_id.duplicated().any():raise ValueError("Invalid encounter schema")
    f["age_lower"]=pd.to_numeric(f.age.astype(str).str.extract(r"^\[(\d+)-")[0],errors="coerce")
    f["recorded_female"]=f.gender.map({"Female":1.,"Male":0.})
    # Exclude deaths and hospice disposition; other disposition codes not predictors.
    f=f.loc[f.age_lower.ge(20)&f.patient_nbr.notna()&f.readmitted.isin(["<30",">30","NO"])&
            ~f.discharge_disposition_id.isin([11,13,14,19,20,21])].copy()
    f["label"]=f.readmitted.eq("<30").astype(int)
    f["group"]=f.patient_nbr
    f["a1c_category"]=f.A1Cresult.map({"None":0.,"Norm":1.,">7":2.,">8":3.})
    f["glucose_category"]=f.max_glu_serum.map({"None":0.,"Norm":1.,">200":2.,">300":3.})
    return f[["group","label",*UCI_BASE,*UCI_EXTRA]].reset_index(drop=True)


def split_grouped(frame,external=False):
    # Ten stratified group folds with deterministic role assignment.
    n=10
    folds=list(StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=42).split(frame,frame.label,frame.group))
    buckets=[b for _,b in folds]
    groups=[list(range(7 if external else 5)),[7 if external else 5],[8 if external else 6],[9 if external else 7]]
    if not external:groups.append([8,9])
    parts=tuple(frame.iloc[np.concatenate([buckets[i] for i in ix])].reset_index(drop=True) for ix in groups)
    seen=set()
    for p in parts:
        ids=set(p.group)
        if seen&ids or p.label.nunique()!=2:raise ValueError("Group leakage or invalid class balance")
        seen.update(ids)
    return parts


class FoldSafeEstimator:
    """Discard uninformative columns using only this estimator's training rows."""
    def __init__(self, estimator):
        self.estimator=estimator

    def fit(self,x,y):
        a=np.asarray(x,dtype=float)
        a=np.where(np.isfinite(a),a,np.nan)
        self.keep_=np.array([np.unique(col[np.isfinite(col)]).size>=2 for col in a.T],dtype=bool)
        # Exclude constant or all-missing columns, including rare measurements.
        if not self.keep_.any():
            raise ValueError("No varying observed training predictors")
        self.estimator.fit(a[:,self.keep_],y)
        return self

    def predict_proba(self,x):
        a=np.asarray(x,dtype=float)
        if a.ndim!=2 or a.shape[1]!=len(self.keep_):
            raise ValueError("Feature schema mismatch")
        a=np.where(np.isfinite(a),a,np.nan)
        return self.estimator.predict_proba(a[:,self.keep_])


def evaluate(parts,test,names,extended=True,bootstrap=0,additional_builders=None):
    train,cal,th,conf=parts
    groups=[set(p.group) for p in (*parts,test)]
    if any(groups[i]&groups[j] for i in range(len(groups)) for j in range(i)):raise ValueError("Group leakage")
    x=lambda p:p[list(names)].to_numpy(float)
    y=train.label.to_numpy()
    folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(train,y,train.group))
    families=BASE_MODELS if extended else ("logistic_regression","hist_gradient_boosting")
    models={};oof=[]
    builders={k:(lambda k=k:factory(k,1)) for k in families}
    builders.update(additional_builders or {})
    for k,create in builders.items():
        builder=lambda create=create:FoldSafeEstimator(create())
        oof.append(crossfit(builder,x(train),y,folds))
        m=builder();m.fit(x(train),y);models[k]=m
    w=convex_weights(np.column_stack(oof),y,np.ones(len(y)))
    def predict(frame):
        a=np.column_stack([m.predict_proba(x(frame))[:,1] for m in models.values()])
        return {**{k:a[:,i] for i,k in enumerate(models)},"weighted_stacking":a@w,"soft_vote":a.mean(1)}
    a,b,c=map(predict,(cal,th,conf));raw=predict(test);out={};probabilities={};cuts={}
    for k in a:
        fit=fit_calibrator(a[k],cal.label.to_numpy(),np.ones(len(cal)))
        cut=thresholds(th.label.to_numpy(),apply_calibrator(fit,b[k]),np.ones(len(th)))
        q=conformal_quantile(conf.label.to_numpy(),apply_calibrator(fit,c[k]))
        p=apply_calibrator(fit,raw[k])
        probabilities[k]=p;cuts[k]=cut["balanced"]
        out[k]={"probability":metrics(test.label,p),"classification":{key:classification(test.label,p,v) for key,v in cut.items()},
                "conformal":conformal_summary(test.label.to_numpy(),p,q),"thresholds":cut}
    return {"n_fit":len(train),"n_calibration":len(cal),"n_threshold":len(th),"n_conformal":len(conf),
            "n_test":len(test),"test_positive":int(test.label.sum()),"test_groups":int(test.group.nunique()),
            "always_negative_accuracy":float(1-test.label.mean()),"features":list(names),"ensemble_weights":dict(zip(builders,map(float,w))),"bootstrap":group_bootstrap(test.label.to_numpy(),test.group.to_numpy(),probabilities,cuts,bootstrap) if bootstrap else None,"final_fit_features":{k:[name for name,keep in zip(names,m.keep_) if keep] for k,m in models.items()},"models":out}


def icu_benchmark(cache):
    a,sa=read_icu("a",cache);b,sb=read_icu("b",cache)
    out={}
    for hours in (24,48):
        dev=a[hours];test=b[hours];parts=split_grouped(dev,external=True)
        for schema,names in {
            "last_measurements":STATIC+tuple(k+"_last" for k in SERIES),
            "longitudinal":STATIC+tuple(k+"_"+s for k in SERIES for s in STATS)}.items():
            key=f"{hours}h_{schema}";out[key]=evaluate(parts,test,names)
    return {"source":"PhysioNet Challenge 2012 v1.0.0, DOI 10.13026/C2N30K",
            "license":"ODC-BY 1.0","sources":sa+sb,
            "endpoint":"In-hospital mortality in adult ICU stays lasting at least 48 hours",
            "limitations":["Record/stay IDs, not patient IDs; patient-level overlap cannot be excluded.",
                           "24h evaluation restricted to cohort already selected for 48h stay; not all ICU admissions.",
                           "A/B same challenge source, not independent hospital validation; C not used.",
                           "Outcome-related descriptors excluded. Measurement timestamps, not verified result release times.",
                           "No clinical use or individual outputs."],"experiments":out}


def readmission_benchmark(cache):
    f,s=read_uci(cache);*parts,test=split_grouped(f)
    return {"source":"Clore et al. UCI Diabetes 130-US Hospitals 1999–2008, DOI 10.24432/C5230J",
            "license":"CC BY 4.0","sources":[s],"eligible_encounters":len(f),"eligible_patients":int(f.group.nunique()),
            "endpoint":"Recorded readmission <30 days after discharge",
            "limitations":["Discharge-time model; admission-time inference invalid.",
                           "Patient-grouped random split; no calendar or hospital identifiers for external split.",
                           "No direct readmission ascertainment outside source network; HbA1c/glucose are categorical.",
                           "Exclude deaths/hospice; no clinical use or individual outputs."],
            "experiments":{"baseline":evaluate(parts,test,UCI_BASE),"discharge_features":evaluate(parts,test,UCI_BASE+UCI_EXTRA)}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=["icu","readmission"],required=True)
    p.add_argument("--cache",type=Path,default=Path("data/external"))
    p.add_argument("--output",type=Path,default=Path("artifacts/external/report.json"))
    a=p.parse_args();a.cache.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        report=icu_benchmark(a.cache) if a.dataset=="icu" else readmission_benchmark(a.cache)
    for k,v in report["experiments"].items():
        print(json.dumps({"dataset":a.dataset,"experiment":k,"n_fit":v["n_fit"],"n_test":v["n_test"],
                          "test_positive":v["test_positive"],"always_negative_accuracy":v["always_negative_accuracy"],
                          "models":{m:{**r["probability"],**{k:z for k,z in r["classification"]["balanced"].items() if k!="confusion"}} for m,r in v["models"].items()}},allow_nan=False),flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()


def group_bootstrap(y,groups,probs,cuts,repetitions=200,seed=42):
    """Conditional percentile intervals, resample whole groups; no survey weighting."""
    y=np.asarray(y);groups=np.asarray(groups)
    ids,inv=np.unique(groups,return_inverse=True)
    rng=np.random.default_rng(seed);samples={k:[] for k in probs}
    for _ in range(repetitions):
        w=np.bincount(rng.integers(0,len(ids),len(ids)),minlength=len(ids))[inv]
        if any(w[y==c].sum()==0 for c in (0,1)):continue
        for k,p in probs.items():
            m=metrics(y,p,w);m.update(classification(y,p,cuts[k],w))
            samples[k].append([m["roc_auc"],m["average_precision"],m["brier_score"],m["balanced_accuracy"]])
    return {"unit":"recorded_group","requested":repetitions,"models":{k:{
         name:[float(v) for v in np.quantile(np.asarray(s)[:,i],[.025,.975])]
         for i,name in enumerate(("roc_auc","average_precision","brier_score","balanced_accuracy"))
         } for k,s in samples.items() if len(s)>=max(20,repetitions//2)}}
