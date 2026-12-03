"""V7b: matched feature ablation, stable selection, and adaptive OOF ensembles.

All historical tests are exploratory reuse. No new endpoints or individual outputs.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from .accuracy_v7 import load_task,FIXED,operational_thresholds,paired_group
from .external_research import FoldSafeEstimator
from .nhanes import metrics
from .nhanes_advanced import factory,fit_calibrator,apply_calibrator,classification,uncertainty
from .nhanes_multicycle import folds_for,equal_cycle_weights
from .nhanes_v4c import convex_weights,TabMAdapter
from .nhanes_v3 import conformal_quantile,conformal_summary

SEED=42

def engineer(frame,names,task):
    """Only whitelisted existing predictor columns; no labels, IDs or future rows."""
    a=frame[list(names)].astype(float).replace([np.inf,-np.inf],np.nan)
    out={}
    def add(key,value):
        if key in a or key in out:raise ValueError("Duplicate engineered feature")
        out[key]=value
    def ratio(key,l,r):
        if l in a and r in a:add(key,a[l]/a[r].where(a[r]>0))
    def product(key,l,r):
        if l in a and r in a:add(key,a[l]*a[r])
    def log(key,k):
        if k in a:add(key,np.log1p(a[k].where(a[k]>=0)))
    if task.startswith("diabetes"):
        for k in ("fasting_insulin","triglycerides","uacr","creatinine","alt","ast","sii","fib4","homa_ir"):
            log("log_"+k,k)
        ratio("chol_hdl","total_cholesterol","hdl_cholesterol")
        ratio("glucose_hba1c","fasting_glucose","hba1c")
        ratio("waist_bmi","waist","bmi")
        ratio("hemoglobin_rbc","hemoglobin","rbc")
        product("age_bmi","age","bmi")
        product("age_hba1c","age","hba1c")
        product("bmi_hba1c","bmi","hba1c")
        product("waist_glucose","waist","fasting_glucose")
        if {"systolic","diastolic"}<=set(a):add("mean_arterial_pressure",(a.systolic+2*a.diastolic)/3)
        if {"fasting_glucose","hba1c"}<=set(a):add("glycemic_discordance",a.fasting_glucose-(28.7*a.hba1c-46.7))
        for key,cols in {"glycemic":["hba1c","fasting_glucose","fasting_insulin"],"renal":["creatinine","bun","uacr"],"cbc":["hemoglobin","rbc","mcv","platelets","neutrophils","lymphocytes"]}.items():
            cols=[k for k in cols if k in a]
            if cols:add(key+"_observed_fraction",a[cols].notna().mean(axis=1))
    elif task=="sepsis":
        for k in ("HR","Resp","MAP","SBP","Lactate","Creatinine","Glucose","WBC","Platelets","BUN","Temp"):
            if {k+"_min",k+"_max"}<=set(a):add(k+"_range",a[k+"_max"]-a[k+"_min"])
            ratio(k+"_relative_delta",k+"_delta",k+"_mean")
        ratio("shock_index","HR_last","SBP_last")
        ratio("modified_shock_index","HR_last","MAP_last")
        ratio("bun_creat","BUN_last","Creatinine_last")
        ratio("oxygenation_proxy","PaO2_last","FiO2_last") # only if both permitted predictors exist
        ratio("spo2_fio2","O2Sat_last","FiO2_last")
        for k in ("Lactate_last","Creatinine_last","BUN_last","WBC_last"):log("log_"+k,k)
        for key,cols in {"vital":["HR","Resp","MAP","Temp"],"lab":["Lactate","Creatinine","WBC","Platelets","Glucose"]}.items():
            c=[v+"_count" for v in cols if v+"_count" in a]
            if c:add(key+"_measurement_count",a[c].sum(axis=1,min_count=1))
    elif task=="readmission":
        for k in ("number_inpatient","number_emergency","number_outpatient","prior_total_visits","num_medications"):log("log_"+k,k)
        ratio("labs_per_day","num_lab_procedures","time_in_hospital")
        ratio("procedures_per_day","num_procedures","time_in_hospital")
        ratio("changed_med_fraction","changed_med_count","active_med_count")
        product("inpatient_emergency","number_inpatient","number_emergency")
        product("prior_visits_age","prior_total_visits","age_lower")
        product("medication_diagnosis_burden","num_medications","number_diagnoses")
        cols=[k for k in a if k.startswith("any_") and not k.endswith("missing")]
        if cols:add("chapter_count",a[cols].sum(axis=1,min_count=1))
    else:raise ValueError("Unknown task")
    if out:a=pd.concat([a,pd.DataFrame(out,index=a.index)],axis=1)
    return a.replace([np.inf,-np.inf],np.nan)

def stable_select(x,y,groups,fraction=.65):
    """Stability across grouped training subsets; impurity ranks are not causal."""
    n=x.shape[1];ranks=[];hits=[]
    if n<=2:return np.arange(n),np.ones(n)
    n_groups=len(np.unique(groups))
    if n_groups<2:raise ValueError("Selection needs at least two independent groups")
    folds=StratifiedGroupKFold(min(3,n_groups),shuffle=True,random_state=SEED).split(x,y,groups)
    count=max(2,min(n,int(np.ceil(n*fraction))))
    for ix,_ in folds:
        a=x[ix];valid=np.array([np.unique(c[np.isfinite(c)]).size>=2 for c in a.T])
        if not valid.any():raise ValueError("No informative attributes")
        imp=SimpleImputer(strategy="median",keep_empty_features=True)
        z=imp.fit_transform(a)
        model=ExtraTreesClassifier(n_estimators=64,min_samples_leaf=12,max_features=.8,n_jobs=1,random_state=SEED,class_weight="balanced")
        model.fit(z,y[ix]);importance=model.feature_importances_
        order=np.argsort(-np.where(valid,importance,-1),kind="stable")
        rank=np.empty(n);rank[order]=np.arange(n)
        ranks.append(1-rank/max(n-1,1))
        hit=np.zeros(n);hit[order[:min(count,int(valid.sum()))]]=1;hits.append(hit)
    stability=np.mean(hits,axis=0)
    score=np.mean(ranks,axis=0)+stability
    eligible=np.flatnonzero(stability>0)
    selected=eligible[np.argsort(-score[eligible],kind="stable")[:count]]
    return np.sort(selected),stability

def fit_branch(x,y,groups,kind,selected,extended=True):
    mask,stability=stable_select(x,y,groups) if selected else (np.arange(x.shape[1]),np.ones(x.shape[1]))
    if kind=="masked_autoencoder":
        from .masked_features import MaskedFeatureClassifier
        m=MaskedFeatureClassifier()
    elif kind=="tabm":m=TabMAdapter(epochs=16)
    else:m=factory(kind,1)
    m=FoldSafeEstimator(m).fit(x[:,mask],y)
    return lambda z:m.predict_proba(z[:,mask])[:,1],mask,stability

def fit_engine(parts,names,task,survey=False,extended=True,neural=False):
    train,cal,th,conf=parts
    group="SEQN" if survey else "group"
    sets=[set(f[group]) for f in parts]
    if any(sets[i]&sets[j] for i in range(len(sets)) for j in range(i)):raise ValueError("Development overlap")
    w=lambda f:equal_cycle_weights(f) if survey else np.ones(len(f))
    y=train.label.to_numpy();wt=w(train)
    groups=train.cycle.to_numpy() if survey else train.group.to_numpy()
    folds=folds_for(train)[0] if survey else list(StratifiedGroupKFold(3,shuffle=True,random_state=SEED).split(train,y,groups))
    feature_names=tuple(engineer(train,names,task).columns)
    x=lambda f:f[list(names)].to_numpy(float)
    z=lambda f:engineer(f,names,task).to_numpy(float)
    a,b=x(train),z(train)
    families=FIXED if extended else ("logistic_regression","hist_gradient_boosting")
    specs=[("base_"+k,k,False,False) for k in families]
    specs += [("engineered_"+k,k,True,False) for k in families]
    specs += [("selected_"+k,k,True,True) for k in (("catboost","xgboost","lightgbm","extra_trees") if extended else ("hist_gradient_boosting",))]
    if neural:specs += [("masked_autoencoder","masked_autoencoder",True,True),("tabm","tabm",True,True)]
    oof=np.full((len(y),len(specs)),np.nan);models={};selection={}
    # Selection is trained again inside every outer fold, never on its validation rows.
    # Compute each selection once per fold; share it across candidates.
    selected_by_fold=[stable_select(b[ix],y[ix],groups[ix]) for ix,_ in folds]
    full_selection=stable_select(b,y,groups)
    def build(k,xx,yy,sel):
        mask,stability=sel
        if k=="masked_autoencoder":
            from .masked_features import MaskedFeatureClassifier
            m=MaskedFeatureClassifier()
        elif k=="tabm":m=TabMAdapter(epochs=16)
        else:m=factory(k,1)
        m=FoldSafeEstimator(m).fit(xx[:,mask],yy)
        return lambda v:m.predict_proba(v[:,mask])[:,1]
    for j,(key,k,eng,sel) in enumerate(specs):
        xx=b if eng else a;allcols=(np.arange(xx.shape[1]),np.ones(xx.shape[1]))
        for i,(ix,va) in enumerate(folds):
            pred=build(k,xx[ix],y[ix],selected_by_fold[i] if sel else allcols)
            oof[va,j]=pred(xx[va])
        chosen=full_selection if sel else allcols
        models[key]=(eng,build(k,xx,y,chosen))
        if sel:selection[key]=[feature_names[i] for i in chosen[0]]
    if not np.isfinite(oof).all():raise ValueError("Incomplete OOF")
    keys=list(models);idx={k:i for i,k in enumerate(keys)}
    base=[i for i,k in enumerate(keys) if k.startswith("base_")]
    eng=[i for i,k in enumerate(keys) if k.startswith("engineered_")]
    sel=[i for i,k in enumerate(keys) if k.startswith("selected_")]
    def objective(p):return .5*roc_auc_score(y,p,sample_weight=wt)+.5*average_precision_score(y,p,sample_weight=wt)
    scores=np.array([objective(oof[:,i]) for i in range(len(keys))])
    top=list(np.argsort(-scores,kind="stable")[:min(6,len(keys))])
    sets={"fixed_ensemble":base,"engineered_ensemble":eng,"selected_ensemble":sel,"adaptive_ensemble":top}
    weights={k:convex_weights(oof[:,v],y,wt) for k,v in sets.items()}
    # Regularized second-level stack over diverse OOF predictions; no test selection.
    logits=lambda p:np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1-1e-6))
    stack=LogisticRegression(C=.05,max_iter=1000,random_state=SEED).fit(logits(oof[:,top]),y,sample_weight=wt/wt.mean())
    def raw(f):
        aa,bb=x(f),z(f)
        mat=np.column_stack([fn(bb if eng else aa) for eng,fn in models.values()])
        return {**{k:mat[:,idx[k]] for k in keys if k in ("masked_autoencoder","tabm")},
                **{k:mat[:,v]@weights[k] for k,v in sets.items()},
                "regularized_stack":stack.predict_proba(logits(mat[:,top]))[:,1]}
    ca,ta,co=map(raw,(cal,th,conf));frozen={}
    # Independent calibration; champion chosen on calibration partition, not test.
    for k in ca:
        m=fit_calibrator(ca[k],cal.label.to_numpy(),w(cal))
        p=apply_calibrator(m,ta[k]);cut=operational_thresholds(th.label.to_numpy(),p,w(th))
        q=conformal_quantile(conf.label.to_numpy(),apply_calibrator(m,co[k]))
        confidence=np.abs(p-cut["balanced"])
        coverage_cuts={str(c):float(np.quantile(confidence,1-c)) for c in (.5,.7,.8,.9,1.)}
        frozen[k]=(m,cut,q,coverage_cuts)
    cy=cal.label.to_numpy();cw=w(cal)
    champion=max(ca,key=lambda k:.5*roc_auc_score(cy,ca[k],sample_weight=cw)+.5*average_precision_score(cy,ca[k],sample_weight=cw))
    def score(test,repetitions=200):
        if any(ids&set(test[group]) for ids in [set(f[group]) for f in parts]):raise ValueError("Test overlap")
        p0=raw(test);yt=test.label.to_numpy();ww=test.weight.to_numpy() if survey else np.ones(len(test))
        pred={};cuts={};out={}
        for k,(m,cut,q,coverage_cuts) in frozen.items():
            p=apply_calibrator(m,p0[k]);pred[k]=p;cuts[k]=cut["balanced"]
            risk={}
            for level,t in coverage_cuts.items():
                keep=np.abs(p-cuts[k])>=t
                risk[level]={"coverage":float(np.average(keep,weights=ww)),"positive_coverage":float(np.average(keep[yt==1],weights=ww[yt==1])),
                    "negative_coverage":float(np.average(keep[yt==0],weights=ww[yt==0])),
                    "classification":classification(yt[keep],p[keep],cuts[k],ww[keep]) if keep.any() else None}
            out[k]={"probability":metrics(yt,p,ww),"classification":{n:classification(yt,p,t,ww) for n,t in cut.items()},
                 "conformal":conformal_summary(yt,p,q),"risk_coverage":risk}
        # Aggregated subgroup errors only; no small or individual groups.
        p=pred[champion];cut=cuts[champion];missing=~np.isfinite(x(test));rate=missing.mean(1)
        masks={"missing_0_10":rate<=.1,"missing_10_30":(rate>.1)&(rate<=.3),"missing_over_30":rate>.3}
        if "age" in names:
            for key,lo,hi in (("age20_39",20,40),("age40_59",40,60),("age60_plus",60,200)):
                masks[key]=test.age.ge(lo).to_numpy()&test.age.lt(hi).to_numpy()
        audit={}
        for key,mask in masks.items():
            n=int(mask.sum());pos=int(yt[mask].sum())
            audit[key]={"n":n,"positive":pos,"classification":classification(yt[mask],p[mask],cut,ww[mask])} if n>=100 and min(pos,n-pos)>=20 else {"suppressed":True}
        intervals=uncertainty(test,pred,cuts,"fixed_ensemble",repetitions) if survey else paired_group(yt,test.group.to_numpy(),pred,cuts,repetitions)
        return {"n":len(test),"positive":int(yt.sum()),"models":out,"error_audit":audit,"paired_intervals":intervals}
    return score,{"champion":champion,"feature_counts":{"original":len(names),"engineered":len(feature_names),"selected":len(full_selection[0])},
        "selected_features":selection,"stability":dict(zip(feature_names,map(float,full_selection[1]))),
        "development_candidate_scores":dict(zip(keys,map(float,scores))),
        "weights":{k:{keys[i]:float(v) for i,v in zip(sets[k],weights[k])} for k in sets},
        "stack_members":[keys[i] for i in top]}

def main():
    p=argparse.ArgumentParser();p.add_argument("--task",choices=["diabetes_full","diabetes_fasting","sepsis","readmission"],required=True)
    p.add_argument("--neural",action="store_true");p.add_argument("--cache",type=Path,default=Path("data/feature-v7b"))
    p.add_argument("--output",type=Path,default=Path("artifacts/v7b/report.json"));a=p.parse_args();a.cache.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        parts,tests,names,survey,sources=load_task(a.task,a.cache)
        score,settings=fit_engine(parts,names,a.task,survey,neural=a.neural)
        results={k:score(f) for k,f in tests.items()}
    report={"task":a.task,"settings":settings,"sources":sources,"tests":results,
       "limitations":["Historical test reuse, exploratory only.","Selection uses grouped training subsets and impurity ranks; no causal attribution.",
       "Meta-model trained on base OOF; adaptive member selection on same OOF may be optimistic; champion selected on development calibration.",
       "Risk-coverage thresholds selected on development, not clinical safety. No new endpoints or patient-level exports."]}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    for k,v in results.items():
        print(json.dumps({"task":a.task,"test":k,"n":v["n"],"positive":v["positive"],"champion":settings["champion"],
             "feature_counts":settings["feature_counts"],"models":{m:{**r["probability"],"balanced":r["classification"]["balanced"],"risk_coverage":r["risk_coverage"]} for m,r in v["models"].items()},
             "paired_intervals":v["paired_intervals"],"error_audit":v["error_audit"]},allow_nan=False),flush=True)
if __name__=="__main__":main()
