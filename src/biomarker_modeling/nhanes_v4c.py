"""V4c: route-specific calibration, convex OOF ensemble, assay sensitivity and error audits.
Previously inspected cycles are exploratory. No individual records or clinical output.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import optuna
from scipy.optimize import minimize
from sklearn.metrics import log_loss
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .nhanes import metrics
from .nhanes_expanded import derived
from .nhanes_v4b import load_harmonized, FULL_SCHEMAS, FAST_SCHEMAS, routing, stress_mask, freeze_route
from .nhanes_multicycle import DEVELOPMENT, check_cohorts, split_cycles, folds_for, crossfit, equal_cycle_weights, tune_catboost
from .nhanes_advanced import factory, fit_calibrator, apply_calibrator, thresholds, classification
from .nhanes_v3 import conformal_quantile, conformal_summary, tuned_model

HOLDOUT=(2003,2005,2011)
BASE=("logistic_regression","hist_gradient_boosting","catboost","xgboost","lightgbm","extra_trees")


def harmonize(frame,year):
    f=frame.copy()
    # CDC BIOPRO_D: standard creatinine = -0.016 + 0.978 * original mg/dL.
    # 2007 values already corrected in released file. Never double-correct.
    if year==2005:
        f["creatinine"]=(-.016+.978*f.creatinine).where(lambda x:x.gt(0))
    f["bun_creatinine_ratio"]=f.bun/f.creatinine.where(f.creatinine.gt(0))
    return derived(f)


class TabMAdapter:
    """Actual upstream TabM, independent fold preprocessing; CPU budget."""
    def __init__(self,epochs=12,seed=42):
        self.epochs=epochs;self.seed=seed
    def fit(self,x,y):
        import torch
        from tabm import TabM
        torch.manual_seed(self.seed);torch.set_num_threads(1)
        self.imputer=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)
        self.scaler=StandardScaler()
        a=torch.tensor(self.scaler.fit_transform(self.imputer.fit_transform(x)),dtype=torch.float32)
        y=torch.tensor(y,dtype=torch.float32)
        self.model=TabM.make(n_num_features=a.shape[1],d_out=1,k=8,n_blocks=2,d_block=64)
        optim=torch.optim.AdamW(self.model.parameters(),lr=.002,weight_decay=.0003)
        self.model.train()
        for _ in range(self.epochs):
            for ix in torch.randperm(len(a)).split(256):
                optim.zero_grad()
                logits=self.model(a[ix]).squeeze(-1)
                loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y[ix,None].expand_as(logits))
                loss.backward();optim.step()
        self.model.eval()
        return self
    def predict_proba(self,x):
        import torch
        a=torch.tensor(self.scaler.transform(self.imputer.transform(x)),dtype=torch.float32)
        with torch.no_grad():
            p=torch.cat([torch.sigmoid(self.model(b).squeeze(-1)).mean(1) for b in a.split(256)]).numpy()
        return np.column_stack([1-p,p])


def convex_weights(p,y,w):
    p=np.asarray(p,float);w=np.asarray(w,float);k=p.shape[1]
    def loss(a):
        return log_loss(y,np.clip(p@a,1e-7,1-1e-7),sample_weight=w,labels=[0,1])+.002*np.sum(a*a)
    r=minimize(loss,np.ones(k)/k,method="SLSQP",bounds=[(0.,1.)]*k,
               constraints=[{"type":"eq","fun":lambda a:a.sum()-1}],options={"maxiter":300,"ftol":1e-10})
    if not r.success or not np.isfinite(r.x).all():
        raise ValueError("Convex ensemble optimization failed")
    a=np.clip(r.x,0,1)
    return a/a.sum()


def fit_expert(parts,names,tabm=False,trials=0,extended=True):
    train,cal,th,conf=parts
    x=train[list(names)].to_numpy(float);y=train.label.to_numpy()
    folds,kind=folds_for(train)
    builders={k:(lambda k=k:factory(k,1)) for k in (BASE if extended else ("logistic_regression","hist_gradient_boosting","extra_trees"))}
    if tabm:builders["tabm"]=TabMAdapter
    models={};oof=[]
    for k,builder in builders.items():
        oof.append(crossfit(builder,x,y,folds));model=builder();model.fit(x,y);models[k]=model
    weights=convex_weights(np.column_stack(oof),y,equal_cycle_weights(train))
    # Tuned CatBoost is separate, not used in OOF optimization.
    search=None
    if trials:
        params,search=tune_catboost(train,names,folds,trials)
        model=tuned_model("catboost",params);model.fit(x,y);models["catboost_pareto"]=model
    def predict(frame):
        a=frame[list(names)].to_numpy(float)
        p=np.column_stack([models[k].predict_proba(a)[:,1] for k in builders])
        out={k:p[:,i] for i,k in enumerate(builders)}
        out["weighted_stacking"]=p@weights
        out["soft_vote"]=p.mean(1)
        if "catboost_pareto" in models:out["catboost_pareto"]=models["catboost_pareto"].predict_proba(a)[:,1]
        return out
    a,b,c=map(predict,(cal,th,conf));frozen={}
    for k in a:
        m=fit_calibrator(a[k],cal.label.to_numpy(),equal_cycle_weights(cal))
        cut=thresholds(th.label.to_numpy(),apply_calibrator(m,b[k]),equal_cycle_weights(th))
        q=conformal_quantile(conf.label.to_numpy(),apply_calibrator(m,c[k]))
        frozen[k]=(m,cut,q)
    return predict,frozen,{"names":list(names),"weights":dict(zip(builders,map(float,weights))),"fold_type":kind,"search":search}


def error_audit(frame,p,cuts,paths):
    y=frame.label.to_numpy();w=frame.weight.to_numpy();pred=p>=cuts
    groups={"all":np.ones(len(y),bool),"age_20_39":frame.age.between(20,39).to_numpy(),
            "age_40_59":frame.age.between(40,59).to_numpy(),"age_60_plus":frame.age.ge(60).to_numpy(),
            "recorded_male":frame.sex_code.eq(0).to_numpy(),"recorded_female":frame.sex_code.eq(1).to_numpy()}
    groups.update({"route_"+str(k):paths==k for k in np.unique(paths)})
    out={}
    for key,mask in groups.items():
        if mask.sum()<100 or min(np.sum(y[mask]==0),np.sum(y[mask]==1))<20:
            out[key]={"suppressed":True};continue
        fp=mask&(y==0)&pred;fn=mask&(y==1)&~pred
        out[key]={"n":int(mask.sum()),"false_positive":int(fp.sum()),"false_negative":int(fn.sum()),
                  "weighted_fpr":float(w[fp].sum()/w[mask&(y==0)].sum()),
                  "weighted_fnr":float(w[fn].sum()/w[mask&(y==1)].sum())}
    return out


def route_predict(fitted,frame,fasting):
    paths=routing(frame,fasting);p=np.zeros(len(frame));cuts=np.zeros(len(frame));q=np.zeros(len(frame))
    for key in np.unique(paths):
        mask=paths==key
        predict,frozen,_=fitted[key]
        cal,cut,quantile=frozen["weighted_stacking"]
        p[mask]=apply_calibrator(cal,predict(frame.loc[mask])["weighted_stacking"])
        cuts[mask]=cut["balanced"];q[mask]=quantile
    return p,cuts,q,paths


def routed_score(frame,p,cuts,q,paths):
    y=frame.label.to_numpy();w=frame.weight.to_numpy()
    # Classification with vector threshold (classification helper broadcasts).
    return {"weighted_descriptive":metrics(y,p,w),"classification":classification(y,p,cuts,w),
            "classification_unweighted":classification(y,p,cuts),
            "conformal":conformal_summary(y,p,q),"error_audit":error_audit(frame,p,cuts,paths),
            "route_counts":{str(k):int(v) for k,v in zip(*np.unique(paths,return_counts=True))}}


def assay_audit(train,test,names):
    # Distribution shifts relative to development only; never adapt using holdout.
    out={}
    for k in names:
        a=train[k].dropna();b=test[k].dropna()
        if len(a)<100 or len(b)<100:continue
        iqr=float(a.quantile(.75)-a.quantile(.25))
        out[k]={"development_median":float(a.median()),"test_median":float(b.median()),
                "median_shift_in_dev_iqr":float((b.median()-a.median())/iqr) if iqr>0 else None,
                "test_missing_fraction":float(test[k].isna().mean())}
    return out


def experiment(cohorts,fasting,trials=100,tabm=True,extended=True,development=DEVELOPMENT,holdout=HOLDOUT):
    check_cohorts(cohorts)
    if set(development)&set(holdout):raise ValueError("Cycle overlap")
    parts=split_cycles({y:cohorts[y] for y in development})
    schemas=dict(FAST_SCHEMAS if fasting else FULL_SCHEMAS)
    schemas.pop("original")
    # Assay-sensitive markers omitted in prespecified alternate schema; no guessed corrections.
    if fasting:
        schemas["fasting_glucose_only"]=tuple(k for k in FAST_SCHEMAS["fasting_expanded"]
           if k not in ("fasting_insulin","triglycerides","homa_ir","tyg","tyg_bmi","tg_hdl"))
    fitted={}
    for key,names in schemas.items():
        budget=trials if key==("fasting_expanded" if fasting else "expanded") else 0
        fitted[key]=fit_expert(parts,names,tabm=tabm,trials=budget,extended=extended)
    report={"development_n":sum(map(len,parts)),"fit_n":len(parts[0]),
            "settings":{k:v[2] for k,v in fitted.items()},"tests":{}}
    for year in holdout:
        test=cohorts[year];records={}
        for schema,(predict,frozen,_) in fitted.items():
            raw=predict(test)
            for model,(cal,cut,q) in frozen.items():
                p=apply_calibrator(cal,raw[model])
                records[schema+":"+model]={"weighted_descriptive":metrics(test.label,p,test.weight),
                     "classification":classification(test.label,p,cut["balanced"],test.weight),
                     "conformal":conformal_summary(test.label.to_numpy(),p,q)}
        scenarios={"observed":test}
        for block in (("hba1c","fasting","glycemic") if fasting else ("hba1c",)):
            scenarios[block]=stress_mask(test,block)
        routed={}
        for name,frame in scenarios.items():
            p,c,q,paths=route_predict(fitted,frame,fasting)
            routed[name]=routed_score(frame,p,c,q,paths)
        report["tests"][str(year)]={"n":len(test),"models":records,"router":routed,
            "assay_drift":assay_audit(parts[0],test,schemas["fasting_expanded" if fasting else "expanded"])}
        print(json.dumps({"cohort":"fasting" if fasting else "full","year":year,"n":len(test),
              "models":{k:{**v["weighted_descriptive"],**{m:z for m,z in v["classification"].items() if m!="confusion"}} for k,v in records.items()},
              "router":{k:{**v["weighted_descriptive"],**{m:z for m,z in v["classification"].items() if m!="confusion"}} for k,v in routed.items()}},allow_nan=False),flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("data/nhanes"))
    p.add_argument("--output",type=Path,default=Path("artifacts/nhanes-v4c/report.json"))
    p.add_argument("--trials",type=int,default=100)
    p.add_argument("--no-tabm",action="store_true")
    a=p.parse_args()
    if not 0<=a.trials<=150:raise ValueError("Invalid trial budget")
    a.cache.mkdir(parents=True,exist_ok=True);optuna.logging.set_verbosity(optuna.logging.WARNING)
    full={};fast={};sources=[]
    for year in sorted(DEVELOPMENT+HOLDOUT):
        u,v,s=load_harmonized(year,a.cache);full[year]=harmonize(u,year);fast[year]=harmonize(v,year);sources+=s
    with threadpool_limits(limits=1):
        report={"full":experiment(full,False,a.trials,not a.no_tabm),
                "fasting":experiment(fast,True,a.trials,not a.no_tabm)}
    report.update({"scope":"exploratory_cross_sectional_research_only","sources":sources,
       "limitations":["All test cycles previously inspected; no new independent validation.",
       "Expert calibration uses its entire eligible development partition, not sparse natural routes.",
       "No coverage guarantee under survey/time shift; no clinical use.",
       "Only CDC 2005–06 creatinine correction applied. Other assay differences remain.",
       "No individual outputs or trained weights exported."]})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
