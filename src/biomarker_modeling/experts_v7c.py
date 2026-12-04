"""V7c: nested stable model selection, availability experts and calibration ablation.
Existing outcomes and inspected test cohorts only. Aggregate research output.
"""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold,StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss
from threadpoolctl import threadpool_limits
from .accuracy_v7 import load_task,FIXED,operational_thresholds,paired_group
from .feature_v7b import engineer,stable_select
from .external_research import FoldSafeEstimator
from .nhanes import metrics
from .nhanes_advanced import factory,fit_calibrator,apply_calibrator,classification,uncertainty
from .nhanes_multicycle import folds_for,equal_cycle_weights,crossfit
from .nhanes_v4c import convex_weights
from .nhanes_v4b import stress_mask
from .nhanes_v3 import conformal_quantile,conformal_summary

FAST={"fasting_glucose","fasting_insulin","triglycerides","homa_ir","tyg","tyg_bmi","tg_hdl"}
CANDIDATES=(("catboost","original"),("xgboost","original"),("lightgbm","original"),
            ("catboost","engineered"),("xgboost","engineered"),("lightgbm","engineered"),
            ("catboost","selected"),("xgboost","selected"),("lightgbm","selected"))

def schema_map(names,task):
    out={"all":tuple(names)}
    if task.startswith("diabetes"):
        out["no_a1c"]=tuple(k for k in names if k!="hba1c")
        if task=="diabetes_fasting":
            out["no_fasting"]=tuple(k for k in names if k not in FAST)
            out["neither"]=tuple(k for k in names if k not in FAST and k!="hba1c")
    return out

def routes(frame,task):
    a=np.isfinite(frame.hba1c.to_numpy(float))
    if task=="diabetes_fasting":
        g=np.isfinite(frame.fasting_glucose.to_numpy(float))
        return np.select([a&g,~a&g,a&~g],["all","no_a1c","no_fasting"],default="neither")
    return np.where(a,"all","no_a1c")

def group_folds(y,g,survey,seed=42):
    n=len(np.unique(g))
    if n<3:raise ValueError("Need at least three independent groups")
    splitter=GroupKFold(3) if survey else StratifiedGroupKFold(3,shuffle=True,random_state=seed)
    folds=list(splitter.split(np.zeros(len(y)),y,g))
    if any(len(np.unique(y[a]))<2 or len(np.unique(y[b]))<2 for a,b in folds):
        raise ValueError("Insufficient classes in grouped fold")
    return folds

def beta_features(p):
    p=np.clip(np.asarray(p),1e-6,1-1e-6)
    return np.column_stack([np.log(p),-np.log1p(-p)])

def fit_mapping(kind,p,y,w):
    if kind=="sigmoid":
        m=fit_calibrator(p,y,w)
        return lambda z:apply_calibrator(m,z)
    if kind=="isotonic":
        m=IsotonicRegression(out_of_bounds="clip",y_min=0.,y_max=1.).fit(p,y,sample_weight=w)
        return lambda z:m.predict(z)
    if kind=="beta":
        # Unconstrained regularized beta calibration; monotonicity not guaranteed.
        m=LogisticRegression(C=1.,max_iter=1000,random_state=42).fit(beta_features(p),y,sample_weight=w/w.mean())
        return lambda z:m.predict_proba(beta_features(z))[:,1]
    raise ValueError(kind)

def calibrate(raw,cal,w,survey):
    y=cal.label.to_numpy();g=cal.cycle.to_numpy() if survey else cal.group.to_numpy()
    folds=group_folds(y,g,survey)
    scores={}
    for kind in ("sigmoid","isotonic","beta"):
        p=np.full(len(y),np.nan)
        for a,b in folds:p[b]=fit_mapping(kind,raw[a],y[a],w[a])(raw[b])
        scores[kind]=float(log_loss(y,np.clip(p,1e-6,1-1e-6),sample_weight=w,labels=[0,1]))
    best=min(scores,key=scores.get)
    return fit_mapping(best,raw,y,w),{"method":best,"grouped_calibration_logloss":scores}

def fit_expert(train,names,task,survey,extended=True):
    y=train.label.to_numpy();g=train.cycle.to_numpy() if survey else train.group.to_numpy()
    w=equal_cycle_weights(train) if survey else np.ones(len(train))
    original=lambda f:f[list(names)].to_numpy(float)
    expanded=lambda f:engineer(f,names,task).to_numpy(float)
    x,z=original(train),expanded(train)
    specs=CANDIDATES if extended else (("logistic_regression","original"),("hist_gradient_boosting","engineered"))
    def fit_one(spec,ix,mask=None,seeds=(42,)):
        family,arm=spec;v=x if arm=="original" else z
        cols=np.arange(v.shape[1]) if arm!="selected" else mask
        models=[FoldSafeEstimator(factory(family,1,seed=s)).fit(v[ix][:,cols],y[ix]) for s in seeds]
        return lambda a,b:np.mean([m.predict_proba((a if arm=="original" else b)[:,cols])[:,1] for m in models],axis=0)
    def select(ix):
        yy,gg=y[ix],g[ix];folds=group_folds(yy,gg,survey)
        rows=[];oof=np.full((len(ix),len(specs)),np.nan)
        for a,b in folds:
            aa,bb=ix[a],ix[b]
            mask=stable_select(z[aa],y[aa],g[aa])[0] if any(s[1]=="selected" for s in specs) else None
            vals=[]
            for j,s in enumerate(specs):
                p=fit_one(s,aa,mask)(x[bb],z[bb]);oof[b,j]=p
                # Score within each validation cycle, not pooled across different prevalence.
                groups=np.unique(g[bb]) if survey else [None]
                cell=[]
                for k in groups:
                    m=g[bb]==k if k is not None else np.ones(len(bb),bool)
                    if len(np.unique(y[bb][m]))<2:continue
                    cell.append(.5*roc_auc_score(y[bb][m],p[m],sample_weight=w[bb][m])+.5*average_precision_score(y[bb][m],p[m],sample_weight=w[bb][m]))
                vals.append(float(np.mean(cell)))
            rows.append(vals)
        a=np.asarray(rows);score=a.mean(0)-.5*a.std(0)
        top=np.argsort(-score,kind="stable")[:min(3,len(specs))]
        return top,convex_weights(oof[:,top],yy,w[ix]),score
    outer=group_folds(y,g,survey);nested=np.full(len(y),np.nan);outer_report=[]
    for a,b in outer:
        top,mix,scores=select(a)
        mask=stable_select(z[a],y[a],g[a])[0] if any(specs[j][1]=="selected" for j in top) else None
        nested[b]=np.column_stack([fit_one(specs[j],a,mask,seeds=(42,73) if extended else (42,))(x[b],z[b]) for j in top])@mix
        outer_report.append({"members":[list(specs[j]) for j in top],"n_validation":len(b),
          "validation_auc":float(roc_auc_score(y[b],nested[b],sample_weight=w[b])),
          "validation_ap":float(average_precision_score(y[b],nested[b],sample_weight=w[b]))})
    ix=np.arange(len(y));top,mix,scores=select(ix)
    mask=stable_select(z,y,g)[0] if any(specs[j][1]=="selected" for j in top) else None
    models=[fit_one(specs[j],ix,mask,seeds=(42,73,101) if extended else (42,)) for j in top]
    def predict(f):
        a,b=original(f),expanded(f)
        return np.column_stack([m(a,b) for m in models])@mix
    return predict,{"members":[list(specs[j]) for j in top],"weights":mix.tolist(),
        "candidate_stability_scores":{":".join(s):float(v) for s,v in zip(specs,scores)},
        "nested_outer":outer_report,"nested_oof_metrics":metrics(y,nested,w),"features":list(names)}

def fit_engine(parts,names,task,survey,extended=True):
    train,cal,th,conf=parts;group="SEQN" if survey else "group"
    ids=[set(f[group]) for f in parts]
    if any(ids[i]&ids[j] for i in range(len(ids)) for j in range(i)):raise ValueError("Development overlap")
    weight=lambda f:equal_cycle_weights(f) if survey else np.ones(len(f))
    x=lambda f:f[list(names)].to_numpy(float);y=train.label.to_numpy()
    g=train.cycle.to_numpy() if survey else train.group.to_numpy()
    folds=folds_for(train)[0] if survey else group_folds(y,g,survey)
    base_models=[];oof=[]
    for family in (FIXED if extended else ("logistic_regression","hist_gradient_boosting")):
        builder=lambda family=family:FoldSafeEstimator(factory(family,1))
        oof.append(crossfit(builder,x(train),y,folds));base_models.append(builder().fit(x(train),y))
    mix=convex_weights(np.column_stack(oof),y,weight(train))
    base=lambda f:np.column_stack([m.predict_proba(x(f))[:,1] for m in base_models])@mix
    def freeze(fn,compare=True):
        a=fn(cal)
        if compare:mapper,setting=calibrate(a,cal,weight(cal),survey)
        else:
            m=fit_calibrator(a,cal.label.to_numpy(),weight(cal));mapper=lambda p:apply_calibrator(m,p);setting={"method":"sigmoid"}
        b=mapper(fn(th));c=mapper(fn(conf))
        cuts=operational_thresholds(th.label.to_numpy(),b,weight(th))
        q=conformal_quantile(conf.label.to_numpy(),c)
        return lambda f:mapper(fn(f)),cuts,q,setting
    baseline=freeze(base,False);experts={};settings={}
    for key,cols in schema_map(names,task).items():
        fn,s=fit_expert(train,cols,task,survey,extended)
        experts[key]=freeze(fn);settings[key]={**s,"calibration":experts[key][3]}
    def routed(f):
        paths=routes(f,task);p=np.full(len(f),np.nan);cut=np.full(len(f),np.nan);q=np.full(len(f),np.nan)
        for k in np.unique(paths):
            m=paths==k;fn,cs,cq,_=experts[k]
            p[m]=fn(f.loc[m]);cut[m]=cs["balanced"];q[m]=cq
        if not np.isfinite(p).all():raise ValueError("Invalid route")
        return p,cut,q,paths
    def score(test,repetitions=200):
        if any(v&set(test[group]) for v in ids):raise ValueError("Test overlap")
        yy=test.label.to_numpy();w=test.weight.to_numpy() if survey else np.ones(len(test))
        out={};pred={};cuts={}
        for key,e in {"fixed_ensemble":baseline,"nested_all":experts["all"]}.items():
            fn,c,q,_=e;p=fn(test);pred[key]=p;cuts[key]=c["balanced"]
            out[key]={"probability":metrics(yy,p,w),"classification":{k:classification(yy,p,t,w) for k,t in c.items()},"conformal":conformal_summary(yy,p,q)}
        stress={};route_counts={}
        if task.startswith("diabetes"):
            p,c,q,r=routed(test);route_counts={k:int((r==k).sum()) for k in np.unique(r)}
            out["availability_experts"]={"probability":metrics(yy,p,w),"classification":{"balanced":classification(yy,p,c,w)},"conformal":conformal_summary(yy,p,q)}
            # Paired uncertainty helper accepts per-row cuts through numpy broadcasting only
            # before subsetting; use fixed-threshold comparisons for intervals.
            for block in (("hba1c","fasting","glycemic") if task=="diabetes_fasting" else ("hba1c",)):
                f=stress_mask(test,block);a,b,d,r=routed(f)
                stress[block]={"probability":metrics(yy,a,w),"balanced":classification(yy,a,b,w),
                    "baseline_masked":{**metrics(yy,baseline[0](f),w),**classification(yy,baseline[0](f),baseline[1]["balanced"],w)}}
        intervals=uncertainty(test,pred,cuts,"fixed_ensemble",repetitions) if survey else paired_group(yy,test.group.to_numpy(),pred,cuts,repetitions)
        return {"n":len(test),"positive":int(yy.sum()),"models":out,"paired_intervals":intervals,"route_counts":route_counts,"stress":stress}
    return score,settings

def main():
    p=argparse.ArgumentParser();p.add_argument("--task",choices=["diabetes_full","diabetes_fasting","sepsis","readmission"],required=True)
    p.add_argument("--cache",type=Path,default=Path("data/experts-v7c"));p.add_argument("--output",type=Path,default=Path("artifacts/v7c/report.json"))
    a=p.parse_args();a.cache.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        parts,tests,names,survey,sources=load_task(a.task,a.cache)
        score,settings=fit_engine(parts,names,a.task,survey)
        results={k:score(f) for k,f in tests.items()}
    report={"task":a.task,"settings":settings,"sources":sources,"tests":results,"limitations":["Historical test reuse, exploratory only.",
       "Inner selection and outer evaluation within fit partition, final refit with three seeds; outer fits use two seeds.",
       "Calibration method chosen by grouped development CV; beta mapping unconstrained.",
       "Availability experts trained on whole fit cohort with reduced schemas, not small route-only subsets.",
       "Router stress uses simulated missingness; no clinical validation. Paired intervals cover fixed-schema comparison only."]}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    for k,v in results.items():
        print(json.dumps({"task":a.task,"test":k,"n":v["n"],"models":{m:{**r["probability"],"balanced":r["classification"]["balanced"]} for m,r in v["models"].items()},
         "route_counts":v["route_counts"],"stress":v["stress"],"paired_intervals":v["paired_intervals"]},allow_nan=False),flush=True)
if __name__=="__main__":main()
