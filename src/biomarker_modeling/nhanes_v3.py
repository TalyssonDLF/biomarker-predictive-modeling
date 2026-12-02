"""Bounded Optuna search, cross-fitted stacking and uncertainty experiments."""
import argparse
import json
from pathlib import Path

import numpy as np
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .nhanes_expanded import load_expanded, SCHEMA
from .nhanes_advanced import factory, fit_calibrator, apply_calibrator, thresholds, classification, subgroup_report
from .nhanes import metrics
from .panel_benchmark import _logits

SEED=42


def partitions(frame):
    fit,rest=train_test_split(frame,test_size=.40,random_state=SEED,stratify=frame.label)
    cal,rest=train_test_split(rest,test_size=.625,random_state=SEED+1,stratify=rest.label)
    threshold,conformal=train_test_split(rest,test_size=.4,random_state=SEED+2,stratify=rest.label)
    parts=(fit,cal,threshold,conformal)
    groups=[set(p.SEQN) for p in parts]
    if any(len(p)!=len(g) or p.label.nunique()!=2 for p,g in zip(parts,groups)):
        raise ValueError("Invalid development split")
    if any(groups[i]&groups[j] for i in range(4) for j in range(i)):
        raise ValueError("Participant leakage")
    return parts


def tuned_model(family,params):
    if family=="catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(**params,verbose=False,thread_count=1,random_seed=SEED,allow_writing_files=False)
    if family=="xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(**params,tree_method="hist",n_jobs=1,random_state=SEED,eval_metric="logloss")
    if family=="lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**params,n_jobs=1,random_state=SEED,verbosity=-1)
    if family=="hist_gradient_boosting":
        return HistGradientBoostingClassifier(**params,random_state=SEED)
    raise ValueError("Unknown family")


def search_space(trial,family):
    if family=="hist_gradient_boosting":
        return dict(max_iter=trial.suggest_int("max_iter",80,220,step=70),
            max_leaf_nodes=trial.suggest_categorical("max_leaf_nodes",[7,15,31]),
            learning_rate=trial.suggest_float("learning_rate",.02,.15,log=True),
            l2_regularization=trial.suggest_float("l2_regularization",.01,10,log=True))
    depth=trial.suggest_int("depth",2,5)
    it=trial.suggest_int("iterations",100,300,step=100)
    lr=trial.suggest_float("learning_rate",.02,.15,log=True)
    reg=trial.suggest_float("regularization",.5,15,log=True)
    if family=="catboost":
        return dict(depth=depth,iterations=it,learning_rate=lr,l2_leaf_reg=reg)
    if family=="xgboost":
        return dict(max_depth=depth,n_estimators=it,learning_rate=lr,reg_lambda=reg,
                    subsample=.85,colsample_bytree=.85)
    return dict(max_depth=depth,num_leaves=2**depth-1,n_estimators=it,
                learning_rate=lr,reg_lambda=reg,min_child_samples=25)


def oof(builder,x,y,folds):
    p=np.full(len(y),np.nan)
    for a,b in folds:
        model=builder();model.fit(x[a],y[a]);p[b]=model.predict_proba(x[b])[:,1]
    if not np.isfinite(p).all():
        raise ValueError("Incomplete cross-fit")
    return p


def choose(family,x,y,w,trials):
    # Search on the provided training subset only; outer OOF will redo this search.
    folds=list(StratifiedKFold(3,shuffle=True,random_state=SEED).split(x,y))
    study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=SEED))
    def objective(trial):
        params=search_space(trial,family)
        p=oof(lambda:tuned_model(family,params),x,y,folds)
        return float(average_precision_score(y,p,sample_weight=w))
    study.optimize(objective,n_trials=trials,show_progress_bar=False)
    return search_space(optuna.trial.FixedTrial(study.best_params),family)


def conformal_quantile(y,p,alpha=.1):
    s=np.sort(np.where(y==1,1-p,p))
    rank=int(np.ceil((len(s)+1)*(1-alpha)))
    return 1. if rank>len(s) else float(s[rank-1])


def conformal_summary(y,p,q):
    a=p<=q;b=1-p<=q
    covered=np.where(y==1,b,a)
    singleton=a^b
    return {"unweighted_coverage":float(covered.mean()),"singleton_rate":float(singleton.mean()),
            "both_labels_rate":float((a&b).mean()),"empty_rate":float((~a&~b).mean()),
            "singleton_accuracy":float(covered[singleton].mean()) if singleton.any() else None}


def fit_stack(train,names,trials,extended=True,neural=False):
    x=train[list(names)].to_numpy(float);y=train.label.to_numpy();w=train.weight.to_numpy()
    families=["hist_gradient_boosting","catboost","xgboost","lightgbm"] if extended else ["hist_gradient_boosting"]
    fixed={"extra_trees":lambda:factory("extra_trees",0),
           "spline_logistic":lambda:factory("spline_logistic",0)}
    if neural:
        from .tabular_neural import TorchTabularClassifier
        fixed.update({"ft_transformer":lambda:TorchTabularClassifier("ft"),
                      "autoencoder_logistic":lambda:TorchTabularClassifier("ae")})
    folds=list(StratifiedKFold(3,shuffle=True,random_state=SEED).split(x,y))
    columns=[];models={};settings={}
    for family in families:
        pred=np.full(len(y),np.nan)
        for a,b in folds:
            params=choose(family,x[a],y[a],w[a],trials)
            model=tuned_model(family,params);model.fit(x[a],y[a])
            pred[b]=model.predict_proba(x[b])[:,1]
        if not np.isfinite(pred).all():raise ValueError("Incomplete nested cross-fit")
        final=choose(family,x,y,w,trials)
        model=tuned_model(family,final);model.fit(x,y)
        models[family]=model;settings[family]=final;columns.append(pred)
    for name,builder in fixed.items():
        columns.append(oof(builder,x,y,folds))
        model=builder();model.fit(x,y);models[name]=model
    meta=LogisticRegression(C=.1,max_iter=1000,random_state=SEED)
    meta.fit(np.column_stack(columns),y,sample_weight=w/w.mean())
    def predict(frame,mask=()):
        x=frame[list(names)].to_numpy(float,copy=True)
        for key in mask:
            if key in names:x[:,list(names).index(key)]=np.nan
        p=np.column_stack([model.predict_proba(x)[:,1] for model in models.values()])
        out={name:p[:,i] for i,name in enumerate(models)}
        out["stacking"]=meta.predict_proba(p)[:,1]
        out["soft_vote"]=p.mean(axis=1)
        return out
    return predict,settings


def evaluate(dev,tests,names,trials=3,extended=True,neural=False):
    if any(set(dev.SEQN)&set(t.SEQN) for t in tests.values()):
        raise ValueError("Test overlap")
    train,cal,threshold,conf=partitions(dev)
    predict,settings=fit_stack(train,names,trials,extended,neural)
    a,b,c=predict(cal),predict(threshold),predict(conf)
    frozen={}
    for key in a:
        model=fit_calibrator(a[key],cal.label.to_numpy(),cal.weight.to_numpy())
        cut=thresholds(threshold.label.to_numpy(),apply_calibrator(model,b[key]),threshold.weight.to_numpy())
        q=conformal_quantile(conf.label.to_numpy(),apply_calibrator(model,c[key]))
        frozen[key]=(model,cut,q)
    result={"features":list(names),"partitions":[len(p) for p in (train,cal,threshold,conf)],"settings":settings,"tests":{}}
    for cycle,test in tests.items():
        y=test.label.to_numpy();w=test.weight.to_numpy();raw=predict(test)
        records={}
        for key,(calibrator,cut,q) in frozen.items():
            p=apply_calibrator(calibrator,raw[key])
            records[key]={"weighted_descriptive":metrics(y,p,w),
                          "classification_balanced":classification(y,p,cut["balanced"],w),
                          "classification_unweighted":classification(y,p,cut["balanced"]),
                          "thresholds":cut,"conformal_q":q,"conformal":conformal_summary(y,p,q),
                          "subgroups":subgroup_report(test,p,cut["balanced"])}
        # Deterministic missing-block stress; mask raw and derived descendants together.
        blocks={"glycemic":("hba1c","fasting_glucose","fasting_insulin","homa_ir","tyg","tyg_bmi"),
                "renal":("creatinine","bun","urine_albumin","urine_creatinine","egfr","uacr","bun_creatinine_ratio"),
                "anthropometry":("bmi","waist","height","waist_height","tyg_bmi")}
        stress={}
        for block,mask in blocks.items():
            p=apply_calibrator(frozen["stacking"][0],predict(test,mask)["stacking"])
            stress[block]=metrics(y,p,w)
        result["tests"][cycle]={"n":len(test),"models":records,"stacking_missing_block_stress":stress}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=Path("data/nhanes"))
    parser.add_argument("--output",type=Path,default=Path("artifacts/nhanes-v3/report.json"))
    parser.add_argument("--trials",type=int,default=3)
    parser.add_argument("--neural",action="store_true")
    parser.add_argument("--schemas",nargs="+",choices=list(SCHEMA),default=["original","expanded","expanded_without_hba1c","fasting_original","fasting_expanded","fasting_without_hba1c"])
    args=parser.parse_args()
    if not 1<=args.trials<=30:raise ValueError("Trials must be 1–30")
    args.cache.mkdir(parents=True,exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dev,devfast,src=load_expanded(2015,args.cache)
    old,oldfast,oldsrc=load_expanded(2013,args.cache)
    recent,recentfast,recent_src=load_expanded(2021,args.cache)
    result={"scope":"public_cross_sectional_research_only","target":"DIQ010 prior self-reported diabetes diagnosis",
            "development":"2015–2016","historical_first_use":"2013–2014 (earlier than development; not prospective)",
            "exploratory_reuse":"2021–2023","sources":src+oldsrc+recent_src,
            "conformal":"Unweighted split conformal, nominal 90% under exchangeability only; no coverage guarantee under survey weighting or temporal shift.",
            "experiments":{}}
    with threadpool_limits(limits=1):
        for schema in args.schemas:
            fast=schema.startswith("fasting")
            d=devfast if fast else dev
            tests={"2013_2014_historical_first_use":oldfast if fast else old,
                   "2021_2023_exploratory":recentfast if fast else recent}
            record=evaluate(d,tests,SCHEMA[schema],args.trials,True,args.neural)
            result["experiments"][schema]=record
            print(json.dumps({"schema":schema,"tests":{cycle:{"n":r["n"],"models":{
                k:{**v["weighted_descriptive"],"accuracy":v["classification_balanced"]["accuracy"],
                   "balanced_accuracy":v["classification_balanced"]["balanced_accuracy"],
                   "sensitivity":v["classification_balanced"]["sensitivity"],"conformal":v["conformal"]}
                for k,v in r["models"].items()}} for cycle,r in record["tests"].items()}},allow_nan=False),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
