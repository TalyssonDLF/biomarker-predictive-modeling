"""V7d.1: matched hard-mining and residual-strength ablations.
Historical test reuse; no new data, outcomes, or individual predictions.
"""
import argparse,json
from pathlib import Path
import numpy as np
import optuna
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score,average_precision_score
from threadpoolctl import threadpool_limits
from .accuracy_v7 import load_task,FIXED,operational_thresholds,paired_group
from .feature_v7b import engineer
from .experts_v7c import group_folds
from .external_research import FoldSafeEstimator
from .nhanes import metrics
from .nhanes_advanced import factory,fit_calibrator,apply_calibrator,classification,uncertainty
from .nhanes_multicycle import folds_for,equal_cycle_weights,crossfit
from .nhanes_v4c import convex_weights
from .nhanes_v3 import conformal_quantile,conformal_summary
from .precision_v7d import optimize_mix as legacy_mix

HARD_STRENGTHS=(0.,.5,1.,2.,4.,8.)
RESIDUAL_STRENGTHS=(.25,.5,.75,1.)

def hard_weights(y,p,strength=2.):
    """Bounded, class-normalized OOF error weights; never discard or change labels."""
    y=np.asarray(y);p=np.asarray(p)
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not np.isin(y,[0,1]).all():
        raise ValueError("Invalid OOF predictions or labels")
    if not np.isfinite(strength) or not 0<=strength<=8:raise ValueError("Invalid hard-example strength")
    loss=np.abs(y-p);w=1+strength*loss**2
    for k in (0,1):
        m=y==k
        if m.any():w[m]/=w[m].mean()
    return w

def augmented(frame,names,task):
    a=engineer(frame,names,task).to_numpy(float)
    raw=frame[list(names)].to_numpy(float)
    missing=~np.isfinite(raw)
    return np.column_stack([a,missing.mean(1)])

def fit_weighted(x,y,w,extended):
    family="catboost" if extended else "hist_gradient_boosting"
    model=factory(family,1)
    x=np.where(np.isfinite(x),x,np.nan)
    keep=np.array([np.unique(c[np.isfinite(c)]).size>=2 for c in x.T])
    if not keep.any():raise ValueError("No informative columns")
    model.fit(x[:,keep],y,sample_weight=w)
    return lambda z:model.predict_proba(np.where(np.isfinite(z[:,keep]),z[:,keep],np.nan))[:,1]

def fit_baseline(x,y,w,folds,extended):
    models=[];oof=[]
    for k in (FIXED if extended else ("logistic_regression","hist_gradient_boosting")):
        make=lambda k=k:FoldSafeEstimator(factory(k,1))
        oof.append(crossfit(make,x,y,folds));models.append(make().fit(x,y))
    oof=np.column_stack(oof);mix=convex_weights(oof,y,w)
    return lambda z:np.column_stack([m.predict_proba(z)[:,1] for m in models])@mix,oof@mix

def residual_inputs(z,p):
    return np.column_stack([z,p,np.abs(p-.5)])

def fit_residual(x,y):
    """Fit-only finite variation mask, including constant and all-missing columns.
    Never learn preprocessing from validation or test rows.
    """
    x=np.where(np.isfinite(x),x,np.nan)
    keep=np.array([np.unique(c[np.isfinite(c)]).size>=2 for c in x.T])
    if not keep.any():raise ValueError("No informative residual predictors")
    m=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=7,learning_rate=.05,
        l2_regularization=5,min_samples_leaf=30,random_state=42)
    m.fit(x[:,keep],y)
    def predict(z):
        if z.ndim!=2 or z.shape[1]!=len(keep):raise ValueError("Residual schema mismatch")
        return m.predict(np.where(np.isfinite(z[:,keep]),z[:,keep],np.nan))
    return predict,keep

def hard_key(k):return "hard_control" if k==0 else "hard_mining" if k==2 else "hard_"+str(k)
def residual_key(k):return "residual_refinement" if k==.5 else "residual_"+str(k)

def fit_refinement(x,z,y,w,groups,survey,extended=True,neural=False):
    folds=group_folds(y,groups,survey)
    base,inner=fit_baseline(x,y,w,folds,extended)
    hw={hard_key(k):hard_weights(y,inner,k) for k in HARD_STRENGTHS}
    hard={k:fit_weighted(z,y,v,extended) for k,v in hw.items()}
    residual,keep=fit_residual(residual_inputs(z,inner),y-inner)
    nets={}
    if neural:
        from .focal_v7d import FocalClassifier
        for key,gamma in (("neural_bce",0.),("neural_focal",2.)):
            nets[key]=FocalClassifier(gamma=gamma).fit(z,y)
    def predict(a,b):
        p=base(a);r=residual(residual_inputs(b,p))
        return {**{k:m(b) for k,m in hard.items()},
          **{residual_key(k):np.clip(p+k*r,1e-6,1-1e-6) for k in RESIDUAL_STRENGTHS},
          **{k:m.predict_proba(b)[:,1] for k,m in nets.items()}}
    return predict,inner,hw,int(keep.sum())

def optimize_mix(p,y,w,folds,trials=80):
    """Bounded simplex, compare convex, TPE search and individual vertices.
    Penalize variation of AUC/AP utility across outer folds.
    All inputs are development OOF predictions.
    """
    n=p.shape[1]
    def value(a):
        z=p@a;v=[]
        for _,ix in folds:
            if np.unique(y[ix]).size!=2:raise ValueError("Single-class outer fold")
            v.append(.5*roc_auc_score(y[ix],z[ix],sample_weight=w[ix])+
                     .5*average_precision_score(y[ix],z[ix],sample_weight=w[ix]))
        return float(np.mean(v)-.25*np.std(v))
    initial=convex_weights(p,y,w)
    choices=[initial,*np.eye(n)]
    # Independent deterministic search seeds. Keep the best prespecified candidate.
    for seed in (42,73):
        study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=seed))
        def objective(t):
            a=np.array([t.suggest_float(str(i),.001,1.,log=True) for i in range(n)])
            return value(a/a.sum())
        study.optimize(objective,n_trials=trials//2,show_progress_bar=False)
        a=np.array([study.best_params[str(i)] for i in range(n)]);choices.append(a/a.sum())
    best=max(choices,key=value)
    return initial,best,{"trials":2*(trials//2),"convex_stable_utility":value(initial),
          "chosen_stable_utility":value(best),"penalty":.25,"seeds":[42,73]}

def direct_intervals(test,pred,cuts,survey,baseline,repetitions):
    if survey:return uncertainty(test,pred,cuts,baseline,repetitions)
    # Existing grouped bootstrap expects the name fixed_ensemble.
    a={"fixed_ensemble":pred[baseline],**{k:v for k,v in pred.items() if k!=baseline}}
    b={"fixed_ensemble":cuts[baseline],**{k:v for k,v in cuts.items() if k!=baseline}}
    return paired_group(test.label.to_numpy(),test.group.to_numpy(),a,b,repetitions)

def disagreement_audit(y,p,groups=None):
    """High-confidence disagreement is not evidence that labels are incorrect."""
    y=np.asarray(y);p=np.asarray(p);out={}
    for name,mask in {"recorded_positive_low_score":(y==1)&(p<=.1),
                      "recorded_negative_high_score":(y==0)&(p>=.9)}.items():
        denom=int(np.sum(y==(1 if name.startswith("recorded_positive") else 0)))
        n=int(mask.sum())
        out[name]={"count":n,"fraction_of_label":n/denom} if n>=20 and denom>=100 else {"suppressed":True}
    return out

def fit_engine(parts,names,task,survey,extended=True,neural=False,trials=80):
    train,cal,th,conf=parts;group="SEQN" if survey else "group"
    ids=[set(f[group]) for f in parts]
    if any(ids[i]&ids[j] for i in range(len(ids)) for j in range(i)):raise ValueError("Development overlap")
    weight=lambda f:equal_cycle_weights(f) if survey else np.ones(len(f))
    x=lambda f:f[list(names)].to_numpy(float)
    z=lambda f:augmented(f,names,task)
    a,b=x(train),z(train);y=train.label.to_numpy();w=weight(train)
    groups=train.cycle.to_numpy() if survey else train.group.to_numpy()
    folds=folds_for(train)[0] if survey else group_folds(y,groups,survey)
    base,base_oof=fit_baseline(a,y,w,folds,extended)
    nested={"fixed_ensemble":base_oof}
    # Outer fold holds out all its rows from mining, residual fitting and neural training.
    for ix,va in folds:
        fn,_,_,_=fit_refinement(a[ix],b[ix],y[ix],w[ix],groups[ix],survey,extended,neural)
        for k,p in fn(a[va],b[va]).items():
            if k not in nested:nested[k]=np.full(len(y),np.nan)
            nested[k][va]=p
    if not all(np.isfinite(p).all() for p in nested.values()):raise ValueError("Incomplete nested OOF")
    keys=list(nested);mat=np.column_stack(list(nested.values()))
    # Legacy six-member V7d search retained as a matched comparator.
    legacy_keys=[k for k in ("fixed_ensemble","hard_control","hard_mining","residual_refinement","neural_bce","neural_focal") if k in nested]
    lm=np.column_stack([nested[k] for k in legacy_keys])
    lc,lb,legacy_search=legacy_mix(lm,y,w,40)
    convex,bayes,search=optimize_mix(mat,y,w,folds,trials)
    final,inner,hw,n_residual=fit_refinement(a,b,y,w,groups,survey,extended,neural)
    def raw(f):
        aa,bb=x(f),z(f)
        d={"fixed_ensemble":base(aa),**final(aa,bb)}
        p=np.column_stack([d[k] for k in keys])
        l=np.column_stack([d[k] for k in legacy_keys])
        return {**d,"v7d_convex":l@lc,"v7d_bayesian":l@lb,
                "convex_refined_ensemble":p@convex,"stable_bayesian_ensemble":p@bayes}
    aa,bb,cc=map(raw,(cal,th,conf));frozen={}
    cy=cal.label.to_numpy();cw=weight(cal)
    objective=lambda p:.5*roc_auc_score(cy,p,sample_weight=cw)+.5*average_precision_score(cy,p,sample_weight=cw)
    champion=max(aa,key=lambda k:objective(aa[k]))
    for k in aa:
        m=fit_calibrator(aa[k],cy,cw)
        cuts=operational_thresholds(th.label.to_numpy(),apply_calibrator(m,bb[k]),weight(th))
        q=conformal_quantile(conf.label.to_numpy(),apply_calibrator(m,cc[k]))
        frozen[k]=(m,cuts,q)
    def score(test,repetitions=200):
        if any(v&set(test[group]) for v in ids):raise ValueError("Test overlap")
        yy=test.label.to_numpy();ww=test.weight.to_numpy() if survey else np.ones(len(test))
        out={};pred={};cuts={}
        for k,p0 in raw(test).items():
            m,c,q=frozen[k];p=apply_calibrator(m,p0);pred[k]=p;cuts[k]=c["balanced"]
            out[k]={"probability":metrics(yy,p,ww),"classification":{n:classification(yy,p,t,ww) for n,t in c.items()},
                    "conformal":conformal_summary(yy,p,q)}
        intervals=uncertainty(test,pred,cuts,"fixed_ensemble",repetitions) if survey else paired_group(yy,test.group.to_numpy(),pred,cuts,repetitions)
        direct={}
        for baseline,others in (("hard_control",[hard_key(k) for k in HARD_STRENGTHS if k]),
             ("residual_refinement",[residual_key(k) for k in RESIDUAL_STRENGTHS if k!=.5]),
             ("v7d_bayesian",["stable_bayesian_ensemble","convex_refined_ensemble"])):
            ks=[baseline,*others]
            direct[baseline]=direct_intervals(test,{k:pred[k] for k in ks},{k:cuts[k] for k in ks},survey,baseline,repetitions)
        return {"n":len(test),"positive":int(yy.sum()),"models":out,"paired_intervals":intervals,"direct_intervals":direct,
                "aggregate_disagreement":disagreement_audit(yy,pred[champion])}
    return score,{"champion":champion,"nested_oof":{k:metrics(y,p,w) for k,p in nested.items()},
        "weights":{"convex":dict(zip(keys,map(float,convex))),"bayesian":dict(zip(keys,map(float,bayes)))},
        "search":search,"legacy_search":legacy_search,
        "legacy_weights":{"convex":dict(zip(legacy_keys,map(float,lc))),"bayesian":dict(zip(legacy_keys,map(float,lb)))},
        "hard_weight_quantiles":{k:np.quantile(v,[0,.25,.5,.75,1]).tolist() for k,v in hw.items()},
        "residual_retained_features":n_residual,
        "development_disagreement":disagreement_audit(y,inner),
        "n_features_original":len(names),"n_features_refinement":b.shape[1]}

def main():
    p=argparse.ArgumentParser();p.add_argument("--task",choices=["diabetes_full","diabetes_fasting","sepsis","readmission"],required=True)
    p.add_argument("--neural",action="store_true");p.add_argument("--cache",type=Path,default=Path("data/precision-v7d1"))
    p.add_argument("--output",type=Path,default=Path("artifacts/v7d1/report.json"));a=p.parse_args();a.cache.mkdir(parents=True,exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with threadpool_limits(limits=1):
        parts,tests,names,survey,sources=load_task(a.task,a.cache)
        score,settings=fit_engine(parts,names,a.task,survey,neural=a.neural)
        results={k:score(f) for k,f in tests.items()}
    report={"task":a.task,"settings":settings,"sources":sources,"tests":results,
        "limitations":["Historical holdouts reused; exploratory only.","Hard weights use inner OOF model disagreements, not verified label errors; labels unchanged.",
        "Inner baseline ensemble weights learned on the same OOF predictions; outer evaluation nests all refinement fits.",
        "Residual is an additive probability correction, not a calibrated individual clinical risk.",
        "Bayesian weights selected on nested OOF with stability penalty; fixed-reference meta-weights pooled OOF. Champion on calibration. Conditional paired intervals, multiple unadjusted comparisons.",
        "No new endpoints, individual exports or clinical validation."]}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    for k,v in results.items():
        print(json.dumps({"task":a.task,"test":k,"n":v["n"],"champion":settings["champion"],"models":{m:{**r["probability"],"balanced":r["classification"]["balanced"]} for m,r in v["models"].items()},
          "paired_intervals":v["paired_intervals"],"direct_intervals":v["direct_intervals"],"disagreement":v["aggregate_disagreement"],"weights":settings["weights"]},allow_nan=False),flush=True)
if __name__=="__main__":main()
