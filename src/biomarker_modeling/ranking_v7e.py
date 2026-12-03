"""V7e: frozen empirical ranks, additive models, and uncertainty-region mixtures.

Same previously studied binary outcomes and public cohorts. Aggregate research only.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer,SplineTransformer,StandardScaler,MinMaxScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from threadpoolctl import threadpool_limits
from .accuracy_v7 import load_task,FIXED,operational_thresholds,paired_group
from .external_research import FoldSafeEstimator,split_grouped,STATIC,SERIES,STATS
from .experts_v7c import group_folds
from .nhanes import metrics,SCHEMAS
from .nhanes_multicycle import DEVELOPMENT,check_cohorts,split_cycles,folds_for,equal_cycle_weights,crossfit
from .nhanes_advanced import factory,fit_calibrator,apply_calibrator,classification,uncertainty
from .nhanes_v4c import convex_weights
from .nhanes_v3 import conformal_quantile,conformal_summary
from .research_extensions import TARGETS,load_target,low_hgb_proxy,LOW_HGB_FEATURES
from .nhanes_v4c_endpoints import TEST,TARGET_FEATURES,endpoint_features
from .nhanes_v4b import load_harmonized

CORE_TASKS=("diabetes_full","diabetes_fasting","sepsis","readmission")
EXTRA_TASKS=(*TARGET_FEATURES,"icu48","mortality60")
TASKS=CORE_TASKS+EXTRA_TASKS

def load_existing(task,cache):
    if task in CORE_TASKS:return load_task(task,cache)
    if task=="icu48":
        from .temporal_icu import load
        a,_,sa=load("a",cache,48);b,_,sb=load("b",cache,48);c,_,sc=load("c",cache,48)
        dev=pd.concat([a,b],ignore_index=True)
        if dev.group.duplicated().any() or set(dev.group)&set(c.group):raise ValueError("ICU overlap")
        names=STATIC+tuple(k+"_"+s for k in SERIES for s in STATS)
        return split_grouped(dev,external=True),{"C":c},names,False,[sa,sb,sc]
    if task=="mortality60":
        from . import linked_mortality as lm
        cohorts={};sources=[]
        for year in lm.DEVELOPMENT+lm.TEST:
            cohorts[year],s=lm.load(year,cache);sources+=s
        check_cohorts(cohorts)
        parts=tuple(lm.known(f) for f in split_cycles({y:cohorts[y] for y in lm.DEVELOPMENT}))
        return parts,{str(y):lm.known(cohorts[y]) for y in lm.TEST},lm.FEATURES,True,sources
    if task in TARGET_FEATURES:
        cohorts={};sources=[]
        for year in sorted(DEVELOPMENT+TEST):
            if task=="low_hemoglobin_proxy_males":
                frame,_,s=load_harmonized(year,cache)
                cols=["SEQN","label","weight","stratum","psu",*SCHEMAS["lab_with_hba1c"]]
                frame=low_hgb_proxy(frame[list(dict.fromkeys(cols))])
            else:frame,s=load_target(year,cache,task)
            frame,extra=endpoint_features(frame,year,cache)
            cohorts[year]=frame;sources+=s+extra
        check_cohorts(cohorts)
        core=LOW_HGB_FEATURES if task=="low_hemoglobin_proxy_males" else SCHEMAS["lab_with_hba1c"]
        names=tuple(dict.fromkeys(core+TARGET_FEATURES[task]))
        if task=="low_hemoglobin_proxy_males":
            # Prior endpoint schema includes FIB4 through core only if already allowed.
            assert "hemoglobin" not in names
        return split_cycles({y:cohorts[y] for y in DEVELOPMENT}),{str(y):cohorts[y] for y in TEST},names,True,sources
    raise ValueError("Unsupported task")

class EmpiricalRanks:
    """Fit on OOF predictions only. Midranks, fixed support, no test-batch ranking."""
    def fit(self,p):
        p=np.asarray(p,float)
        if p.ndim!=2 or not np.isfinite(p).all() or not len(p):raise ValueError("Invalid reference")
        self.support=[]
        for c in p.T:
            v,n=np.unique(c,return_counts=True)
            self.support.append((v,(np.cumsum(n)-n/2)/len(c)))
        return self
    def transform(self,p):
        p=np.asarray(p,float)
        if p.ndim!=2 or p.shape[1]!=len(self.support) or not np.isfinite(p).all():raise ValueError("Rank schema mismatch")
        return np.column_stack([np.interp(c,v,r,left=0.,right=1.) for c,(v,r) in zip(p.T,self.support)])

def rank_weights(r,y,w,penalty=.02,seed=42):
    """Weighted sampled pairwise logistic ranking loss + redundancy penalty.
    Correlation matrix of centered model rank scores is PSD; no test inputs.
    """
    r=np.asarray(r,float);y=np.asarray(y);w=np.asarray(w,float)
    rng=np.random.default_rng(seed);pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
    if not len(pos) or not len(neg):raise ValueError("Both classes required")
    m=min(20000,max(2000,len(y)*2))
    a=rng.choice(pos,m,p=w[pos]/w[pos].sum());b=rng.choice(neg,m,p=w[neg]/w[neg].sum())
    d=r[a]-r[b];z=r-r.mean(0);norm=np.linalg.norm(z,axis=0)
    z=np.divide(z,norm,out=np.zeros_like(z),where=norm>1e-12);corr=z.T@z
    n=r.shape[1]
    def loss(a):return np.logaddexp(0,-5*(d@a)).mean()+penalty*(a@corr@a)
    def grad(a):
        t=np.clip(5*(d@a),-50,50)
        return (-5*d/(1+np.exp(t))[:,None]).mean(0)+2*penalty*(corr@a)
    res=minimize(loss,np.ones(n)/n,jac=grad,method="SLSQP",bounds=[(0.,1.)]*n,
        constraints=[{"type":"eq","fun":lambda a:a.sum()-1,"jac":lambda a:np.ones(n)}],
        options={"maxiter":200,"ftol":1e-9})
    if not res.success or not np.isfinite(res.x).all():raise ValueError("Rank optimization failed")
    a=np.clip(res.x,0,1);return a/a.sum()

def uncertainty_gate(oof,y,w,r,global_weights):
    """Low-margin specialist with smooth gate learned only from development OOF."""
    cut=operational_thresholds(y,oof,w)["balanced"]
    distance=np.abs(oof-cut);radius=float(np.quantile(distance,.35))
    near=distance<=radius
    counts=np.bincount(y[near].astype(int),minlength=2)
    if radius<=1e-10 or min(counts)<40:
        local=global_weights;radius=0.
    else:local=rank_weights(r[near],y[near],w[near],.02,73)
    def gate(p,ranks):
        blend=np.clip(1-np.abs(p-cut)/max(radius,1e-12),0,1) if radius else np.zeros(len(p))
        return (1-blend)*(ranks@global_weights)+blend*(ranks@local)
    return gate,{"cut":float(cut),"radius":radius,"near_counts":counts.tolist(),"local_weights":local.tolist()}

class FixedUnitSplines(SplineTransformer):
    def fit(self,X,y=None):
        self.knots=np.tile(np.linspace(0,1,5)[:,None],(1,X.shape[1]))
        return super().fit(X,y)

def gam(quantile=False):
    steps=[SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)]
    steps.append(QuantileTransformer(n_quantiles=100,output_distribution="uniform",random_state=42) if quantile else MinMaxScaler(clip=True))
    # Fixed knots after fold-local scaling; handles constant imputed columns safely.
    steps.extend([FixedUnitSplines(degree=2,extrapolation="constant",include_bias=False,sparse_output=True),
        StandardScaler(with_mean=False),LogisticRegression(C=.1,max_iter=1000,random_state=42)])
    return make_pipeline(*steps)

def ebm(interactions):
    from interpret.glassbox import ExplainableBoostingClassifier
    return ExplainableBoostingClassifier(interactions=interactions,outer_bags=4,max_rounds=500,
        max_bins=64,max_interaction_bins=16,learning_rate=.035,n_jobs=1,random_state=42)

def fit_engine(parts,names,task,survey,extended=True):
    train,cal,th,conf=parts;group="SEQN" if survey else "group"
    ids=[set(f[group]) for f in parts]
    if any(ids[i]&ids[j] for i in range(len(ids)) for j in range(i)):raise ValueError("Development overlap")
    weight=lambda f:equal_cycle_weights(f) if survey else np.ones(len(f))
    x=lambda f:f[list(names)].to_numpy(float)
    y=train.label.to_numpy();w=weight(train);a=x(train)
    folds=folds_for(train)[0] if survey else group_folds(y,train.group.to_numpy(),False)
    builders={k:(lambda k=k:factory(k,1)) for k in (FIXED if extended else ("logistic_regression","hist_gradient_boosting"))}
    base_keys=list(builders)
    builders.update({"gam":lambda:gam(False),"quantile_gam":lambda:gam(True)})
    if extended:builders.update({"ebm_additive":lambda:ebm(0),"ebm_interactions":lambda:ebm(5)})
    models={};oof={}
    for k,b in builders.items():
        make=lambda b=b:FoldSafeEstimator(b())
        oof[k]=crossfit(make,a,y,folds);models[k]=make().fit(a,y)
    keys=list(models);mat=np.column_stack(list(oof.values()))
    base_idx=[keys.index(k) for k in base_keys]
    base_w=convex_weights(mat[:,base_idx],y,w);base=mat[:,base_idx]@base_w
    mix=convex_weights(mat,y,w)
    ranks=EmpiricalRanks().fit(mat);r=ranks.transform(mat)
    rw=rank_weights(r,y,w,0.);diverse=rank_weights(r,y,w,.02)
    gate,gate_info=uncertainty_gate(base,y,w,r,diverse)
    def raw(f):
        p=np.column_stack([m.predict_proba(x(f))[:,1] for m in models.values()])
        rr=ranks.transform(p);b=p[:,base_idx]@base_w
        return {**{k:p[:,j] for j,k in enumerate(keys) if k not in base_keys},
            "fixed_ensemble":b,"probability_ensemble":p@mix,"rank_equal":rr.mean(1),
            "rank_optimized":rr@rw,"rank_diverse":rr@diverse,"rank_uncertainty":gate(b,rr)}
    ca,ta,co=map(raw,(cal,th,conf));cy=cal.label.to_numpy();cw=weight(cal)
    champ=max(ca,key=lambda k:.5*roc_auc_score(cy,ca[k],sample_weight=cw)+.5*average_precision_score(cy,ca[k],sample_weight=cw))
    frozen={}
    for k,p in ca.items():
        m=fit_calibrator(p,cy,cw);cut=operational_thresholds(th.label.to_numpy(),apply_calibrator(m,ta[k]),weight(th))
        q=conformal_quantile(conf.label.to_numpy(),apply_calibrator(m,co[k]))
        frozen[k]=(m,cut,q)
    # Global term importance only; never export fitted curves or individual explanations.
    importance={}
    for k in ("ebm_additive","ebm_interactions"):
        if k in models:
            model=models[k];original=np.asarray(names)[model.keep_]
            scores=model.estimator.term_importances()
            importance[k]=[{"term":" × ".join(str(original[j]) for j in term),"importance":float(v)}
                for term,v in zip(model.estimator.term_features_,scores)]
    def score(test,repetitions=200):
        if any(v&set(test[group]) for v in ids):raise ValueError("Test overlap")
        yy=test.label.to_numpy();ww=test.weight.to_numpy() if survey else np.ones(len(test))
        records={};pred={};cuts={}
        for k,p0 in raw(test).items():
            m,c,q=frozen[k];p=apply_calibrator(m,p0);pred[k]=p;cuts[k]=c["balanced"]
            records[k]={"probability":metrics(yy,p,ww),"classification":{n:classification(yy,p,t,ww) for n,t in c.items()},
                "conformal":conformal_summary(yy,p,q)}
        intervals=uncertainty(test,pred,cuts,"fixed_ensemble",repetitions) if survey else paired_group(yy,test.group.to_numpy(),pred,cuts,repetitions)
        return {"n":len(test),"positive":int(yy.sum()),"models":records,"paired_intervals":intervals}
    return score,{"champion":champ,"features":list(names),"weights":{k:dict(zip(keys,map(float,v))) for k,v in
        {"probability":mix,"rank":rw,"diverse":diverse}.items()},"gate":gate_info,"global_ebm_importance":importance,
        "base_weights":dict(zip(base_keys,map(float,base_w)))}

def main():
    p=argparse.ArgumentParser();p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--cache",type=Path,default=Path("data/ranking-v7e"));p.add_argument("--output",type=Path,default=Path("artifacts/v7e/report.json"))
    a=p.parse_args();a.cache.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        parts,tests,names,survey,sources=load_existing(a.task,a.cache)
        score,settings=fit_engine(parts,names,a.task,survey)
        results={k:score(f) for k,f in tests.items()}
    report={"task":a.task,"settings":settings,"sources":sources,"tests":results,"limitations":[
        "Historical holdouts already inspected; exploratory only. Fixed comparator not necessarily historical best.",
        "Rank maps fit on pooled development OOF, frozen before evaluation; rank mixture search and gate reuse OOF.",
        "Correlation regularization on rank scores, not causal diversity; uncertainty gate is heuristic, not safety.",
        "NHANES weights descriptive; mortality60 excludes unknown early-censored status; no IPCW.",
        "ICU stay grouping, not verified patient IDs or new hospital. No individual predictions or clinical validation."]}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    for k,v in results.items():
        print(json.dumps({"task":a.task,"test":k,"n":v["n"],"positive":v["positive"],"champion":settings["champion"],
            "models":{m:{**r["probability"],"balanced":r["classification"]["balanced"]} for m,r in v["models"].items()},
            "paired_intervals":v["paired_intervals"],"weights":settings["weights"]},allow_nan=False),flush=True)
if __name__=="__main__":main()
