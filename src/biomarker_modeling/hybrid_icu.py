"""V6 hybrid ICU benchmark. Freeze on A/B before first project use of C."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from .temporal_icu import load,SequenceScaler,TemporalNet
from .external_research import STATIC,SERIES,STATS,FoldSafeEstimator,split_grouped,group_bootstrap
from .nhanes_advanced import factory,fit_calibrator,apply_calibrator,thresholds,classification
from .nhanes_v3 import conformal_quantile,conformal_summary
from .nhanes_v4c import convex_weights
from .nhanes import metrics

TAB=("catboost","xgboost","lightgbm","hist_gradient_boosting","extra_trees","logistic_regression")
NEURAL=("lstm","grud","tcn","tft_style")
FEATURES=STATIC+tuple(k+"_"+s for k in SERIES for s in STATS)


class FusionNet(nn.Module):
    def __init__(self,name,d,s):
        super().__init__()
        self.encoder=TemporalNet(name,d)
        # Reuse the sequence representation, rather than only the scalar logit.
        h=self.encoder.head.in_features
        self.encoder.head=nn.Identity()
        self.head=nn.Sequential(nn.Linear(h+s,48),nn.LayerNorm(48),nn.ReLU(),nn.Dropout(.15),nn.Linear(48,1))
    def forward(self,x,s):
        z=self.encoder(x)
        return self.head(torch.cat([z,s],dim=1)).squeeze(-1)


class NeuralPredictor:
    def __init__(self,name,epochs=20,seed=42):
        self.name=name;self.epochs=epochs;self.seed=seed
    def fit(self,x,s,y):
        torch.manual_seed(self.seed);torch.set_num_threads(1)
        self.scale=SequenceScaler().fit(x)
        self.imp=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)
        self.stat=StandardScaler()
        a=torch.tensor(self.scale.transform(x))
        b=torch.tensor(self.stat.fit_transform(self.imp.fit_transform(s)),dtype=torch.float32)
        y=torch.tensor(y,dtype=torch.float32)
        self.model=FusionNet(self.name,x.shape[2],b.shape[1])
        opt=torch.optim.AdamW(self.model.parameters(),lr=.002,weight_decay=.001)
        self.model.train()
        for _ in range(self.epochs):
            for i in torch.randperm(len(a)).split(128):
                opt.zero_grad()
                loss=nn.functional.binary_cross_entropy_with_logits(self.model(a[i],b[i]),y[i])
                loss.backward();nn.utils.clip_grad_norm_(self.model.parameters(),5.);opt.step()
        self.model.eval()
        return self
    def predict(self,x,s):
        a=torch.tensor(self.scale.transform(x))
        b=torch.tensor(self.stat.transform(self.imp.transform(s)),dtype=torch.float32)
        with torch.no_grad():
            return torch.cat([torch.sigmoid(self.model(a[i:i+128],b[i:i+128])) for i in range(0,len(a),128)]).numpy()


def paired_bootstrap(y,groups,probs,base,repetitions=200,seed=42):
    y=np.asarray(y);ids,inv=np.unique(groups,return_inverse=True)
    rng=np.random.default_rng(seed);samples={k:[] for k in probs if k!=base}
    for _ in range(repetitions):
        w=np.bincount(rng.integers(0,len(ids),len(ids)),minlength=len(ids))[inv]
        if any(w[y==c].sum()==0 for c in (0,1)):continue
        b=roc_auc_score(y,probs[base],sample_weight=w)
        for k in samples:samples[k].append(roc_auc_score(y,probs[k],sample_weight=w)-b)
    return {"baseline":base,"unit":"stay","intervals":{k:{"delta":float(roc_auc_score(y,probs[k])-roc_auc_score(y,probs[base])),
       "percentile_95":np.quantile(v,[.025,.975]).tolist(),"replicates":len(v)} for k,v in samples.items() if len(v)>=20}}


def freeze(dev,seq,epochs=20,extended=True):
    if dev.group.duplicated().any():raise ValueError("Duplicate stay")
    parts=split_grouped(dev,external=True);lookup={k:i for i,k in enumerate(dev.group)}
    arrays=[seq[[lookup[k] for k in f.group]] for f in parts]
    fit,cal,th,conf=parts;u=arrays[0];x=fit[list(FEATURES)].to_numpy(float);s=fit[list(STATIC)].to_numpy(float);y=fit.label.to_numpy()
    folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(x,y,fit.group))
    families=TAB+NEURAL if extended else ("logistic_regression","lstm")
    models={};oof=np.full((len(fit),len(families)),np.nan)
    for j,k in enumerate(families):
        for a,b in folds:
            if k in NEURAL:
                m=NeuralPredictor(k,epochs).fit(u[a],s[a],y[a]);oof[b,j]=m.predict(u[b],s[b])
            else:
                m=FoldSafeEstimator(factory(k,1)).fit(x[a],y[a]);oof[b,j]=m.predict_proba(x[b])[:,1]
        if k in NEURAL:models[k]=NeuralPredictor(k,epochs).fit(u,s,y)
        else:models[k]=FoldSafeEstimator(factory(k,1)).fit(x,y)
    if not np.isfinite(oof).all():raise ValueError("Incomplete OOF")
    idxs={"tabular_ensemble":[i for i,k in enumerate(families) if k in TAB],
          "neural_ensemble":[i for i,k in enumerate(families) if k in NEURAL],
          "hybrid_ensemble":list(range(len(families)))}
    weights={k:convex_weights(oof[:,v],y,np.ones(len(y))) for k,v in idxs.items()}
    def raw(f,z):
        x=f[list(FEATURES)].to_numpy(float);s=f[list(STATIC)].to_numpy(float)
        p=np.column_stack([models[k].predict(z,s) if k in NEURAL else models[k].predict_proba(x)[:,1] for k in families])
        return {**dict(zip(families,p.T)),**{k:p[:,v]@weights[k] for k,v in idxs.items()}}
    a,b,c=[raw(f,z) for f,z in zip(parts[1:],arrays[1:])]
    frozen={}
    for k in a:
        m=fit_calibrator(a[k],cal.label.to_numpy(),np.ones(len(cal)))
        cut=thresholds(th.label.to_numpy(),apply_calibrator(m,b[k]),np.ones(len(th)))
        q=conformal_quantile(conf.label.to_numpy(),apply_calibrator(m,c[k]))
        frozen[k]=(m,cut,q)
    # Simple predeclared OOD score: max robust standardized deviation + missing fraction.
    # Fit distribution on fit, threshold on calibration; not validated clinical safety.
    median=np.nanmedian(np.where(np.isfinite(x),x,np.nan),axis=0)
    lo,hi=np.nanquantile(x,[.25,.75],axis=0)
    use=np.isfinite(median)&np.isfinite(hi-lo)&((hi-lo)>1e-8)
    def ood(f):
        a=f[list(FEATURES)].to_numpy(float)[:,use]
        z=np.where(np.isfinite(a),np.abs((a-median[use])/(hi-lo)[use]),0.)
        return np.log1p(z).mean(axis=1)+np.mean(~np.isfinite(a),axis=1)
    if not use.any():raise ValueError("No OOD features")
    limit=float(np.quantile(ood(cal),.95))
    def score(test,tx,repetitions=200):
        if set(dev.group)&set(test.group):raise ValueError("Holdout overlap")
        p0=raw(test,tx);y=test.label.to_numpy();records={};probs={};cuts={}
        for k,(m,cut,q) in frozen.items():
            p=apply_calibrator(m,p0[k]);probs[k]=p;cuts[k]=cut["balanced"]
            records[k]={"probability":metrics(y,p),"classification":{n:classification(y,p,t) for n,t in cut.items()},"conformal":conformal_summary(y,p,q)}
        p=probs["hybrid_ensemble"];q=frozen["hybrid_ensemble"][2]
        accept=((p<=q).astype(int)+((1-p)<=q).astype(int)==1)&(ood(test)<=limit)
        selective={"coverage":float(accept.mean()),"n_accepted":int(accept.sum()),"n_abstained":int((~accept).sum())}
        if accept.any():
            selective["classification"]=classification(y[accept],p[accept],cuts["hybrid_ensemble"])
        return {"n_test":len(test),"positive":int(y.sum()),"models":records,"selective_hybrid":selective,
            "intervals":group_bootstrap(y,test.group.to_numpy(),probs,cuts,repetitions),
            "paired_auc":paired_bootstrap(y,test.group.to_numpy(),probs,"tabular_ensemble",repetitions)}
    return score,{"n_development":len(dev),"partition_sizes":[len(p) for p in parts],
          "weights":{k:{families[i]:float(w) for i,w in zip(idxs[k],weights[k])} for k in idxs},"ood_threshold":limit}


def main():
    p=argparse.ArgumentParser();p.add_argument("--hours",type=int,choices=[24,48],default=48)
    p.add_argument("--epochs",type=int,default=20);p.add_argument("--cache",type=Path,default=Path("data/external"))
    p.add_argument("--output",type=Path,default=Path("artifacts/hybrid/report.json"));a=p.parse_args();a.cache.mkdir(parents=True,exist_ok=True)
    fa,xa,sa=load("a",a.cache,a.hours);fb,xb,sb=load("b",a.cache,a.hours)
    with threadpool_limits(limits=1):
        score,settings=freeze(pd.concat([fa,fb],ignore_index=True),np.concatenate([xa,xb]),a.epochs)
        # C is not loaded until all preprocessing, weights and decisions have been frozen.
        fc,xc,sc=load("c",a.cache,a.hours);report=score(fc,xc)
    report.update({"settings":settings,"hours":a.hours,"sources":sa+sb+sc,"scope":"first project evaluation of PhysioNet C; A/B development",
        "limitations":["Stay identifiers only; possible patient overlap unknown.","Same challenge source, not independent hospital validation.",
          "C first use is project-specific, not unknown to the literature.","OOD heuristic and abstention not clinical safety guarantees.",
          "Bootstrap conditional on fitted models; no patient-level outputs."]})
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps({"hours":a.hours,"n_test":report["n_test"],"models":{k:{**v["probability"],**v["classification"]["balanced"]} for k,v in report["models"].items()},"paired_auc":report["paired_auc"],"selective":report["selective_hybrid"]},allow_nan=False),flush=True)

if __name__=="__main__":main()
