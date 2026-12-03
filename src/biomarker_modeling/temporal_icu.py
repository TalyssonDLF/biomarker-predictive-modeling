"""Sequence experiments on PhysioNet 2012 A/B, previously inspected exploratory test."""
import argparse,io,json,tarfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from .external_research import PHYSIONET,SERIES,STATIC,download,summarize_icu,split_grouped,evaluate,group_bootstrap
from .nhanes import metrics
from .nhanes_advanced import fit_calibrator,apply_calibrator,thresholds,classification
from .nhanes_v3 import conformal_quantile,conformal_summary


def encode_record(frame,hours):
    if hours not in (24,48):raise ValueError("Unsupported landmark")
    t=frame.Time.astype(str).str.extract(r"^(\d+):([0-5]\d)$")
    minute=pd.to_numeric(t[0],errors="coerce")*60+pd.to_numeric(t[1],errors="coerce")
    value=pd.to_numeric(frame.Value,errors="coerce")
    a=frame.assign(minute=minute,value=value)
    a=a.loc[a.minute.between(0,hours*60)&np.isfinite(a.value)&a.value.ge(0)]
    row=summarize_icu(frame,hours)
    # Bin ending at hour 1,...,hours. Exact 00:00 goes to the first bin.
    a=a.loc[a.Parameter.isin(SERIES)].assign(bin=lambda f:np.maximum(0,np.ceil(f.minute/60).astype(int)-1))
    mat=a.groupby(["bin","Parameter"]).value.mean().unstack().reindex(index=range(hours),columns=SERIES).to_numpy(np.float32)
    return row,mat


def load(which,cache,hours):
    raw,s=download(PHYSIONET+"set-"+which+".tar.gz",cache,"set-"+which+".tar.gz")
    outcome,o=download(PHYSIONET+"Outcomes-"+which+".txt",cache,"Outcomes-"+which+".txt")
    labels=pd.read_csv(io.BytesIO(outcome)).set_index("RecordID")["In-hospital_death"]
    rows=[];seq=[]
    with tarfile.open(fileobj=io.BytesIO(raw),mode="r:gz") as t:
        for m in t:
            if not m.isfile() or not m.name.endswith(".txt"):continue
            if m.size>500000:raise ValueError("Record too large")
            r,x=encode_record(pd.read_csv(t.extractfile(m)),hours);rows.append(r);seq.append(x)
    f=pd.DataFrame(rows)
    if f.record_id.duplicated().any() or labels.index.duplicated().any() or set(f.record_id)!=set(labels.index):raise ValueError("Invalid linkage")
    f["label"]=f.record_id.map(labels);f["group"]=f.record_id
    return f,np.stack(seq),[s,o]


class SequenceScaler:
    def fit(self,x):
        mask=np.isfinite(x);n=mask.sum((0,1));safe=np.where(mask,x,0.)
        self.mean=safe.sum((0,1))/np.maximum(n,1)
        self.std=np.sqrt(np.where(mask,(safe-self.mean)**2,0.).sum((0,1))/np.maximum(n,1))
        self.std=np.where(self.std>1e-6,self.std,1.)
        return self
    def transform(self,x):
        m=np.isfinite(x);v=np.where(m,(x-self.mean)/self.std,0.)
        d=np.zeros_like(v)
        for t in range(1,v.shape[1]):d[:,t]=np.where(m[:,t-1],1.,d[:,t-1]+1.)
        return np.stack([v,m.astype(float),d],axis=-1).astype(np.float32)


class TemporalNet(nn.Module):
    def __init__(self,name,d,hidden=48):
        super().__init__();self.name=name;self.hidden=hidden
        self.head=nn.Linear(hidden,1)
        if name=="grud":
            self.dx=nn.Linear(d,d);self.dh=nn.Linear(d,hidden);self.cell=nn.GRUCell(2*d,hidden)
        elif name=="lstm":
            self.lstm=nn.LSTM(3*d,hidden,batch_first=True)
        elif name=="tcn":
            self.layers=nn.ModuleList([nn.Conv1d(3*d if i==0 else hidden,hidden,3,dilation=2**i) for i in range(4)])
        elif name=="tft_style":
            # Encoder-only TFT-inspired network: feature gates, recurrent encoder, causal self-attention, gated residual.
            self.gate=nn.Linear(3*d,3*d);self.project=nn.Linear(3*d,hidden)
            self.lstm=nn.LSTM(hidden,hidden,batch_first=True)
            self.attn=nn.MultiheadAttention(hidden,4,batch_first=True)
            self.res=nn.Linear(hidden,hidden);self.norm=nn.LayerNorm(hidden)
        else:raise ValueError(name)
    def forward(self,x):
        v,m,d=x.unbind(-1)
        if self.name=="grud":
            h=x.new_zeros(x.shape[0],self.hidden);last=x.new_zeros(v.shape[0],v.shape[2])
            for t in range(v.shape[1]):
                decay=torch.exp(-torch.relu(self.dx(d[:,t])))
                h=h*torch.exp(-torch.relu(self.dh(d[:,t])))
                z=m[:,t]*v[:,t]+(1-m[:,t])*decay*last
                h=self.cell(torch.cat([z,m[:,t]],-1),h)
                last=torch.where(m[:,t].bool(),v[:,t],last)
            out=h
        else:
            a=torch.cat([v,m,torch.log1p(d)],-1)
            if self.name=="lstm":out=self.lstm(a)[0][:,-1]
            elif self.name=="tcn":
                a=a.transpose(1,2)
                for i,layer in enumerate(self.layers):
                    a=torch.relu(layer(nn.functional.pad(a,(2*2**i,0))))
                out=a[:,:,-1]
            else:
                a=self.project(a*torch.sigmoid(self.gate(a)));h=self.lstm(a)[0]
                mask=torch.triu(torch.ones(h.shape[1],h.shape[1],device=h.device,dtype=torch.bool),1)
                z=self.attn(h,h,h,attn_mask=mask,need_weights=False)[0]
                out=self.norm(h+torch.sigmoid(self.res(h))*z)[:,-1]
        return self.head(out).squeeze(-1)


def fit_net(name,x,y,epochs=20,seed=42):
    torch.manual_seed(seed);torch.set_num_threads(1)
    model=TemporalNet(name,x.shape[2]);a=torch.tensor(x);b=torch.tensor(y,dtype=torch.float32)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    model.train()
    for _ in range(epochs):
        for i in torch.randperm(len(a)).split(128):
            opt.zero_grad();loss=nn.functional.binary_cross_entropy_with_logits(model(a[i]),b[i]);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
    model.eval()
    def predict(z):
        with torch.no_grad():return torch.cat([torch.sigmoid(model(t)) for t in torch.tensor(z).split(128)]).numpy()
    return predict


def experiment(dev,dx,test,tx,epochs=20,repetitions=200):
    if set(dev.group)&set(test.group):raise ValueError("Record overlap")
    parts=split_grouped(dev,external=True);lookup={k:i for i,k in enumerate(dev.group)}
    seq=[dx[[lookup[k] for k in f.group]] for f in parts];scale=SequenceScaler().fit(seq[0])
    a,b,c,d=[scale.transform(x) for x in seq];z=scale.transform(tx)
    records={};probs={};cuts={}
    for name in ("lstm","grud","tcn","tft_style"):
        pred=fit_net(name,a,parts[0].label.to_numpy(),epochs)
        cal=fit_calibrator(pred(b),parts[1].label.to_numpy(),np.ones(len(b)))
        cut=thresholds(parts[2].label.to_numpy(),apply_calibrator(cal,pred(c)),np.ones(len(c)))
        q=conformal_quantile(parts[3].label.to_numpy(),apply_calibrator(cal,pred(d)))
        p=apply_calibrator(cal,pred(z));probs[name]=p;cuts[name]=cut["balanced"]
        records[name]={"probability":metrics(test.label,p),"classification":{k:classification(test.label,p,v) for k,v in cut.items()},
                       "conformal":conformal_summary(test.label.to_numpy(),p,q)}
    return {"n_fit":len(a),"n_test":len(z),"models":records,
            "bootstrap":group_bootstrap(test.label.to_numpy(),test.group.to_numpy(),probs,cuts,repetitions),
            "tabular_reference":evaluate(parts,test,STATIC+tuple(k+"_last" for k in SERIES),bootstrap=repetitions)}


def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=Path("data/external"))
    p.add_argument("--output",type=Path,default=Path("artifacts/temporal/report.json"))
    p.add_argument("--hours",type=int,choices=[24,48],default=48);p.add_argument("--epochs",type=int,default=20)
    a=p.parse_args();a.cache.mkdir(parents=True,exist_ok=True)
    dev,dx,s=load("a",a.cache,a.hours);test,tx,t=load("b",a.cache,a.hours)
    report=experiment(dev,dx,test,tx,a.epochs)
    report.update({"hours":a.hours,"sources":s+t,"scope":"exploratory reuse of ICU A/B; C unused",
        "limitations":["No patient identifiers, record bootstrap only.","ICU stays >=48h selection.","Hourly aggregation; measurement timestamps not release times.",
         "GRU-D variant uses learned input/hidden decay; TFT-inspired encoder, not full forecasting TFT.",
         "Sequence models use time series only; tabular reference also includes static covariates.",
         "Conditional bootstrap; no clinical validation or individual outputs."]})
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps({"hours":a.hours,"n_test":report["n_test"],"models":report["models"]},allow_nan=False),flush=True)

if __name__=="__main__":main()
