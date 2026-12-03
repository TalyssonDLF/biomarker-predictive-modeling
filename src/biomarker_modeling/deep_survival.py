"""Small DeepSurv-style Cox network, full-batch Breslow tied-event loss."""
import numpy as np
import torch
from torch import nn


def breslow_loss(risk,event,time):
    order=torch.argsort(time,descending=True);r=risk[order];e=event[order];t=time[order]
    _,counts=torch.unique_consecutive(t,return_counts=True)
    end=torch.cumsum(counts,0)-1
    logden=torch.repeat_interleave(torch.logcumsumexp(r,dim=0)[end],counts)
    return -((r-logden)*e).sum()/e.sum().clamp_min(1)


class DeepSurv:
    def __init__(self,epochs=60,seed=42):
        self.epochs=epochs;self.seed=seed
    def fit(self,x,y):
        torch.manual_seed(self.seed);torch.set_num_threads(1)
        # Packed structured fields can have incompatible strides.
        a=torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))
        e=torch.from_numpy(np.ascontiguousarray(y["event"],dtype=np.float32))
        t=torch.from_numpy(np.ascontiguousarray(y["time"],dtype=np.float32))
        if not torch.isfinite(a).all() or not torch.isfinite(t).all() or e.sum()==0:
            raise ValueError("Invalid survival training data")
        self.model=nn.Sequential(nn.Linear(a.shape[1],32),nn.ReLU(),nn.Dropout(.1),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
        opt=torch.optim.AdamW(self.model.parameters(),lr=.003,weight_decay=.01)
        for _ in range(self.epochs):
            self.model.train();opt.zero_grad();r=self.model(a).squeeze(1)
            loss=breslow_loss(r,e,t);loss.backward();nn.utils.clip_grad_norm_(self.model.parameters(),5.);opt.step()
        self.model.eval();r=self.predict(x)
        self.offset=float(r.mean());rr=np.exp(np.clip(r-self.offset,-30,30))
        self.times=np.unique(y["time"][y["event"]])
        self.cumulative=np.cumsum([np.sum(y["event"]&(y["time"]==t))/rr[y["time"]>=t].sum() for t in self.times])
        return self
    def predict(self,x):
        with torch.no_grad():return self.model(torch.tensor(x,dtype=torch.float32)).squeeze(1).numpy()
    def predict_survival_function(self,x):
        rr=np.exp(np.clip(self.predict(x)-self.offset,-30,30))
        def fn(v,t):
            idx=np.searchsorted(self.times,t,side="right")-1
            h=np.where(idx>=0,self.cumulative[np.maximum(idx,0)],0.)
            return np.exp(-v*h)
        return [lambda t,v=v:fn(v,t) for v in rr]
