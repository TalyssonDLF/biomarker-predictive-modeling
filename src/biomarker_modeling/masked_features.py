"""Train-only masked reconstruction followed by supervised classifier."""
import numpy as np
import torch
from torch import nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

class MaskedFeatureClassifier:
    def __init__(self,epochs=10,seed=42):
        self.epochs=epochs;self.seed=seed
    def fit(self,x,y):
        torch.manual_seed(self.seed);torch.set_num_threads(1)
        self.imp=SimpleImputer(strategy="median",keep_empty_features=True)
        self.scale=StandardScaler()
        a=self.scale.fit_transform(self.imp.fit_transform(x));obs=np.isfinite(x)
        v=torch.tensor(a,dtype=torch.float32);m=torch.tensor(obs,dtype=torch.bool)
        d=v.shape[1];h=min(64,max(8,d))
        self.encoder=nn.Sequential(nn.Linear(2*d,h),nn.LayerNorm(h),nn.GELU(),nn.Linear(h,max(4,h//2)),nn.GELU())
        decoder=nn.Linear(max(4,h//2),d)
        opt=torch.optim.AdamW(list(self.encoder.parameters())+list(decoder.parameters()),lr=.002,weight_decay=.001)
        for _ in range(self.epochs):
            for i in torch.randperm(len(v)).split(256):
                target=m[i]&(torch.rand(v[i].shape)<.25)
                if not target.any():continue
                visible=m[i]&~target
                inp=torch.cat([torch.where(visible,v[i],0.),visible.float()],1)
                pred=decoder(self.encoder(inp))
                loss=(pred[target]-v[i][target]).square().mean()
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(self.encoder.parameters(),5.);opt.step()
        self.encoder.eval()
        self.model=LogisticRegression(C=.1,max_iter=1000,random_state=self.seed).fit(self.transform(x),y)
        return self
    def transform(self,x):
        v=torch.tensor(self.scale.transform(self.imp.transform(x)),dtype=torch.float32)
        m=torch.tensor(np.isfinite(x),dtype=torch.bool)
        with torch.no_grad():z=self.encoder(torch.cat([torch.where(m,v,0.),m.float()],1)).numpy()
        return np.column_stack([v.numpy(),m.numpy(),z])
    def predict_proba(self,x):return self.model.predict_proba(self.transform(x))
