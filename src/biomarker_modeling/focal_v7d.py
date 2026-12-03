"""Matched BCE versus focal-loss MLP. Same architecture, data, seed and epochs."""
import numpy as np
import torch
from torch import nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

def focal_loss(logits,y,gamma=2.):
    bce=nn.functional.binary_cross_entropy_with_logits(logits,y,reduction="none")
    # exp(-BCE) is p_t, stable even for large logits.
    return ((1-torch.exp(-bce))**gamma*bce).mean()

class FocalClassifier:
    def __init__(self,gamma=2.,epochs=15,seed=42):
        self.gamma=gamma;self.epochs=epochs;self.seed=seed
    def fit(self,x,y):
        torch.manual_seed(self.seed);torch.set_num_threads(1)
        self.imputer=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)
        self.scaler=StandardScaler()
        a=torch.tensor(self.scaler.fit_transform(self.imputer.fit_transform(x)),dtype=torch.float32)
        b=torch.tensor(np.asarray(y).copy(),dtype=torch.float32)
        self.model=nn.Sequential(nn.Linear(a.shape[1],64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
        opt=torch.optim.AdamW(self.model.parameters(),lr=.001,weight_decay=.003)
        for _ in range(self.epochs):
            self.model.train()
            for i in torch.randperm(len(a)).split(256):
                opt.zero_grad();loss=focal_loss(self.model(a[i]).squeeze(-1),b[i],self.gamma)
                loss.backward();nn.utils.clip_grad_norm_(self.model.parameters(),5.);opt.step()
        self.model.eval();return self
    def predict_proba(self,x):
        a=torch.tensor(self.scaler.transform(self.imputer.transform(x)),dtype=torch.float32)
        with torch.no_grad():p=torch.cat([torch.sigmoid(self.model(z).squeeze(-1)) for z in a.split(256)]).numpy()
        return np.column_stack([1-p,p])
