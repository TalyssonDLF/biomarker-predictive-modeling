"""Optional CPU-only research FT-style transformer and autoencoder baseline.

Preprocessing fits inside each fold. No pretrained weights or external API.
"""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn


class FeatureTransformer(nn.Module):
    def __init__(self,n,d=16):
        super().__init__()
        self.weight=nn.Parameter(torch.randn(n,d)*.1)
        self.bias=nn.Parameter(torch.zeros(n,d))
        self.cls=nn.Parameter(torch.zeros(1,1,d))
        layer=nn.TransformerEncoderLayer(d,4,64,dropout=.1,batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1))

    def forward(self,x):
        tokens=x.unsqueeze(-1)*self.weight+self.bias
        return self.head(self.encoder(torch.cat([self.cls.expand(len(x),-1,-1),tokens],dim=1))[:,0]).squeeze(-1)


class TorchTabularClassifier:
    def __init__(self,kind="ft",epochs=12):
        self.kind=kind;self.epochs=epochs

    def fit(self,x,y):
        torch.manual_seed(42);torch.set_num_threads(1)
        self.imputer=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)
        self.scaler=StandardScaler()
        data=torch.tensor(self.scaler.fit_transform(self.imputer.fit_transform(x)),dtype=torch.float32)
        target=torch.tensor(y,dtype=torch.float32)
        n=data.shape[1]
        if self.kind=="ft":
            self.model=FeatureTransformer(n)
        elif self.kind=="ae":
            self.encoder=nn.Sequential(nn.Linear(n,48),nn.ReLU(),nn.Linear(48,12))
            self.model=nn.Sequential(self.encoder,nn.Linear(12,48),nn.ReLU(),nn.Linear(48,n))
        else:raise ValueError("Unknown architecture")
        optimizer=torch.optim.AdamW(self.model.parameters(),lr=.002,weight_decay=.01)
        self.model.train()
        for _ in range(self.epochs):
            for ix in torch.randperm(len(data)).split(128):
                optimizer.zero_grad()
                output=self.model(data[ix])
                loss=(nn.functional.binary_cross_entropy_with_logits(output,target[ix])
                      if self.kind=="ft" else nn.functional.mse_loss(output,data[ix]))
                loss.backward();optimizer.step()
        self.model.eval()
        if self.kind=="ae":
            with torch.no_grad():latent=self.encoder(data).numpy()
            self.classifier=LogisticRegression(max_iter=1000).fit(latent,y)
        return self

    def predict_proba(self,x):
        data=torch.tensor(self.scaler.transform(self.imputer.transform(x)),dtype=torch.float32)
        with torch.no_grad():
            if self.kind=="ae":return self.classifier.predict_proba(self.encoder(data).numpy())
            p=torch.cat([torch.sigmoid(self.model(b)) for b in data.split(128)]).numpy()
        return np.column_stack([1-p,p])
