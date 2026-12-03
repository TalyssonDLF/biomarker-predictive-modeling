import numpy as np
import pytest
pd=pytest.importorskip("pandas")
pytest.importorskip("optuna")
from biomarker_modeling.sepsis_research import extract,SERIES,STATIC

def test_sepsis_landmark_and_no_future():
    f=pd.DataFrame({k:np.arange(15,dtype=float) for k in SERIES+STATIC})
    f["SepsisLabel"]=[0]*11+[1]*4;f["ICULOS"]=np.arange(1,16)
    r=extract(f,"record")
    assert r["label"]==1 and r["HR_last"]==11 and r["HR_max"]==11
    f.loc[12:,"HR"]=999
    assert extract(f,"record")==r
    assert extract(f.iloc[:11],"short") is None
    assert "SepsisLabel" not in r and "ICULOS" not in r

def test_fusion_architectures():
    torch=pytest.importorskip("torch")
    from biomarker_modeling.hybrid_icu import FusionNet,paired_bootstrap
    for k in ("lstm","grud","tcn","tft_style"):
        m=FusionNet(k,3,4)
        assert m(torch.zeros(2,12,3,3),torch.zeros(2,4)).shape==(2,)
    y=np.tile([0,1],40);p=np.where(y,.9,.1)
    r=paired_bootstrap(y,np.arange(len(y)),{"base":p,"candidate":p},"base",30)
    assert r["intervals"]["candidate"]["percentile_95"]==[0.,0.]

def test_survival_target_and_deepsurv():
    pytest.importorskip("sksurv");torch=pytest.importorskip("torch")
    from biomarker_modeling.survival_v6 import survival_target
    from biomarker_modeling.deep_survival import DeepSurv,breslow_loss
    f=pd.DataFrame({"event":[1,1,0,1],"months":[5,72,50,20]})
    y=survival_target(f);assert y["event"].tolist()==[True,False,False,True]
    assert torch.isfinite(breslow_loss(torch.tensor([.1,.2,.3,.4]),torch.tensor([1.,1.,0.,1.]),torch.tensor([5.,5.,9.,20.])))
    m=DeepSurv(epochs=2).fit(np.arange(8).reshape(4,2)/8,y)
    for fn in m.predict_survival_function(np.zeros((2,2))):
        p=fn(np.array([1.,10.,30.]));assert np.all(np.diff(p)<=0) and np.all((p>=0)&(p<=1))
