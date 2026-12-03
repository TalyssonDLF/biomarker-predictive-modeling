import numpy as np
import pytest
pd=pytest.importorskip("pandas")
pytest.importorskip("optuna")
from biomarker_modeling.sepsis_research import extract,SERIES,STATIC,IneligibleTimeline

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


def test_sepsis_clock_offsets_gaps_and_landmark_exclusions():
    f=pd.DataFrame({k:np.arange(6,dtype=float) for k in SERIES+STATIC})
    f["ICULOS"]=[4,7,9,12,13,14];f["SepsisLabel"]=[0,0,0,1,1,1]
    r=extract(f,"offset")
    assert r["HR_last"]==3 and r["HR_count"]==4 and r["label"]==1
    assert extract(f.iloc[:3],"short") is None
    with pytest.raises(IneligibleTimeline,match="landmark_unavailable"):
        extract(f.drop(index=3),"missing")
    with pytest.raises(IneligibleTimeline,match="duplicate_landmark"):
        extract(f.assign(ICULOS=[4,7,9,12,12,14]),"duplicate")
    with pytest.raises(IneligibleTimeline,match="invalid_prefix_clock"):
        extract(f.assign(ICULOS=[4,9,7,12,13,14]),"unordered")


def test_survival_breslow_ties_against_manual_risk_sets():
    torch=pytest.importorskip("torch")
    from biomarker_modeling.deep_survival import breslow_loss
    risk=np.array([.1,.2,.3,.4]);event=np.array([1.,1.,0.,1.]);time=np.array([5.,5.,9.,20.])
    expected=-sum(risk[i]-np.log(np.exp(risk[time>=time[i]]).sum()) for i in range(4) if event[i])/event.sum()
    got=breslow_loss(torch.tensor(risk),torch.tensor(event),torch.tensor(time))
    assert np.isclose(got.item(),expected)
