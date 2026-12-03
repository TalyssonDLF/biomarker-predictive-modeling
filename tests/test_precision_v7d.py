import numpy as np
import pytest
pd=pytest.importorskip("pandas")
pytest.importorskip("optuna")
from biomarker_modeling.precision_v7d import hard_weights,disagreement_audit,optimize_mix,fit_engine
from biomarker_modeling.external_research import split_grouped

def test_hard_weights_class_normalization():
    y=np.array([0,0,1,1]);p=np.array([.1,.9,.9,.1])
    w=hard_weights(y,p)
    assert w[1]>w[0] and w[3]>w[2]
    assert np.isclose(w[y==0].mean(),1) and np.isclose(w[y==1].mean(),1)
    assert np.all(w>0)
    with pytest.raises(ValueError):hard_weights(y,np.array([np.nan,0,1,1]))

def test_audit_suppresses_small_cells():
    y=np.repeat([0,1],100);p=np.r_[np.zeros(80),np.ones(20),np.ones(90),np.zeros(10)]
    a=disagreement_audit(y,p)
    assert a["recorded_negative_high_score"]["count"]==20
    assert a["recorded_positive_low_score"]=={"suppressed":True}

def test_simplex():
    y=np.tile([0,1],50);p=np.column_stack([.1+.8*y,np.full(len(y),.5)])
    a,b,s=optimize_mix(p,y,np.ones(len(y)),4)
    assert np.all(a>=0) and np.all(b>=0) and np.isclose(a.sum(),1) and np.isclose(b.sum(),1)
    assert s["chosen_utility"]>=s["convex_utility"]

def test_nested_refinement_and_overlap():
    rng=np.random.default_rng(42);n=900
    f=pd.DataFrame({"group":np.repeat(np.arange(n//2),2),"label":rng.binomial(1,.3,n),
       "age_lower":rng.normal(55,10,n),"number_inpatient":rng.poisson(1,n),"number_emergency":rng.poisson(1,n)})
    *parts,test=split_grouped(f)
    score,settings=fit_engine(parts,("age_lower","number_inpatient","number_emergency"),"readmission",False,extended=False,trials=4)
    r=score(test,30)
    assert set(r["models"])=={"fixed_ensemble","hard_control","hard_mining","residual_refinement","convex_refined_ensemble","bayesian_refined_ensemble"}
    assert r["n"]==len(test)
    assert settings["champion"] in r["models"]
    with pytest.raises(ValueError,match="overlap"):score(parts[0],30)

def test_focal_matches_bce_at_gamma_zero():
    torch=pytest.importorskip("torch")
    from biomarker_modeling.focal_v7d import focal_loss,FocalClassifier
    x=torch.tensor([-8.,-1.,1.,8.],requires_grad=True);y=torch.tensor([0.,1.,0.,1.])
    assert torch.allclose(focal_loss(x,y,0.),torch.nn.functional.binary_cross_entropy_with_logits(x,y))
    loss=focal_loss(x,y,2.);loss.backward()
    assert torch.isfinite(x.grad).all()
    rng=np.random.default_rng(42);a=rng.normal(size=(80,5));a[::4,0]=np.nan
    m=FocalClassifier(epochs=2).fit(a,np.tile([0,1],40))
    p=m.predict_proba(a[:4]);assert p.shape==(4,2) and np.isfinite(p).all() and np.allclose(p.sum(1),1)
