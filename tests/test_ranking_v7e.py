import numpy as np
import pytest
pd=pytest.importorskip("pandas")
pytest.importorskip("optuna")
from biomarker_modeling.ranking_v7e import EmpiricalRanks,rank_weights,uncertainty_gate,gam,ebm,fit_engine
from biomarker_modeling.external_research import split_grouped

def test_empirical_ranks_frozen_ties_and_batch_independence():
    p=np.array([[.1,.3],[.1,.5],[.9,.7]])
    model=EmpiricalRanks().fit(p)
    assert np.isclose(model.transform(p)[0,0],1/3)
    a=np.array([[.2,.4],[.8,.8]])
    assert np.allclose(model.transform(a[:1]),model.transform(a)[:1])
    assert np.allclose(model.transform(np.array([[0.,1.]])),[[0,1]])
    with pytest.raises(ValueError):model.transform(a[:,:1])

def test_rank_weights_and_gate():
    y=np.tile([0,1],100);r=np.column_stack([.1+.8*y,np.full(len(y),.5)])
    w=np.ones(len(y));a=rank_weights(r,y,w)
    assert np.all(a>=0) and np.isclose(a.sum(),1) and a[0]>a[1]
    gate,settings=uncertainty_gate(r[:,0],y,w,r,a)
    p=gate(r[:,0],r)
    assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
    assert np.allclose(gate(r[:1,0],r[:1]),p[:1])

def test_gam_sparse_missing_constant():
    rng=np.random.default_rng(42);y=np.tile([0,1],75)
    x=np.column_stack([rng.normal(size=len(y)),np.ones(len(y)),np.full(len(y),np.nan)])
    x[::4,0]=np.nan
    for q in (False,True):
        m=gam(q).fit(x,y);p=m.predict_proba(x[:4])
        assert p.shape==(4,2) and np.isfinite(p).all()

def test_ebm_global_importance():
    pytest.importorskip("interpret.glassbox")
    rng=np.random.default_rng(42);x=rng.normal(size=(200,4));y=(x[:,0]+x[:,1]>0).astype(int)
    x[::5,2]=np.nan
    for i in (0,5):
        m=ebm(i).fit(x,y)
        assert np.isfinite(m.predict_proba(x[:5])).all()
        assert len(m.term_importances())==len(m.term_features_)

def test_engine_and_overlap():
    rng=np.random.default_rng(42);n=900
    f=pd.DataFrame({"group":np.repeat(np.arange(n//2),2),"label":rng.binomial(1,.3,n),
        "age_lower":rng.normal(55,10,n),"number_inpatient":rng.poisson(1,n),"number_emergency":rng.poisson(1,n)})
    *parts,test=split_grouped(f)
    score,settings=fit_engine(parts,("age_lower","number_inpatient","number_emergency"),"readmission",False,extended=False)
    r=score(test,30)
    assert set(r["models"])=={"gam","quantile_gam","fixed_ensemble","probability_ensemble","rank_equal","rank_optimized","rank_diverse","rank_uncertainty"}
    assert r["n"]==len(test) and settings["champion"] in r["models"]
    with pytest.raises(ValueError,match="overlap"):score(parts[0],30)
