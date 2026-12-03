import numpy as np
import pytest
pd=pytest.importorskip("pandas")
pytest.importorskip("optuna")
from biomarker_modeling.precision_v7d1 import fit_residual,hard_weights,fit_engine,optimize_mix,hard_key,residual_key,HARD_STRENGTHS,RESIDUAL_STRENGTHS
from biomarker_modeling.external_research import split_grouped
from biomarker_modeling.experts_v7c import group_folds

def test_sparse_residual_filter():
    rng=np.random.default_rng(42)
    n=180
    a=np.column_stack([rng.normal(size=n),np.full(n,np.nan),np.ones(n),np.r_[2.,np.full(n-1,np.nan)],np.full(n,np.inf)])
    predict,keep=fit_residual(a,rng.normal(size=n))
    assert keep.tolist()==[True,False,False,False,False]
    assert np.isfinite(predict(a[:5])).all()
    b=a[:5].copy();b[:,1:]=123.
    assert np.allclose(predict(a[:5]),predict(b))
    with pytest.raises(ValueError,match="schema"):predict(a[:5,:2])

def test_strength_grid_and_simplex():
    y=np.tile([0,1],60);p=np.where(y==1,.8,.2);p[:2]=1-p[:2]
    for strength in HARD_STRENGTHS:
        w=hard_weights(y,p,strength)
        assert np.isclose(w[y==0].mean(),1) and np.isclose(w[y==1].mean(),1)
        assert np.all(w>0)
    assert np.allclose(hard_weights(y,p,0),1)
    with pytest.raises(ValueError):hard_weights(y,p,-1)
    folds=group_folds(y,np.arange(len(y)),False)
    a,b,s=optimize_mix(np.column_stack([p,np.full(len(y),.5)]),y,np.ones(len(y)),folds,4)
    assert np.all(b>=0) and np.isclose(a.sum(),1) and np.isclose(b.sum(),1)
    assert s["chosen_stable_utility"]>=s["convex_stable_utility"]

def test_nested_grid_direct_pairs_and_overlap():
    rng=np.random.default_rng(42);n=900
    frame=pd.DataFrame({"group":np.repeat(np.arange(n//2),2),"label":rng.binomial(1,.3,n),
        "age_lower":rng.normal(55,10,n),"number_inpatient":rng.poisson(1,n),"number_emergency":rng.poisson(1,n),
        "constant":np.ones(n),"absent":np.full(n,np.nan)})
    *parts,test=split_grouped(frame)
    score,settings=fit_engine(parts,("age_lower","number_inpatient","number_emergency","constant","absent"),"readmission",False,extended=False,trials=4)
    r=score(test,30)
    assert r["n"]==len(test)
    assert settings["champion"] in r["models"]
    assert all(hard_key(k) in r["models"] for k in HARD_STRENGTHS)
    assert all(residual_key(k) in r["models"] for k in RESIDUAL_STRENGTHS)
    assert set(r["direct_intervals"])=={"hard_control","residual_refinement","v7d_bayesian"}
    assert "hard_mining" in r["direct_intervals"]["hard_control"]
    assert settings["residual_retained_features"]<settings["n_features_refinement"]+2
    with pytest.raises(ValueError,match="overlap"):score(parts[0],30)
