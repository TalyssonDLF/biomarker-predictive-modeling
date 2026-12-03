import numpy as np
import pytest
pd=pytest.importorskip("pandas")
pytest.importorskip("optuna")
from biomarker_modeling.feature_v7b import engineer,stable_select,fit_engine
from biomarker_modeling.external_research import split_grouped

def test_features_whitelist_and_safe_ratio():
    f=pd.DataFrame({"age":[40.,50.],"hba1c":[5.,7.],"fasting_glucose":[100.,150.],
        "hdl_cholesterol":[0.,50.],"total_cholesterol":[200.,180.],"label":[0,1],"SEQN":[100,200]})
    names=("age","hba1c","fasting_glucose","hdl_cholesterol","total_cholesterol")
    z=engineer(f,names,"diabetes_fasting")
    assert np.isnan(z.chol_hdl.iloc[0]) and z.chol_hdl.iloc[1]==3.6
    assert np.isclose(z.glycemic_discordance.iloc[0],100-(28.7*5-46.7))
    assert not {"label","SEQN"}&set(z)
    assert engineer(f.assign(label=1),names,"diabetes_fasting").equals(z)

def test_selection_deterministic():
    rng=np.random.default_rng(42);y=np.tile([0,1],120)
    x=np.column_stack([y+rng.normal(0,.01,len(y)),rng.normal(size=(len(y),5)),np.full(len(y),np.nan)])
    g=np.arange(len(y))
    a,s=stable_select(x,y,g,.5);b,t=stable_select(x,y,g,.5)
    assert np.array_equal(a,b) and np.array_equal(s,t)
    assert 0 in a and 6 not in a

def test_matched_engine_and_test_overlap():
    rng=np.random.default_rng(42);n=600
    f=pd.DataFrame({"group":np.repeat(np.arange(n//2),2),"label":rng.binomial(1,.3,n),
         "age":rng.normal(50,10,n),"hba1c":rng.normal(6,1,n),"bmi":rng.normal(25,4,n)})
    *parts,test=split_grouped(f)
    score,settings=fit_engine(parts,("age","hba1c","bmi"),"diabetes_full",extended=False)
    r=score(test,30)
    assert set(r["models"])=={"fixed_ensemble","engineered_ensemble","selected_ensemble","adaptive_ensemble","regularized_stack"}
    assert settings["feature_counts"]["engineered"]>3
    assert r["n"]==len(test)
    for m in r["models"].values():
        assert 0<=m["risk_coverage"]["0.5"]["coverage"]<=1
    with pytest.raises(ValueError,match="overlap"):score(parts[0],30)

def test_masked_reconstruction():
    pytest.importorskip("torch")
    from biomarker_modeling.masked_features import MaskedFeatureClassifier
    rng=np.random.default_rng(42);x=rng.normal(size=(100,8));x[::3,2]=np.nan;y=(x[:,0]>0).astype(int)
    m=MaskedFeatureClassifier(epochs=2).fit(x,y)
    p=m.predict_proba(x[:5]);assert p.shape==(5,2) and np.isfinite(p).all() and np.allclose(p.sum(1),1)
