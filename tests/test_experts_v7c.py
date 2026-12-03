import numpy as np
import pytest
pd=pytest.importorskip("pandas")
pytest.importorskip("optuna")
from biomarker_modeling.experts_v7c import schema_map,routes,fit_mapping,fit_engine
from biomarker_modeling.feature_v7b import stable_select
from biomarker_modeling.external_research import split_grouped

def test_routes_and_block_exclusion():
    names=("age","hba1c","fasting_glucose","fasting_insulin","triglycerides","homa_ir","tyg","tyg_bmi","tg_hdl")
    f=pd.DataFrame({"hba1c":[6,np.nan,6,np.nan],"fasting_glucose":[100,100,np.nan,np.nan]})
    assert routes(f,"diabetes_fasting").tolist()==["all","no_a1c","no_fasting","neither"]
    s=schema_map(names,"diabetes_fasting")
    assert s["neither"]==("age",)
    assert "homa_ir" not in s["no_fasting"] and "hba1c" not in s["no_a1c"]

def test_calibrators_finite():
    y=np.tile([0,1],50);p=np.linspace(.01,.99,len(y))
    for k in ("sigmoid","isotonic","beta"):
        out=fit_mapping(k,p,y,np.ones(len(y)))(np.array([0.,.1,.5,.9,1.]))
        assert np.isfinite(out).all() and np.all((out>=0)&(out<=1))

def test_two_group_selection():
    rng=np.random.default_rng(42);y=np.tile([0,1],60)
    x=np.column_stack([y+rng.normal(0,.1,len(y)),rng.normal(size=(len(y),4)),np.full(len(y),np.nan)])
    a,s=stable_select(x,y,np.repeat([1,2],60))
    assert len(a)>0 and 5 not in a

def test_nested_engine_and_overlap():
    rng=np.random.default_rng(42);n=900
    f=pd.DataFrame({"group":np.repeat(np.arange(n//2),2),"label":rng.binomial(1,.3,n),
       "age_lower":rng.normal(55,10,n),"number_inpatient":rng.poisson(1,n),"number_emergency":rng.poisson(1,n)})
    *parts,test=split_grouped(f)
    names=("age_lower","number_inpatient","number_emergency")
    score,settings=fit_engine(parts,names,"readmission",False,extended=False)
    assert len(settings["all"]["nested_outer"])==3
    assert set(score(test,30)["models"])=={"fixed_ensemble","nested_all"}
    with pytest.raises(ValueError,match="overlap"):score(parts[0],30)
