import numpy as np
import pytest
pd=pytest.importorskip("pandas")
pytest.importorskip("optuna")
from biomarker_modeling.nhanes_expanded import derived,EXTRA
from biomarker_modeling.nhanes_v3 import conformal_quantile,conformal_summary,partitions,evaluate
from biomarker_modeling.nhanes import LABS,DERIVED


def fake(n=300,start=0):
    r=np.random.default_rng(start+42)
    f=pd.DataFrame({k:r.uniform(1,10,n) for k in LABS+DERIVED+EXTRA})
    f["age"]=r.integers(20,80,n);f["sex_code"]=r.integers(0,2,n)
    f["label"]=r.binomial(1,.3,n);f["weight"]=r.uniform(1,3,n)
    f["SEQN"]=np.arange(start,start+n)
    f["fasting_glucose"]=100.;f["fasting_insulin"]=10.;f["triglycerides"]=120.
    return f


def test_derived():
    f=derived(fake())
    assert f.homa_ir.iloc[0]==pytest.approx(1000/405)
    assert f.tyg.iloc[0]==pytest.approx(np.log(6000))
    assert np.isfinite(f.egfr).all()
    g=fake();g.loc[0,"creatinine"]=0;g.loc[0,"lymphocytes"]=0
    g=derived(g)
    assert pd.isna(g.egfr.iloc[0]) and pd.isna(g.sii.iloc[0])


def test_conformal():
    y=np.array([0,1]*20);p=np.where(y==1,.8,.2)
    q=conformal_quantile(y,p)
    assert conformal_summary(y,p,q)["unweighted_coverage"]==1


def test_nested_stack():
    a,b=fake(),fake(start=1000)
    assert sum(map(len,partitions(a)))==len(a)
    result=evaluate(a,{"test":b},("age","hba1c","bmi"),trials=1,extended=False)
    assert "stacking" in result["tests"]["test"]["models"]
    assert result["tests"]["test"]["n"]==len(b)
    with pytest.raises(ValueError,match="overlap"):
        evaluate(a,{"test":a},("age","hba1c"),trials=1,extended=False)


def test_optional_neural():
    pytest.importorskip("torch")
    from biomarker_modeling.tabular_neural import TorchTabularClassifier
    x=np.random.default_rng(42).normal(size=(80,5));y=(x[:,0]>0).astype(int)
    for kind in ("ft","ae"):
        model=TorchTabularClassifier(kind,epochs=1).fit(x[:60],y[:60])
        p=model.predict_proba(x[60:])
        assert p.shape==(20,2) and np.isfinite(p).all()
        assert np.allclose(p.sum(axis=1),1)


def test_triglyceride_code_by_cycle():
    from biomarker_modeling.nhanes_expanded import triglyceride_field
    assert triglyceride_field(2013)==triglyceride_field(2015)=="LBXTR"
    assert triglyceride_field(2021)=="LBXTLG"
