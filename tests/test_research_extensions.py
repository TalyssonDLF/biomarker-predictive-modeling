import numpy as np
import pytest
pd=pytest.importorskip("pandas")
pytest.importorskip("optuna")
from biomarker_modeling.research_extensions import low_hgb_proxy,LOW_HGB_FEATURES,ebm,TabNetAdapter,local_tabpfn


def test_low_hgb_proxy():
    f=pd.DataFrame({"sex_code":[0,0,1,0],"hemoglobin":[12.,14.,10.,np.nan]})
    out=low_hgb_proxy(f)
    assert out.label.tolist()==[1,0]
    assert "hemoglobin" not in LOW_HGB_FEATURES


def test_local_checkpoint_gate():
    with pytest.raises(ValueError):
        local_tabpfn("nonexistent",False)


def test_ebm():
    pytest.importorskip("interpret")
    x=np.random.default_rng(42).normal(size=(100,5));y=(x[:,0]>0).astype(int)
    m=ebm().fit(x[:80],y[:80]);p=m.predict_proba(x[80:])
    assert p.shape==(20,2) and np.isfinite(p).all()


def test_tabnet():
    pytest.importorskip("pytorch_tabnet")
    x=np.random.default_rng(42).normal(size=(96,5));y=(x[:,0]>0).astype(int)
    p=TabNetAdapter(epochs=1).fit(x[:64],y[:64]).predict_proba(x[64:])
    assert p.shape==(32,2) and np.isfinite(p).all()
