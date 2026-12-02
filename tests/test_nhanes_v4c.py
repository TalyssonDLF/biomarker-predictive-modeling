import numpy as np
import pytest
pd=pytest.importorskip("pandas")
pytest.importorskip("optuna")
from biomarker_modeling.nhanes_v4c import convex_weights,route_predict,routed_score,TabMAdapter
from biomarker_modeling.foundation_models import local_foundation


def test_convex_weights():
    y=np.array([0,1]*40)
    p=np.column_stack([np.where(y,.9,.1),np.full(len(y),.5)])
    w=convex_weights(p,y,np.ones(len(y)))
    assert np.isclose(w.sum(),1) and np.all(w>=0) and w[0]>w[1]


def test_foundation_gate():
    for name in ("tabicl","tabpfn"):
        with pytest.raises(ValueError,match="checkpoint"):
            local_foundation(name,"nonexistent",False)


def test_tabm():
    pytest.importorskip("tabm")
    x=np.random.default_rng(42).normal(size=(96,5));y=(x[:,0]>0).astype(int)
    p=TabMAdapter(epochs=1).fit(x[:80],y[:80]).predict_proba(x[80:])
    assert p.shape==(16,2) and np.isfinite(p).all()
    assert np.allclose(p.sum(1),1)


def test_route_uses_separate_thresholds():
    class Cal:
        def predict_proba(self,x):
            p=1/(1+np.exp(-x[:,0]))
            return np.column_stack([1-p,p])
    f=pd.DataFrame({"hba1c":[6.,np.nan],"age":[40,50],"sex_code":[0,1],"label":[1,0],"weight":[1.,1.]})
    def make(cut):
        return (lambda x:{"weighted_stacking":np.full(len(x),.6)},
                {"weighted_stacking":(Cal(),{"balanced":cut},.3)}, {})
    fit={"expanded":make(.5),"expanded_without_hba1c":make(.7)}
    p,c,q,r=route_predict(fit,f,False)
    assert c.tolist()==[.5,.7] and np.allclose(p,.6)
    out=routed_score(f,p,c,q,r)
    assert out["classification"]["accuracy"]==1.
