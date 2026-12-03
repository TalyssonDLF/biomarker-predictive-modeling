import numpy as np
import pytest
pd=pytest.importorskip("pandas")
pytest.importorskip("optuna")
from biomarker_modeling.accuracy_v7 import operational_thresholds,paired_group,fit_optimized
from biomarker_modeling.external_research import split_grouped
from biomarker_modeling.nhanes_advanced import classification

def test_thresholds_and_paired():
    y=np.tile([0,1],50);p=np.where(y,.9,.1)
    cuts=operational_thresholds(y,p,np.ones(len(y)))
    assert classification(y,p,cuts["f2"])["f1"]==1
    r=paired_group(y,np.arange(len(y)),{"fixed_ensemble":p,"same":p},{"fixed_ensemble":.5,"same":.5},30)
    assert r["same"]["roc_auc"]==[0.,0.]

def test_freeze_and_overlap():
    rng=np.random.default_rng(42)
    f=pd.DataFrame({"group":np.repeat(np.arange(250),2),"label":rng.binomial(1,.3,500),"x":rng.normal(size=500)})
    *parts,test=split_grouped(f)
    score,settings=fit_optimized(parts,("x",),trials=0,extended=False)
    assert settings["champion"]=="fixed_ensemble"
    assert score(test,30)["n"]==len(test)
    with pytest.raises(ValueError,match="overlap"):score(parts[0],30)
