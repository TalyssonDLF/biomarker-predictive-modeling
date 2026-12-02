import numpy as np
import pytest
pd=pytest.importorskip("pandas")
from biomarker_modeling.nhanes_advanced import classification, thresholds, replicate_weights, split_development, evaluate
from biomarker_modeling.nhanes import LABS, DERIVED, source_url


def fake(n=240,start=0):
    rng=np.random.default_rng(start+42)
    frame=pd.DataFrame({name:rng.uniform(1,10,n) for name in LABS+DERIVED})
    frame["age"]=rng.integers(20,80,n)
    frame["sex_code"]=rng.integers(0,2,n)
    frame["label"]=rng.binomial(1,.3,n)
    frame["weight"]=rng.uniform(1,3,n)
    frame["SEQN"]=np.arange(start,start+n)
    frame["stratum"]=np.arange(n)%6
    frame["psu"]=(np.arange(n)//6)%2+1
    return frame


def test_threshold_and_metrics():
    y=np.array([0,0,1,1]);p=np.array([.1,.4,.6,.9]);w=np.ones(4)
    cut=thresholds(y,p,w)["balanced"]
    result=classification(y,p,cut)
    assert result["accuracy"]==result["sensitivity"]==result["specificity"]==1
    assert result["confusion"]=={"tn":2,"fp":0,"fn":0,"tp":2}


def test_partition_and_replicate_weights():
    data=fake()
    a,b,c=split_development(data)
    assert len(a)+len(b)+len(c)==len(data)
    assert not (set(a.SEQN)&set(b.SEQN) or set(b.SEQN)&set(c.SEQN))
    reps=list(replicate_weights(data,5))
    assert len(reps)==5 and all((w>=0).all() for w in reps)
    assert source_url(2021,"CBC").endswith("/2021/DataFiles/CBC_L.xpt")


def test_end_to_end_small():
    result=evaluate(fake(),{"test":fake(start=1000)},extended=False,repetitions=30)
    assert len(result["test"]["models"])==11
    assert result["test"]["uncertainty"]["status"]=="exploratory_approximation"
    for m in result["test"]["models"].values():
        assert 0<=m["classification"]["balanced"]["weighted_descriptive"]["accuracy"]<=1
        assert set(m["thresholds"])=={"balanced","fixed_0_5","sensitivity_90"}
    with pytest.raises(ValueError,match="overlap"):
        evaluate(fake(),{"test":fake()},extended=False,repetitions=30)
