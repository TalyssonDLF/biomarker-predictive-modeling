import numpy as np
import pytest
pd=pytest.importorskip("pandas")
pytest.importorskip("optuna")
from biomarker_modeling.nhanes import LABS,DERIVED,source_url
from biomarker_modeling.nhanes_multicycle import check_cohorts,split_cycles,equal_cycle_weights,folds_for,evaluate,DEVELOPMENT,HOLDOUT


def fake(year,n=220):
    rng=np.random.default_rng(year)
    f=pd.DataFrame({k:rng.uniform(1,10,n) for k in LABS+DERIVED})
    f["SEQN"]=np.arange(n)+year*1000
    f["age"]=rng.integers(20,80,n);f["sex_code"]=rng.integers(0,2,n)
    f["label"]=rng.binomial(1,.3,n);f["weight"]=rng.uniform(1,3,n)
    f["stratum"]=np.arange(n)%6;f["psu"]=(np.arange(n)//6)%2+1
    return f


def test_cycles_and_grouped_folds():
    assert set(DEVELOPMENT).isdisjoint(HOLDOUT)
    assert source_url(2005,"CBC").endswith("CBC_D.xpt")
    assert source_url(2011,"CBC").endswith("CBC_G.xpt")
    a,b=fake(2007),fake(2015)
    train,*rest=split_cycles({2007:a,2015:b})
    assert len(train)+sum(map(len,rest))==len(a)+len(b)
    weights=equal_cycle_weights(train)
    assert np.isclose(weights[train.cycle.eq(2007)].sum(),weights[train.cycle.eq(2015)].sum())
    folds,kind=folds_for(train)
    assert kind=="cycle_grouped"
    for i,j in folds:
        assert not set(train.iloc[i].cycle)&set(train.iloc[j].cycle)
    with pytest.raises(ValueError,match="overlap"):
        check_cohorts({2007:a,2015:a})


def test_matched_experiment():
    cohorts={y:fake(y) for y in (2007,2015,2005)}
    r=evaluate(cohorts,development=(2007,2015),holdout=(2005,),extended=False,trials=0,repetitions=30)
    for s in r["schemas"].values():
        assert s["arms"]["pooled"]["development_n"]==440
        assert s["arms"]["single_cycle_2015"]["development_n"]==220
        assert s["tests"]["2005"]["n"]==220
        assert "stacking" in s["tests"]["2005"]["paired_point_deltas"]
