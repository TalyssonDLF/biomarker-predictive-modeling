import numpy as np
import pytest

pd = pytest.importorskip("pandas")
from biomarker_modeling.nhanes import TABLES, LABS, SCHEMAS, prepare, evaluate, source_url


def frames(n=200, start=0):
    rng = np.random.default_rng(start+42)
    ids = np.arange(start,start+n)
    out = {}
    for table, mapping in TABLES.items():
        data = {"SEQN":ids}
        for name in mapping.values():
            data[name] = rng.uniform(1,5,n)
        out[table] = pd.DataFrame(data)
    out["DEMO"]["age"] = rng.integers(20,80,n)
    out["DEMO"]["sex_code"] = rng.choice([1,2],n)
    out["DIQ"]["label"] = rng.choice([1,2],n,p=[.25,.75])
    out["GHB"]["hba1c"] = rng.uniform(4,8,n)
    return out


def test_cohort_and_exclusions():
    tables=frames()
    tables["DIQ"].loc[0,"label"]=3
    tables["DEMO"].loc[1,"age"]=19
    tables["DEMO"].loc[2,"weight"]=0
    cohort, flow=prepare(tables)
    assert flow["included"]==197
    assert set(cohort.label)=={0,1}
    assert set(cohort.SEQN).isdisjoint({0,1,2})
    assert not any(x in features for features in SCHEMAS.values()
                   for x in ("label","weight","SEQN","stratum","psu"))
    assert "hba1c" not in SCHEMAS["lab_without_hba1c"]


def test_evaluation_and_overlap():
    a,_=prepare(frames())
    b,_=prepare(frames(start=1000))
    report=evaluate(a,b)
    assert report["train"]["n"]+report["calibration"]["n"]==len(a)
    assert report["test"]["n"]==len(b)
    assert len(report["models"])==6
    with pytest.raises(ValueError,match="overlap"):
        evaluate(a,a)


def test_official_url():
    assert source_url(2017,"DIQ").endswith("/2017/DataFiles/DIQ_J.xpt")
