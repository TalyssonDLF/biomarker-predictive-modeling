import numpy as np
import pytest
pd=pytest.importorskip("pandas")
pytest.importorskip("optuna")
from biomarker_modeling.nhanes_v4b import source_component,fasting_sources,routing,stress_mask,experiment,FULL_SCHEMAS,FAST_SCHEMAS
from biomarker_modeling.nhanes import source_url


def test_historical_mapping():
    assert source_component(2003,"CBC")=="L25"
    assert source_url(2003,"L10AM").endswith("L10AM_C.xpt")
    assert fasting_sources(2003)==("L10AM","L10AM","L13AM")
    assert fasting_sources(2009)==("GLU","GLU","TRIGLY")
    assert fasting_sources(2015)==("GLU","INS","TRIGLY")
    assert all("sedentary_minutes" not in x for x in FAST_SCHEMAS.values())


def test_routing_and_stress():
    f=pd.DataFrame({"hba1c":[6.,np.nan,6.,np.nan],"fasting_glucose":[100.,100.,np.nan,np.nan],"tyg":[1.,2.,3.,4.]})
    assert routing(f,True).tolist()==["fasting_expanded","fasting_without_hba1c","expanded","expanded_without_hba1c"]
    assert routing(f,False).tolist()==["expanded","expanded_without_hba1c","expanded","expanded_without_hba1c"]
    g=stress_mask(f,"glycemic")
    assert g[["hba1c","fasting_glucose","tyg"]].isna().all().all()
    assert f.hba1c.notna().sum()==2


def fake(year,n=250):
    r=np.random.default_rng(year)
    names=set(x for v in FAST_SCHEMAS.values() for x in v)
    f=pd.DataFrame({k:r.uniform(1,10,n) for k in names})
    f["SEQN"]=np.arange(n)+year*1000;f["age"]=r.integers(20,80,n)
    f["sex_code"]=r.integers(0,2,n);f["label"]=r.binomial(1,.3,n)
    f["weight"]=r.uniform(1,3,n);f["stratum"]=np.arange(n)%6;f["psu"]=(np.arange(n)//6)%2+1
    f.loc[::4,"hba1c"]=np.nan;f.loc[::5,"fasting_glucose"]=np.nan
    return f


def test_end_to_end():
    c={year:fake(year) for year in (2007,2015,2003)}
    r=experiment(c,False,development=(2007,2015),holdout=(2003,),trials=0,repetitions=30,extended=False)
    out=r["tests"]["2003"]
    assert out["n"]==250
    assert sum(out["route_counts"].values())==250
    assert "availability_router" in out["models"]
    assert out["router_missingness_stress"]["hba1c"]["route_counts"]=={"expanded_without_hba1c":250}
