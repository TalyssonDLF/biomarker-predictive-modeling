import numpy as np
import pytest
pd=pytest.importorskip("pandas")
pytest.importorskip("optuna")
from biomarker_modeling.external_research import summarize_icu,split_grouped,evaluate,prepare_uci,UCI_BASE,UCI_EXTRA,FoldSafeEstimator


def test_landmark_and_no_outcome_features():
    frame=pd.DataFrame([("00:00","RecordID",1),("00:00","Age",50),("01:00","Glucose",90),
        ("03:00","Glucose",110),("25:00","Glucose",400),("49:00","Glucose",500),
        ("01:00","Glucose",-1),("00:00","In-hospital_death",1)],columns=["Time","Parameter","Value"])
    a=summarize_icu(frame,24);b=summarize_icu(frame,48)
    assert a["Glucose_last"]==110 and a["Glucose_slope_per_hour"]==10
    assert b["Glucose_last"]==400 and b["Glucose_count"]==3
    assert "In-hospital_death" not in a


def test_readmission_eligibility():
    f=pd.DataFrame({k:[1,2,3] for k in (*UCI_BASE[2:],*UCI_EXTRA[:-2])})
    f["encounter_id"]=[1,2,3];f["patient_nbr"]=[1,1,2];f["readmitted"]=["<30","NO",">30"]
    f["age"]=["[40-50)"]*3;f["gender"]=["Female"]*3;f["discharge_disposition_id"]=[1,1,11]
    f["A1Cresult"]=["None","Norm",">8"];f["max_glu_serum"]=["None","Norm",">300"]
    out=prepare_uci(f)
    assert out.label.tolist()==[1,0] and out.group.nunique()==1
    assert out.a1c_category.tolist()==[0.,1.]
    assert "encounter_id" not in out


def test_group_split_and_evaluation():
    rng=np.random.default_rng(42)
    f=pd.DataFrame({"group":np.repeat(np.arange(200),2),"label":rng.binomial(1,.3,400),"x":rng.normal(size=400)})
    *parts,test=split_grouped(f)
    assert sum(map(len,parts))+len(test)==400
    result=evaluate(parts,test,("x",),extended=False)
    assert "weighted_stacking" in result["models"]
    with pytest.raises(ValueError,match="leakage"):
        evaluate(parts,parts[0],("x",),extended=False)


def test_fold_safe_empty_and_constant_columns():
    from sklearn.ensemble import HistGradientBoostingClassifier
    x=np.column_stack([np.arange(80,dtype=float),np.full(80,np.nan),np.ones(80)])
    y=np.arange(80)%2
    model=FoldSafeEstimator(HistGradientBoostingClassifier(max_iter=5)).fit(x,y)
    assert model.keep_.tolist()==[True,False,False]
    test=x[:5].copy()
    test[:,1]=1000 # a test-only measurement must not change the fitted feature mask
    assert np.allclose(model.predict_proba(test),model.predict_proba(x[:5]))
    with pytest.raises(ValueError,match="No varying"):
        FoldSafeEstimator(HistGradientBoostingClassifier()).fit(x[:,1:],y)


def test_grouped_evaluation_with_sparse_columns():
    rng=np.random.default_rng(42)
    f=pd.DataFrame({"group":np.repeat(np.arange(200),2),"label":rng.binomial(1,.3,400),"x":rng.normal(size=400),"empty":np.nan,"constant":1.})
    *parts,test=split_grouped(f)
    result=evaluate(parts,test,("x","empty","constant"),extended=False)
    assert result["final_fit_features"]["hist_gradient_boosting"]==["x"]
    assert result["final_fit_features"]["logistic_regression"]==["x"]
