import numpy as np
import pytest
pd=pytest.importorskip("pandas")
pytest.importorskip("optuna")
from biomarker_modeling.external_research import group_bootstrap
from biomarker_modeling.advanced_readmission import chapter,augment,MEDS
from biomarker_modeling.external_research import UCI_BASE,UCI_EXTRA


def test_bootstrap_and_diagnoses():
    y=np.tile([0,1],50);p=np.where(y,.8,.2)
    r=group_bootstrap(y,np.repeat(np.arange(50),2),{"a":p},{"a":.5},30)
    assert r["models"]["a"]["roc_auc"]==[1.,1.]
    assert chapter("250.83")=="diabetes" and chapter("414")=="circulatory" and chapter("V45")=="other"


def test_advanced_readmission():
    f=pd.DataFrame({k:[1,2] for k in (*UCI_BASE[2:],*UCI_EXTRA[:-2])})
    f["encounter_id"]=[1,2];f["patient_nbr"]=[1,2];f["readmitted"]=["<30","NO"]
    f["age"]=["[40-50)"]*2;f["gender"]=["Female"]*2;f["discharge_disposition_id"]=[1,1]
    f["A1Cresult"]=["None","Norm"];f["max_glu_serum"]=["None","Norm"]
    for k in MEDS:f[k]=["No","Steady"]
    for k in ("diag_1","diag_2","diag_3"):f[k]=["250.1","414"]
    f["medical_specialty"]=["Cardiology",None];f["admission_type_id"]=[1,2];f["admission_source_id"]=[1,2]
    f["change"]=["No","Ch"];f["diabetesMed"]=["No","Yes"]
    x,names=augment(f)
    assert x.any_diabetes.tolist()==[1.,0.] and x.active_med_count.tolist()==[0,len(MEDS)]
    assert not {"group","label","patient_nbr","encounter_id","readmitted","discharge_disposition_id"}&set(names)


def test_temporal_landmark_and_architectures():
    torch=pytest.importorskip("torch")
    from biomarker_modeling.temporal_icu import encode_record,SequenceScaler,TemporalNet
    from biomarker_modeling.external_research import SERIES
    f=pd.DataFrame([("00:00","RecordID",1),("01:00","Glucose",90),("03:00","Glucose",110),("25:00","Glucose",999)],columns=["Time","Parameter","Value"])
    _,x=encode_record(f,24);g=SERIES.index("Glucose")
    assert x[0,g]==90 and x[2,g]==110 and np.nanmax(x[:,g])==110
    a=SequenceScaler().fit(x[None]).transform(x[None])
    assert a.shape==(1,24,len(SERIES),3) and np.isfinite(a).all()
    for name in ("lstm","grud","tcn","tft_style"):
        out=TemporalNet(name,len(SERIES))(torch.tensor(a))
        assert out.shape==(1,) and torch.isfinite(out).all()


def test_linked_mortality_layout():
    pytest.importorskip("lifelines")
    from biomarker_modeling.linked_mortality import parse_lmf
    def line(seq,elig,event,months):
        chars=list(" "*48);chars[:6]=f"{seq:06d}";chars[14]=str(elig);chars[15]=str(event);chars[45:48]=f"{months:03d}"
        return "".join(chars)
    f=parse_lmf(("\n".join([line(1,1,1,20),line(2,1,0,80),line(3,2,0,80)])+"\n").encode())
    assert f.SEQN.tolist()==[1,2] and f.months.tolist()==[20,80]
