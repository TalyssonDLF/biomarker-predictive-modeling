"""Multi-cycle, independently labelled endpoint research. Aggregate metrics only."""
import argparse
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .nhanes import fetch_xpt, SCHEMAS, metrics
from .nhanes_multicycle import DEVELOPMENT, check_cohorts, split_cycles
from .nhanes_advanced import apply_calibrator, classification
from .nhanes_v4b import load_harmonized
from .nhanes_v4c import fit_expert, harmonize, error_audit
from .research_extensions import TARGETS,load_target,low_hgb_proxy,LOW_HGB_FEATURES

TEST=(2005,2011)
ADDITIONAL={"LBXSAL":"albumin","LBXSTB":"bilirubin","LBXSGTSI":"ggt",
            "LBXSAPSI":"alp","LBXSUA":"uric_acid"}
TARGET_FEATURES={
    "hypertension_history":("bmi","waist","systolic","diastolic","pulse_pressure","uric_acid"),
    "weak_failing_kidneys_history":("urine_albumin","urine_creatinine","uacr","egfr","albumin","uric_acid"),
    "coronary_heart_disease_history":("bmi","waist","systolic","diastolic","pulse_pressure","ever_smoked","current_smoker"),
    "liver_condition_history":("albumin","bilirubin","ggt","alp","fib4","bmi"),
    "low_hemoglobin_proxy_males":("albumin","bilirubin","uric_acid","bmi","egfr")
}


def endpoint_features(frame,year,cache):
    """Endpoint eligibility is independent of diabetes questionnaire responses."""
    sources=[]
    def merge(component,mapping):
        nonlocal frame
        extra,s=fetch_xpt(year,component,cache,mapping)
        frame=frame.merge(extra,on="SEQN",how="left",validate="one_to_one")
        sources.append(s)
    merge("BIOPRO",ADDITIONAL)
    merge("BMX",{"BMXBMI":"bmi","BMXWAIST":"waist"})
    merge("ALB_CR",{"URXUMA":"urine_albumin","URXUCR":"urine_creatinine"})
    merge("SMQ",{"SMQ020":"ever_code","SMQ040":"current_code"})
    frame["ever_smoked"]=frame.ever_code.map({1:1.,2:0.})
    frame["current_smoker"]=frame.current_code.map({1:1.,2:1.,3:0.})
    frame.loc[frame.ever_code.eq(2),"current_smoker"]=0.
    bp="BPXO" if year==2021 else "BPX"
    sy="BPXOSY" if year==2021 else "BPXSY"
    di="BPXODI" if year==2021 else "BPXDI"
    merge(bp,{**{sy+str(i):"sys"+str(i) for i in range(1,4)},
              **{di+str(i):"dia"+str(i) for i in range(1,4)}})
    for key,prefix in (("systolic","sys"),("diastolic","dia")):
        frame[key]=frame[[prefix+str(i) for i in range(1,4)]].where(lambda x:x.gt(0)).mean(axis=1)
    frame["pulse_pressure"]=(frame.systolic-frame.diastolic).where(lambda x:x.ge(0))
    if year==2005:frame["creatinine"]=(-.016+.978*frame.creatinine).where(lambda x:x.gt(0))
    frame["bun_creatinine_ratio"]=frame.bun/frame.creatinine.where(frame.creatinine.gt(0))
    female=frame.sex_code.eq(1);k=np.where(female,.7,.9);a=np.where(female,-.241,-.302)
    ratio=frame.creatinine.where(frame.creatinine.gt(0))/k
    frame["egfr"]=142*np.minimum(ratio,1)**a*np.maximum(ratio,1)**-1.2*.9938**frame.age*np.where(female,1.012,1)
    frame["uacr"]=100*frame.urine_albumin/frame.urine_creatinine.where(frame.urine_creatinine.gt(0))
    frame["fib4"]=frame.age*frame.ast/(frame.platelets.where(frame.platelets.gt(0))*np.sqrt(frame.alt.where(frame.alt.gt(0))))
    all_features=set(x for values in TARGET_FEATURES.values() for x in values)
    cols=list(all_features)
    frame[cols]=frame[cols].replace([np.inf,-np.inf],np.nan)
    return frame,sources


def run_endpoint(target,cache,extended=True):
    cohorts={};sources=[]
    for year in sorted(DEVELOPMENT+TEST):
        if target=="low_hemoglobin_proxy_males":
            frame,_,s=load_harmonized(year,cache)
            # Use core subset before merge to avoid overlapping column names.
            cols=["SEQN","label","weight","stratum","psu",*SCHEMAS["lab_with_hba1c"]]
            frame=low_hgb_proxy(frame[list(dict.fromkeys(cols))])
        else:
            frame,s=load_target(year,cache,target)
        frame,extra=endpoint_features(frame,year,cache)
        sources+=s+extra;cohorts[year]=frame
    if any(min(f.label.value_counts().reindex([0,1],fill_value=0))<40 for f in cohorts.values()):
        return {"status":"insufficient_class_counts","sources":sources}
    check_cohorts(cohorts)
    parts=split_cycles({y:cohorts[y] for y in DEVELOPMENT})
    core=LOW_HGB_FEATURES if target=="low_hemoglobin_proxy_males" else SCHEMAS["lab_with_hba1c"]
    schemas={"core":core,"specialized":tuple(dict.fromkeys(core+TARGET_FEATURES[target]))}
    result={"status":"evaluated","sources":sources,"development_n":sum(map(len,parts)),"schemas":{}}
    for name,features in schemas.items():
        predict,frozen,settings=fit_expert(parts,features,tabm=False,trials=0,extended=extended)
        out={"settings":settings,"tests":{}}
        for year in TEST:
            f=cohorts[year];raw=predict(f);records={}
            for model,(cal,cut,q) in frozen.items():
                p=apply_calibrator(cal,raw[model])
                records[model]={"weighted":metrics(f.label,p,f.weight),
                       "classification":classification(f.label,p,cut["balanced"],f.weight),
                       "error_audit":error_audit(f,p,np.full(len(f),cut["balanced"]),np.full(len(f),name))}
            out["tests"][str(year)]={"n":len(f),"models":records}
            print(json.dumps({"endpoint":target,"schema":name,"cycle":year,"n":len(f),
                 "models":{k:v["weighted"] for k,v in records.items()}},allow_nan=False),flush=True)
        result["schemas"][name]=out
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("data/nhanes"))
    p.add_argument("--output",type=Path,default=Path("artifacts/nhanes-v4c-endpoints/report.json"))
    p.add_argument("--target",choices=[*TARGETS,"low_hemoglobin_proxy_males"],required=True)
    a=p.parse_args();a.cache.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        report=run_endpoint(a.target,a.cache)
    report.update({"target":a.target,"scope":"cross_sectional_exploratory_only",
        "limitations":["Historical self-reported diagnoses, not diagnostic gold standards or future risk.",
        "Low-hemoglobin proxy restricted to eligible adult recorded males; CBC predictors removed.",
        "Historical cycles and prior inspected NHANES populations; not external clinical validation.",
        "No patient-level outputs or models exported."]})
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
