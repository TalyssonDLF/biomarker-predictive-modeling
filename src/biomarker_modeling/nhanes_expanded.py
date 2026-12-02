"""Version 3 exploratory feature cohorts, with independent historical holdout.

Public-use survey research only. No individual prediction export.
"""
import numpy as np
from .nhanes import load_cycle, fetch_xpt, SCHEMAS, LABS

EXTRA = ("bmi","waist","height","systolic","diastolic","urine_albumin",
         "urine_creatinine","ever_smoked","current_smoker","sedentary_minutes",
         "waist_height","sii","fib4","egfr","uacr","pulse_pressure")
FAST = ("fasting_glucose","fasting_insulin","triglycerides","homa_ir","tyg","tyg_bmi","tg_hdl")
SCHEMA = {
    "original": SCHEMAS["lab_with_hba1c"],
    "expanded": SCHEMAS["lab_with_hba1c"]+EXTRA,
    "expanded_without_hba1c": SCHEMAS["lab_without_hba1c"]+EXTRA,
    "fasting_original": SCHEMAS["lab_with_hba1c"],
    "fasting_expanded": SCHEMAS["lab_with_hba1c"]+EXTRA+FAST,
    "fasting_without_hba1c": SCHEMAS["lab_without_hba1c"]+EXTRA+FAST,
}


def positive(x):
    return x.where(np.isfinite(x)&x.gt(0))


def derived(frame):
    f=frame.copy()
    for c in ("bmi","waist","height","systolic","diastolic","urine_albumin","urine_creatinine"):
        f[c]=positive(f[c])
    f["waist_height"]=f.waist/f.height
    f["sii"]=f.platelets*f.neutrophils/positive(f.lymphocytes)
    f["fib4"]=f.age*f.ast/(positive(f.platelets)*np.sqrt(positive(f.alt)))
    # 2021 CKD-EPI creatinine equation, adult, race-free. Not a diagnosis.
    female=f.sex_code.eq(1)
    k=np.where(female,.7,.9); a=np.where(female,-.241,-.302)
    ratio=positive(f.creatinine)/k
    f["egfr"]=142*np.minimum(ratio,1)**a*np.maximum(ratio,1)**-1.200*.9938**f.age*np.where(female,1.012,1)
    f["uacr"]=100*f.urine_albumin/positive(f.urine_creatinine)
    f["pulse_pressure"]=(f.systolic-f.diastolic).where(f.systolic.ge(f.diastolic))
    if "fasting_glucose" in f:
        for c in ("fasting_glucose","fasting_insulin","triglycerides"):
            f[c]=positive(f[c])
        f["homa_ir"]=f.fasting_glucose*f.fasting_insulin/405
        f["tyg"]=np.log(f.triglycerides*f.fasting_glucose/2)
        f["tyg_bmi"]=f.tyg*f.bmi
        f["tg_hdl"]=f.triglycerides/positive(f.hdl_cholesterol)
    cols=[c for c in EXTRA+FAST if c in f]
    f[cols]=f[cols].replace([np.inf,-np.inf],np.nan)
    return f


def triglyceride_field(year):
    # CDC TRIGLY_L changed from LBXTR to LBXTLG with a new assay.
    return "LBXTLG" if year==2021 else "LBXTR"


def load_expanded(year,cache):
    frame,flow,sources=load_cycle(year,cache)
    def merge(component,mapping):
        nonlocal frame
        extra,src=fetch_xpt(year,component,cache,mapping)
        frame=frame.merge(extra,on="SEQN",how="left",validate="one_to_one")
        sources.append(src)
    merge("BMX",{"BMXBMI":"bmi","BMXWAIST":"waist","BMXHT":"height"})
    bp="BPXO" if year==2021 else "BPX"
    sy="BPXOSY" if year==2021 else "BPXSY"
    di="BPXODI" if year==2021 else "BPXDI"
    merge(bp,{**{sy+str(i):"sys"+str(i) for i in range(1,4)},
              **{di+str(i):"dia"+str(i) for i in range(1,4)}})
    frame["systolic"]=frame[["sys1","sys2","sys3"]].where(lambda x:x.gt(0)).mean(axis=1)
    frame["diastolic"]=frame[["dia1","dia2","dia3"]].where(lambda x:x.gt(0)).mean(axis=1)
    merge("ALB_CR",{"URXUMA":"urine_albumin","URXUCR":"urine_creatinine"})
    merge("SMQ",{"SMQ020":"ever_code","SMQ040":"current_code"})
    frame["ever_smoked"]=frame.ever_code.map({1:1.,2:0.})
    frame["current_smoker"]=frame.current_code.map({1:1.,2:1.,3:0.})
    frame.loc[frame.ever_code.eq(2),"current_smoker"]=0.
    merge("PAQ",{"PAD680":"sedentary_minutes"})
    frame["sedentary_minutes"]=frame.sedentary_minutes.where(frame.sedentary_minutes.between(0,1440))
    # Family history not harmonized: dropped in 2021–23. Never use diagnosis-conditioned questions.
    full=derived(frame)
    merge("GLU",{"LBXGLU":"fasting_glucose","WTSAF2YR":"fast_weight"})
    merge("INS",{"LBXIN":"fasting_insulin"})
    merge("TRIGLY",{triglyceride_field(year):"triglycerides"})
    fasting=frame.loc[frame.fast_weight.gt(0)].copy()
    fasting["weight"]=fasting.fast_weight
    fasting=derived(fasting)
    if fasting.label.nunique()!=2:
        raise ValueError("Fasting cohort requires both classes")
    return full,fasting,sources
