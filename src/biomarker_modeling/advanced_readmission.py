"""Prespecified discharge-known UCI features; same grouped test, exploratory reuse."""
import argparse,io,json,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .external_research import UCI,UCI_BASE,UCI_EXTRA,download,prepare_uci,split_grouped,evaluate
from .nhanes_v4c import TabMAdapter

MEDS=("metformin","repaglinide","nateglinide","chlorpropamide","glimepiride","acetohexamide","glipizide","glyburide","tolbutamide","pioglitazone","rosiglitazone","acarbose","miglitol","troglitazone","tolazamide","examide","citoglipton","insulin","glyburide-metformin","glipizide-metformin","glimepiride-pioglitazone","metformin-rosiglitazone","metformin-pioglitazone")
SPECIALTIES=("InternalMedicine","Family/GeneralPractice","Cardiology","Surgery-General","Emergency/Trauma","Orthopedics","Nephrology","Endocrinology","Pulmonology","Oncology")
CHAPTERS=("diabetes","circulatory","respiratory","digestive","genitourinary","injury","neoplasm","endocrine_other","infection","mental","musculoskeletal","other","missing")


def chapter(value):
    if pd.isna(value) or str(value).strip() in ("","?"):return "missing"
    try:k=int(float(value))
    except (ValueError,TypeError):return "other"
    if k==250:return "diabetes"
    if 390<=k<=459 or k==785:return "circulatory"
    if 460<=k<=519 or k==786:return "respiratory"
    if 520<=k<=579 or k==787:return "digestive"
    if 580<=k<=629 or k==788:return "genitourinary"
    if 800<=k<=999:return "injury"
    if 140<=k<=239:return "neoplasm"
    if 240<=k<=279:return "endocrine_other"
    if 1<=k<=139:return "infection"
    if 290<=k<=319:return "mental"
    if 710<=k<=739:return "musculoskeletal"
    return "other"


def augment(raw):
    # Preserve the original eligibility and row ordering without using ID as predictor.
    base=prepare_uci(raw)
    eligible=raw.age.astype(str).str.extract(r"^\[(\d+)-")[0].pipe(pd.to_numeric,errors="coerce").ge(20)&raw.patient_nbr.notna()&raw.readmitted.isin(["<30",">30","NO"])&~raw.discharge_disposition_id.isin([11,13,14,19,20,21])
    a=raw.loc[eligible].reset_index(drop=True)
    if len(a)!=len(base) or not np.array_equal(a.patient_nbr,base.group):raise ValueError("Alignment failure")
    required={*MEDS,"diag_1","diag_2","diag_3","medical_specialty","admission_type_id","admission_source_id","change","diabetesMed"}
    if not required.issubset(a.columns):raise ValueError("Missing documented UCI predictors")
    out={};diag=a[["diag_1","diag_2","diag_3"]].apply(lambda col:col.map(chapter))
    for ch in CHAPTERS:
        out["primary_"+ch]=diag.diag_1.eq(ch).astype(float)
        out["any_"+ch]=diag.eq(ch).any(axis=1).astype(float)
    for med in MEDS:
        for status in ("Steady","Up","Down"):
            out["med_"+med+"_"+status]=a[med].eq(status).astype(float)
    out["active_med_count"]=a[list(MEDS)].isin(["Steady","Up","Down"]).sum(axis=1)
    out["changed_med_count"]=a[list(MEDS)].isin(["Up","Down"]).sum(axis=1)
    out["diabetes_med"]=a.diabetesMed.map({"Yes":1.,"No":0.})
    out["med_change"]=a.change.map({"Ch":1.,"No":0.})
    for col,ids in (("admission_type_id",range(1,9)),("admission_source_id",range(1,27))):
        for k in ids:out[col+"_"+str(k)]=a[col].eq(k).astype(float)
    for name in SPECIALTIES:out["specialty_"+name]=a.medical_specialty.eq(name).astype(float)
    out["specialty_other"]=(a.medical_specialty.notna()&~a.medical_specialty.isin(SPECIALTIES)).astype(float)
    out["specialty_missing"]=a.medical_specialty.isna().astype(float)
    out["prior_total_visits"]=base[list(UCI_BASE[2:])].sum(axis=1)
    out["medications_per_day"]=base.num_medications/base.time_in_hospital.clip(lower=1)
    out["diabetes_circulatory"]=out["any_diabetes"]*out["any_circulatory"]
    out["diabetes_renal"]=out["any_diabetes"]*out["any_genitourinary"]
    return pd.concat([base,pd.DataFrame(out)],axis=1),UCI_BASE+UCI_EXTRA+tuple(out)


def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=Path("data/external"))
    p.add_argument("--output",type=Path,default=Path("artifacts/readmission-v5b/report.json"))
    p.add_argument("--bootstrap",type=int,default=200);p.add_argument("--tabm",action="store_true")
    a=p.parse_args();a.cache.mkdir(parents=True,exist_ok=True)
    raw,src=download(UCI,a.cache,"uci-diabetes.zip")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=[x for x in z.namelist() if Path(x).name=="diabetic_data.csv"]
        if len(names)!=1 or z.getinfo(names[0]).file_size>40_000_000:raise ValueError("Invalid archive")
        frame=pd.read_csv(z.open(names[0]),keep_default_na=False,na_values=["?"])
    f,names=augment(frame);*parts,test=split_grouped(f)
    with threadpool_limits(limits=1):
        reports={"baseline":evaluate(parts,test,UCI_BASE+UCI_EXTRA,bootstrap=a.bootstrap),
          "advanced":evaluate(parts,test,names,bootstrap=a.bootstrap,additional_builders={"tabm":TabMAdapter} if a.tabm else None)}
    report={"scope":"exploratory reuse of patient-grouped UCI test","sources":[src],"eligible_encounters":len(f),"eligible_patients":int(f.group.nunique()),"experiments":reports,
          "limitations":["Discharge-time prediction only; ICD-9 chapter proxies, not validated comorbidity scores.",
             "No patient identifiers as predictors; no hospital/time external split.",
             "Missing specialty retained; medication statuses are recorded, not adherence.",
             "No clinical validation; intervals conditional on fitted models."]}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    for k,r in reports.items():
        print(json.dumps({"schema":k,"n_test":r["n_test"],"models":{m:{**v["probability"],**v["classification"]["balanced"]} for m,v in r["models"].items()}},allow_nan=False),flush=True)

if __name__=="__main__":main()
