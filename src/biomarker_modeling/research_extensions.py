"""Separate exploratory endpoint and additional-model comparisons.

No clinical outputs. No hosted inference, pretrained weight downloads, or exports.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .nhanes import TABLES,SCHEMAS,fetch_xpt,prepare,metrics
from .nhanes_expanded import load_expanded,SCHEMA
from .nhanes_advanced import factory,fit_calibrator,apply_calibrator,thresholds,classification,subgroup_report
from .nhanes_v3 import partitions,conformal_quantile,conformal_summary

TARGETS={
    "hypertension_history":("BPQ","BPQ020"),
    "weak_failing_kidneys_history":("KIQ_U","KIQ022"),
    "coronary_heart_disease_history":("MCQ","MCQ160c"),
    "liver_condition_history":("MCQ","MCQ160l"),
}
FEATURES=SCHEMAS["lab_with_hba1c"]
LOW_HGB_FEATURES=tuple(x for x in FEATURES if x not in (
    "hemoglobin","mcv","rbc","neutrophils","lymphocytes","platelets",
    "mentzer_index","neutrophil_lymphocyte_ratio","platelet_lymphocyte_ratio"))


def case_insensitive_xpt(year,component,cache,field):
    # CDC SAS exports use upper/lowercase variations for MCQ items.
    try:
        return fetch_xpt(year,component,cache,{field:"label"})
    except ValueError as exc:
        if "Missing documented columns" not in str(exc):raise
        return fetch_xpt(year,component,cache,{field.upper():"label"})


def load_target(year,cache,target):
    frames,sources={},[]
    for component in TABLES:
        if component=="DIQ":continue
        frames[component],src=fetch_xpt(year,component,cache);sources.append(src)
    component,field=TARGETS[target]
    frames["DIQ"],src=case_insensitive_xpt(year,component,cache,field)
    sources.append(src)
    frame,flow=prepare(frames)
    return frame,sources


def low_hgb_proxy(frame):
    # A measured proxy, not an anemia diagnosis. Restrict to recorded adult males;
    # avoid pregnancy-specific cutoffs and exclude the entire CBC predictor block.
    f=frame.loc[frame.sex_code.eq(0)&frame.hemoglobin.notna()].copy()
    f["label"]=f.hemoglobin.lt(13).astype(int)
    return f


class TabNetAdapter:
    def __init__(self,epochs=15):
        self.epochs=epochs

    def fit(self,x,y):
        import torch
        from pytorch_tabnet.tab_model import TabNetClassifier
        torch.set_num_threads(1)
        self.imputer=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)
        self.scaler=StandardScaler()
        x=self.scaler.fit_transform(self.imputer.fit_transform(x)).astype(np.float32)
        self.model=TabNetClassifier(n_d=8,n_a=8,n_steps=3,seed=42,verbose=0,device_name="cpu")
        self.model.fit(x,y,max_epochs=self.epochs,patience=0,batch_size=128,
                       virtual_batch_size=32,num_workers=0,drop_last=False)
        return self

    def predict_proba(self,x):
        return self.model.predict_proba(self.scaler.transform(self.imputer.transform(x)).astype(np.float32))


def ebm():
    from interpret.glassbox import ExplainableBoostingClassifier
    return ExplainableBoostingClassifier(interactions=3,outer_bags=4,max_rounds=400,
            learning_rate=.04,n_jobs=1,random_state=42)


def local_tabpfn(path,accepted):
    """Optional user-provided licensed checkpoint only; no automatic download."""
    if not accepted or not Path(path).is_file():
        raise ValueError("Local checkpoint and explicit license acceptance required")
    from tabpfn import TabPFNClassifier
    return TabPFNClassifier(model_path=Path(path),device="cpu",n_estimators=2)


def compare(dev,tests,names,builders):
    if any(set(dev.SEQN)&set(t.SEQN) for t in tests.values()):
        raise ValueError("Participant overlap")
    # Rare endpoints: fail explicitly rather than publish unstable or undefined estimates.
    if any(min(f.label.value_counts().reindex([0,1],fill_value=0))<40 for f in (dev,*tests.values())):
        return {"status":"insufficient_class_counts"}
    train,cal,th,conf=partitions(dev)
    x=lambda f:f[list(names)].to_numpy(float)
    result={"status":"evaluated","features":list(names),"partitions":[len(p) for p in (train,cal,th,conf)],"tests":{}}
    frozen={}
    for key,builder in builders.items():
        model=builder();model.fit(x(train),train.label.to_numpy())
        raw=lambda f:model.predict_proba(x(f))[:,1]
        calibrator=fit_calibrator(raw(cal),cal.label.to_numpy(),cal.weight.to_numpy())
        cut=thresholds(th.label.to_numpy(),apply_calibrator(calibrator,raw(th)),th.weight.to_numpy())["balanced"]
        q=conformal_quantile(conf.label.to_numpy(),apply_calibrator(calibrator,raw(conf)))
        frozen[key]=(model,calibrator,cut,q)
    for cycle,frame in tests.items():
        y=frame.label.to_numpy();w=frame.weight.to_numpy();records={}
        for key,(model,c,cut,q) in frozen.items():
            p=apply_calibrator(c,model.predict_proba(x(frame))[:,1])
            records[key]={"probability_weighted":metrics(y,p,w),
                          "classification_weighted":classification(y,p,cut,w),
                          "classification_unweighted":classification(y,p,cut),
                          "conformal":conformal_summary(y,p,q),
                          "subgroups":subgroup_report(frame,p,cut)}
        result["tests"][cycle]={"n":len(frame),"positive":int(y.sum()),"models":records}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=Path("data/nhanes"))
    parser.add_argument("--output",type=Path,default=Path("artifacts/nhanes-extensions/report.json"))
    parser.add_argument("--tabpfn-model",type=Path)
    parser.add_argument("--accept-tabpfn-license",action="store_true")
    args=parser.parse_args()
    args.cache.mkdir(parents=True,exist_ok=True)
    builders={"logistic":lambda:factory("logistic_regression",0),
              "catboost":lambda:factory("catboost",1)}
    extra={**builders,"ebm":ebm,"tabnet":TabNetAdapter}
    if args.tabpfn_model is not None:
        if not args.accept_tabpfn_license:raise ValueError("Review checkpoint license first")
        extra["tabpfn_local"]=lambda:local_tabpfn(args.tabpfn_model,True)
    report={"scope":"cross_sectional_exploratory_research_only","results":{},"sources":[],
            "limitations":["No clinical diagnosis, risk prediction or clinical use.",
                "Prior-diagnosis questionnaire labels are not independent diagnostic gold standards.",
                "2013–2014 earlier holdout; 2021–2023 exploratory reuse; no prospective validation.",
                "Conformal coverage conditional on exchangeability; empirical coverage only.",
                "Low hemoglobin proxy is conditional on diabetes-eligible adult recorded males; not anemia diagnosis."]}
    years=(2015,2013,2021)
    def run(name,frames,features,models,holdouts=(2013,2021)):
        tests={str(y):frames[y] for y in holdouts}
        item=compare(frames[2015],tests,features,models)
        report["results"][name]=item
        print(json.dumps({"experiment":name,"status":item["status"],"tests":{
            cycle:{"n":r["n"],"models":{k:v["probability_weighted"] for k,v in r["models"].items()}}
            for cycle,r in item.get("tests",{}).items()}},allow_nan=False),flush=True)
    with threadpool_limits(limits=1):
        full={}
        for year in years:
            frame,_,src=load_expanded(year,args.cache)
            full[year]=frame;report["sources"]+=src
        run("diabetes_additional_models",full,SCHEMA["expanded"],extra)
        family={}
        for year in (2015,2013):
            a,src=case_insensitive_xpt(year,"MCQ",args.cache,"MCQ300c")
            a=a.rename(columns={"label":"family_code"})
            b=full[year].merge(a,on="SEQN",how="left",validate="one_to_one")
            b["family_diabetes"]=b.family_code.map({1:1.,2:0.})
            family[year]=b;report["sources"].append(src)
        run("family_history_baseline",family,SCHEMA["expanded"],builders,(2013,))
        run("family_history_added",family,SCHEMA["expanded"]+("family_diabetes",),builders,(2013,))
        for target in TARGETS:
            frames={}
            for year in years:
                frames[year],src=load_target(year,args.cache,target)
                report["sources"]+=src
            run(target,frames,FEATURES,builders)
        run("low_hemoglobin_proxy_males",{y:low_hgb_proxy(f) for y,f in full.items()},
            LOW_HGB_FEATURES,builders)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
