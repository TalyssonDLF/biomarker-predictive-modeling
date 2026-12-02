"""Multicycle expanded-feature and availability-specialist research experiment.

Cross-sectional prior-diagnosis research only. No individual output or model export.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import optuna
from threadpoolctl import threadpool_limits

from .nhanes import TABLES, SCHEMAS, fetch_xpt, prepare, load_cycle, metrics
from .nhanes_expanded import EXTRA, FAST, derived, triglyceride_field
from .nhanes_multicycle import DEVELOPMENT, check_cohorts, split_cycles, fit_arm, equal_cycle_weights
from .nhanes_advanced import fit_calibrator, apply_calibrator, thresholds, classification, subgroup_report, uncertainty
from .nhanes_v3 import conformal_quantile, conformal_summary

# 2003–04 is new to this repository. Earlier v4a holdouts are now exploratory.
HOLDOUT=(2003,2005,2011)
EXTRA_COMMON=tuple(x for x in EXTRA if x!="sedentary_minutes")
CORE=SCHEMAS["lab_with_hba1c"]
NO_A1C=SCHEMAS["lab_without_hba1c"]
FULL_SCHEMAS={"original":CORE,"expanded":CORE+EXTRA_COMMON,
              "expanded_without_hba1c":NO_A1C+EXTRA_COMMON}
FAST_SCHEMAS={**FULL_SCHEMAS,
              "fasting_expanded":CORE+EXTRA_COMMON+FAST,
              "fasting_without_hba1c":NO_A1C+EXTRA_COMMON+FAST}
FROZEN_MODEL="stacking"


def source_component(year,component):
    if year==2003:
        return {"CBC":"L25","BIOPRO":"L40","TCHOL":"L13","HDL":"L13",
                "GHB":"L10","ALB_CR":"L16","GLU":"L10AM","TRIGLY":"L13AM"}.get(component,component)
    return component


def fasting_sources(year):
    # 2003–12 glucose and insulin share the fasting reference-assay file.
    glu=source_component(year,"GLU")
    return glu, glu if year<=2011 else "INS", source_component(year,"TRIGLY")


def load_core(year,cache):
    if year!=2003:
        return load_cycle(year,cache)
    frames={};sources=[]
    for component,mapping in TABLES.items():
        mapping=dict(mapping)
        if component=="HDL":
            mapping={"LBXHDD":"hdl_cholesterol"}
        frames[component],src=fetch_xpt(year,source_component(year,component),cache,mapping)
        sources.append(src)
    frame,flow=prepare(frames)
    return frame,flow,sources


def load_harmonized(year,cache):
    frame,flow,sources=load_core(year,cache)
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
    merge(source_component(year,"ALB_CR"),{"URXUMA":"urine_albumin","URXUCR":"urine_creatinine"})
    merge("SMQ",{"SMQ020":"ever_code","SMQ040":"current_code"})
    frame["ever_smoked"]=frame.ever_code.map({1:1.,2:0.})
    frame["current_smoker"]=frame.current_code.map({1:1.,2:1.,3:0.})
    frame.loc[frame.ever_code.eq(2),"current_smoker"]=0.
    # Sitting-time questionnaire is not harmonized across all older cycles.
    full=derived(frame)
    glu,ins,tg=fasting_sources(year)
    mapping={"LBXGLU":"fasting_glucose","WTSAF2YR":"fast_weight"}
    if glu==ins:
        mapping["LBXIN"]="fasting_insulin"
    merge(glu,mapping)
    if glu!=ins:
        merge(ins,{"LBXIN":"fasting_insulin"})
    merge(tg,{triglyceride_field(year):"triglycerides"})
    fast=frame.loc[frame.fast_weight.gt(0)].copy()
    fast["weight"]=fast.fast_weight
    fast=derived(fast)
    if fast.label.nunique()!=2:
        raise ValueError("Fasting cohort has insufficient classes")
    return full,fast,sources


def routing(frame,fasting):
    """Route on observed glycemic values only, never on label or diagnosis."""
    a=frame.hba1c.notna().to_numpy()
    if not fasting:
        return np.where(a,"expanded","expanded_without_hba1c")
    g=frame.fasting_glucose.notna().to_numpy()
    return np.select([g&a,g&~a,a],["fasting_expanded","fasting_without_hba1c","expanded"],
                     default="expanded_without_hba1c")


def raw_routed(fitted,frame,fasting):
    paths=routing(frame,fasting)
    p=np.full(len(frame),np.nan)
    for key in np.unique(paths):
        mask=paths==key
        p[mask]=fitted[key][0](frame.loc[mask])[FROZEN_MODEL]
    if not np.isfinite(p).all():
        raise ValueError("Invalid routed predictions")
    return p,paths


def freeze_route(fitted,parts,fasting):
    _,cal,th,conf=parts
    a,_=raw_routed(fitted,cal,fasting)
    b,_=raw_routed(fitted,th,fasting)
    c,_=raw_routed(fitted,conf,fasting)
    calibrator=fit_calibrator(a,cal.label.to_numpy(),equal_cycle_weights(cal))
    cut=thresholds(th.label.to_numpy(),apply_calibrator(calibrator,b),equal_cycle_weights(th))
    q=conformal_quantile(conf.label.to_numpy(),apply_calibrator(calibrator,c))
    return calibrator,cut,q


def describe(frame,p,cut,q):
    y=frame.label.to_numpy();w=frame.weight.to_numpy()
    return {"weighted_descriptive":metrics(y,p,w),"unweighted":metrics(y,p),
            "classification":{k:{"weighted":classification(y,p,t,w),
                                 "unweighted":classification(y,p,t)} for k,t in cut.items()},
            "conformal":conformal_summary(y,p,q),
            "subgroups":subgroup_report(frame,p,cut["balanced"])}


def stress_mask(frame,block):
    out=frame.copy()
    fields={"hba1c":("hba1c",),
            "fasting":("fasting_glucose","fasting_insulin","triglycerides","homa_ir","tyg","tyg_bmi","tg_hdl"),
            "glycemic":("hba1c","fasting_glucose","fasting_insulin","triglycerides","homa_ir","tyg","tyg_bmi","tg_hdl")}
    for k in fields[block]:
        if k in out:out[k]=np.nan
    return out


def experiment(cohorts,fasting,development=DEVELOPMENT,holdout=HOLDOUT,trials=30,repetitions=200,extended=True):
    check_cohorts(cohorts)
    if set(development)&set(holdout):
        raise ValueError("Overlapping development/test cycles")
    schemas=FAST_SCHEMAS if fasting else FULL_SCHEMAS
    parts=split_cycles({year:cohorts[year] for year in development})
    fitted={};settings={}
    for schema,names in schemas.items():
        # Keep all fixed-schema comparisons matched. Intensify one separate tuned model.
        budget=trials if schema==("fasting_expanded" if fasting else "expanded") else 0
        fitted[schema]=fit_arm(parts,names,extended=extended,trials=budget)
        settings[schema]={"features":list(names),**fitted[schema][2]}
    route=freeze_route(fitted,parts,fasting)
    report={"cohort_sizes":{str(y):len(f) for y,f in cohorts.items()},"settings":settings,"tests":{}}
    for year in holdout:
        test=cohorts[year];y=test.label.to_numpy();w=test.weight.to_numpy()
        models={};predictions={};cuts={}
        for schema,(predict,frozen,_) in fitted.items():
            raw=predict(test)
            for model,(cal,cut,q) in frozen.items():
                key=schema+":"+model
                p=apply_calibrator(cal,raw[model])
                predictions[key]=p;cuts[key]=cut["balanced"]
                models[key]=describe(test,p,cut,q)
        raw,paths=raw_routed(fitted,test,fasting)
        p=apply_calibrator(route[0],raw)
        models["availability_router"]=describe(test,p,route[1],route[2])
        predictions["availability_router"]=p;cuts["availability_router"]=route[1]["balanced"]
        stress={}
        for block in (("hba1c","fasting","glycemic") if fasting else ("hba1c",)):
            masked=stress_mask(test,block)
            pred,chosen=raw_routed(fitted,masked,fasting)
            p=apply_calibrator(route[0],pred)
            stress[block]={"weighted_descriptive":metrics(y,p,w),
                           "classification_balanced":classification(y,p,route[1]["balanced"],w),
                           "route_counts":{str(k):int(v) for k,v in zip(*np.unique(chosen,return_counts=True))}}
        baseline="original:stacking"
        keys=[baseline,"expanded:stacking","availability_router"]
        if fasting:keys+=["fasting_expanded:stacking","fasting_without_hba1c:stacking"]
        intervals=uncertainty(test,{k:predictions[k] for k in keys},
                              {k:cuts[k] for k in keys},baseline,repetitions)
        report["tests"][str(year)]={"n":len(test),"models":models,
             "route_counts":{str(k):int(v) for k,v in zip(*np.unique(paths,return_counts=True))},
             "router_missingness_stress":stress,"paired_bootstrap_selected":intervals}
        print(json.dumps({"cohort":"fasting" if fasting else "full","year":year,"n":len(test),
             "fit_n":len(parts[0]),"development_n":sum(map(len,parts)),
             "models":{k:{**v["weighted_descriptive"],**{m:z for m,z in v["classification"]["balanced"]["weighted"].items() if m!="confusion"}}
                       for k,v in models.items()},
             "route_counts":report["tests"][str(year)]["route_counts"],
             "router_missingness_stress":stress,
             "interval_status":intervals["status"]},allow_nan=False),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=Path("data/nhanes"))
    parser.add_argument("--output",type=Path,default=Path("artifacts/nhanes-v4b/report.json"))
    parser.add_argument("--trials",type=int,default=30)
    parser.add_argument("--bootstrap",type=int,default=200)
    args=parser.parse_args()
    if not 0<=args.trials<=150 or not 30<=args.bootstrap<=1000:
        raise ValueError("Invalid budget")
    args.cache.mkdir(parents=True,exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    full={};fast={};sources=[]
    for year in sorted(DEVELOPMENT+HOLDOUT):
        a,b,src=load_harmonized(year,args.cache)
        full[year]=a;fast[year]=b;sources+=src
        print(json.dumps({"cycle":year,"full_n":len(a),"fasting_n":len(b)}),flush=True)
    with threadpool_limits(limits=1):
        report={"full":experiment(full,False,trials=args.trials,repetitions=args.bootstrap),
                "fasting":experiment(fast,True,trials=args.trials,repetitions=args.bootstrap)}
    report.update({"scope":"cross_sectional_public_survey_research_only","target":"DIQ010 prior self-reported professional diabetes diagnosis",
         "development_cycles":list(DEVELOPMENT),"historical_first_use":2003,"exploratory_reuse":[2005,2011],
         "sources":sources,"limitations":["Assay shifts and age top-coding not adjusted; sitting-time excluded.",
         "Positive fasting weights define a separate research cohort; not a clinical screening population.",
         "Fixed model and stacking comparisons matched within each cohort.",
         "Routing only uses observed exam availability; no clinical diagnosis.",
         "Approximate conditional PSU bootstrap, empirical conformal coverage; no clinical validation."]})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
