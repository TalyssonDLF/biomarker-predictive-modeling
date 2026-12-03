"""First-use PhysioNet 2019 A/B fixed-landmark shifted-label benchmark."""
import argparse,io,json,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .external_research import download,split_grouped,evaluate

BASE="https://physionet.org/files/challenge-2019/1.0.0/"
SERIES=("HR","O2Sat","Temp","SBP","MAP","DBP","Resp","EtCO2","BaseExcess","HCO3","FiO2","pH","PaCO2","SaO2","AST","BUN","Alkalinephos","Calcium","Chloride","Creatinine","Bilirubin_direct","Glucose","Lactate","Magnesium","Phosphate","Potassium","Bilirubin_total","TroponinI","Hct","Hgb","PTT","WBC","Fibrinogen","Platelets")
STATIC=("Age","Gender","Unit1","Unit2","HospAdmTime")
STATS=("last","min","max","mean","delta","count")
LANDMARK=12


def extract(frame,record_id,hour=LANDMARK):
    if not set(SERIES+STATIC+("SepsisLabel","ICULOS")).issubset(frame.columns):raise ValueError("Invalid sepsis schema")
    if len(frame)<hour:return None
    # Official labels are shifted six hours before onset; this is label status at hour 12,
    # not an incident-sepsis cohort or the official dynamic utility benchmark.
    past=frame.iloc[:hour]
    label=past.SepsisLabel.to_numpy()
    if not np.isin(label,[0,1]).all() or np.any(np.diff(label)<0):raise ValueError("Invalid label sequence")
    if not np.array_equal(past.ICULOS.to_numpy(),np.arange(1,hour+1)):raise ValueError("Unexpected hourly index")
    out={"group":record_id,"label":int(label[-1])}
    for k in STATIC:
        a=pd.to_numeric(past[k],errors="coerce").to_numpy(float);a=a[np.isfinite(a)]
        out[k]=float(a[-1]) if len(a) else np.nan
    for k in SERIES:
        a=pd.to_numeric(past[k],errors="coerce").to_numpy(float);a=a[np.isfinite(a)]
        values=(a[-1],a.min(),a.max(),a.mean(),a[-1]-a[0],len(a)) if len(a) else (np.nan,)*5+(0,)
        out.update({k+"_"+s:float(v) for s,v in zip(STATS,values)})
    return out


def load(which,cache):
    if which not in ("A","B"):raise ValueError("Invalid source")
    filename="training_set"+which+".zip"
    rows=[];ids=set();excluded=0
    def consume(key,data):
        nonlocal excluded
        if key in ids:raise ValueError("Duplicate subject")
        if len(data)>5_000_000:raise ValueError("Unexpected record size")
        ids.add(key);row=extract(pd.read_csv(io.BytesIO(data),sep="|"),key)
        if row is None:excluded+=1
        else:rows.append(row)
    folder=cache/("training_set"+which)
    if folder.is_dir():
        import hashlib
        digest=hashlib.sha256()
        for path in sorted(folder.rglob("*.psv")):
            data=path.read_bytes();digest.update(path.relative_to(folder).as_posix().encode()+b"\\0"+hashlib.sha256(data).digest())
            consume(path.stem,data)
        src={"url":"s3://physionet-open/challenge-2019/1.0.0/training/training_set"+which+"/","manifest_sha256":digest.hexdigest()}
    else:
        raw,src=download(BASE+filename,cache,filename,limit=80_000_000)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            for m in z.infolist():
                if m.is_dir() or not m.filename.endswith(".psv"):continue
                if m.file_size>5_000_000:raise ValueError("Unexpected record size")
                consume(Path(m.filename).stem,z.read(m))
    expected={"A":20336,"B":20000}[which]
    if len(ids)!=expected:raise ValueError(f"Unexpected source count {which}: {len(ids)}")
    return pd.DataFrame(rows),src,{"published_records":len(ids),"short_records_excluded":excluded,"eligible":len(rows)}


def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=Path("data/sepsis"))
    p.add_argument("--output",type=Path,default=Path("artifacts/sepsis/report.json"));a=p.parse_args();a.cache.mkdir(parents=True,exist_ok=True)
    dev,s,flow=load("A",a.cache);test,t,flow2=load("B",a.cache)
    parts=split_grouped(dev,external=True)
    with threadpool_limits(limits=1):
        results={k:evaluate(parts,test,names,bootstrap=200) for k,names in {
           "last":STATIC+tuple(k+"_last" for k in SERIES),
           "longitudinal":STATIC+tuple(k+"_"+s for k in SERIES for s in STATS)}.items()}
    report={"scope":"fixed 12h shifted-label classification, first project use A/B","sources":[s,t],"flow":{"A":flow,"B":flow2},"experiments":results,
       "limitations":["Not the official hourly utility challenge; label shifted 6h, may include existing sepsis.",
          "Records shorter than 12h excluded; no predictions before landmark.","No future measurements used; no patient identity linkage to other data.",
          "Separate source groups, not proof of clinical validity or six-hour incident forecast. No individual outputs."]}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    for k,v in results.items():print(json.dumps({"schema":k,"n_fit":v["n_fit"],"n_test":v["n_test"],"positive":v["test_positive"],"models":{m:{**r["probability"],**r["classification"]["balanced"]} for m,r in v["models"].items()}},allow_nan=False),flush=True)
if __name__=="__main__":main()
