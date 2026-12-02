"""Local-only foundation model adapter. Explicitly licensed checkpoints required."""
from pathlib import Path
import numpy as np
from sklearn.impute import SimpleImputer


def local_foundation(name,checkpoint,accepted):
    path=Path(checkpoint)
    if not accepted or not path.is_file():
        raise ValueError("Explicit license acknowledgement and a local checkpoint are required")
    if name=="tabicl":
        from tabicl import TabICLClassifier
        return TabICLClassifier(model_path=path,allow_auto_download=False,device="cpu",n_estimators=2)
    if name=="tabpfn":
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier(model_path=path,device="cpu",n_estimators=2)
    raise ValueError("Unknown foundation model")


def benchmark(name,checkpoint,accepted,train,test,features,max_context=5000):
    """Deterministic stratified context cap; test participants never enter context.
    Run in an offline environment with installed compatible dependencies and verified checkpoint.
    """
    from sklearn.model_selection import train_test_split
    from .nhanes import metrics
    if set(train.SEQN)&set(test.SEQN):raise ValueError("Participant overlap")
    if len(train)>max_context:
        train,_=train_test_split(train,train_size=max_context,random_state=42,stratify=train.label)
    imputer=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)
    x=imputer.fit_transform(train[list(features)])
    model=local_foundation(name,checkpoint,accepted)
    model.fit(x,train.label.to_numpy())
    p=model.predict_proba(imputer.transform(test[list(features)]))[:,1]
    return {"n_context":len(train),"n_test":len(test),"raw_weighted_descriptive":metrics(test.label,p,test.weight)}
