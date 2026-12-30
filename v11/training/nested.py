"""Fixed-C speaker logistic model. Fit scaler and threshold solely on source train."""
import numpy as np,pandas as pd,time
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from v11.core import CONFIG,OUT,write_csv,write_json,sha256,canonical_hash,read_json
from v11.splits.protocol import validate_inner
from v11.statistics.metrics import threshold,metrics
SETTINGS={"E01":("TORGO","TORGO"),"E02":("TORGO","UA-Speech"),"E03":("UA-Speech","UA-Speech"),"E04":("UA-Speech","TORGO")}
def fit(X,y,train):
    if len(set(train))!=len(train): raise ValueError("Duplicate train speakers")
    model=make_pipeline(StandardScaler(),LogisticRegression(C=CONFIG["logistic_C"],class_weight="balanced",max_iter=2000,solver="liblinear",random_state=42))
    model.fit(X.loc[train],y.loc[train])
    return model
def fit_fold(X,y,train,test,inner,seed,fold,setting,lock_path=None):
    if set(train)&set(test): raise ValueError("Train/test speaker overlap")
    validate_inner(inner,train)
    inner_pred=[]
    for i in inner:
        m=fit(X,y,i["train"]); v=i["validation"]
        inner_pred.extend(zip(v,m.predict_proba(X.loc[v])[:,1]))
    v,p=zip(*inner_pred); t=threshold(y.loc[list(v)],p,CONFIG["minimum_inner_sensitivity"])
    m=fit(X,y,train)
    lock=dict(seed=seed,fold=fold,setting=setting,train=sorted(train),test=sorted(test),threshold=t,inner=[dict(speaker=s,probability=float(q)) for s,q in inner_pred],scaler_mean=m[0].mean_.tolist(),scaler_scale=m[0].scale_.tolist(),coef=m[1].coef_.tolist(),intercept=m[1].intercept_.tolist())
    # Persist source-only model/threshold lock before target feature scoring.
    if lock_path is not None: write_json(lock_path,lock)
    # No target outcomes used till final scoring.
    probs=m.predict_proba(X.loc[test])[:,1]
    return pd.DataFrame(dict(seed=seed,fold=fold,speaker=test,label=y.loc[test].to_numpy(),probability=probs,threshold=t)),lock
def run(X,y,splits,model,setting):
    source,target=SETTINGS[setting]
    if X.isna().any().any() or not np.isfinite(X.to_numpy()).all() or set(X.index)!=set(y.index): raise ValueError("Invalid speaker features")
    key=canonical_hash({"code":sha256(__file__),"metrics":sha256(__file__.replace("training/nested.py","statistics/metrics.py")),"config":CONFIG,"splits":splits,"features":X.to_json(orient="split",double_precision=15),"source_labels":y[y.index.str.startswith(source+":")].to_dict(),"evaluation_labels":y.to_dict()})
    dest=OUT/"private/runs"/model/setting/key
    results=[]
    start=time.monotonic()
    for seed in CONFIG["seeds"]:
        s=splits[source][str(seed)]
        if source==target: folds=s["outer"]
        else: folds=[{"train":sorted(k for k in y.index if k.startswith(source+":")),"test":sorted(k for k in y.index if k.startswith(target+":")),"inner":s["deployment_inner"]}]
        for n,f in enumerate(folds):
            p=dest/f"{seed}_{n}.csv"; l=dest/f"{seed}_{n}.json"
            if p.exists() and l.exists():
                a=read_json(l)
                if a["prediction_sha256"]!=sha256(p): raise ValueError("Invalid resumed prediction")
                pred=pd.read_csv(p)
            else:
                pred,a=fit_fold(X,y,f["train"],f["test"],f["inner"],seed,n,setting,l)
                write_csv(p,pred); a["prediction_sha256"]=sha256(p); write_json(l,a)
            if set(pred.speaker)!=set(f["test"]) or pred.speaker.duplicated().any(): raise ValueError("Invalid fold predictions")
            results.append(pred)
    d=pd.concat(results,ignore_index=True)
    expected=set(k for k in y.index if k.startswith(target+":"))
    for _,g in d.groupby("seed"):
        if set(g.speaker)!=expected or g.speaker.duplicated().any(): raise ValueError("Invalid seed coverage")
    if len(d)!=len(expected)*len(CONFIG["seeds"]): raise ValueError("Incomplete predictions")
    summary=pd.DataFrame([dict(model=model,setting=setting,seed=seed,**metrics(g.label,g.probability,g.threshold)) for seed,g in d.groupby("seed")])
    write_csv(dest/"predictions.csv",d)
    write_csv(OUT/"metrics"/model/f"{setting}.csv",summary)
    write_json(OUT/"metrics"/model/f"{setting}.json",dict(run_key=key,seconds=time.monotonic()-start,predictions=str((dest/"predictions.csv").relative_to(OUT)),prediction_sha256=sha256(dest/"predictions.csv"),n_speakers=len(expected),validated=True))
    return d,summary
