"""Exploratory speaker-mean duration probe and source-only linear projection (E40/E46/E47).
Not a causal reliance test, not full layer coverage, not trained-detector surgery.
"""
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression
from scipy.stats import spearmanr
from v11.core import HERE,OUT,CONFIG,read_json,write_csv
from v11.training.nested import SETTINGS
from v11.statistics.metrics import threshold,metrics
def transform_direction(train,test,duration):
    scaler=StandardScaler(); a=scaler.fit_transform(train); b=scaler.transform(test)
    ridge=Ridge(alpha=10.0).fit(a,duration)
    direction=ridge.coef_.reshape(-1).copy()
    length=np.linalg.norm(direction)
    if length==0: raise ValueError("Zero duration direction")
    direction/=length
    pa=a-(a@direction)[:,None]*direction; pb=b-(b@direction)[:,None]*direction
    return a,b,pa,pb,ridge,direction
def fold(X,duration,y,train,test):
    if set(train)&set(test): raise ValueError("Probe leakage")
    a,b,pa,pb,ridge,direction=transform_direction(X.loc[train],X.loc[test],duration.loc[train])
    post=Ridge(alpha=10.0).fit(pa,duration.loc[train])
    model=lambda z:LogisticRegression(C=1,class_weight="balanced",solver="liblinear",max_iter=2000).fit(z,y.loc[train])
    return dict(duration_pre=ridge.predict(b),duration_post=post.predict(pb),probability_pre=model(a).predict_proba(b)[:,1],probability_post=model(pa).predict_proba(pb)[:,1])
def run():
    x=pd.read_csv(OUT/"private/wavlm_speaker_mean.csv").set_index("speaker")
    d=pd.read_csv(OUT/"private/recordings.csv",low_memory=False)
    duration=d.groupby("speaker").raw_duration.mean(); y=d.groupby("speaker").label.first()
    splits=read_json(HERE/"splits/partitions.json"); scores=[]; summaries=[]
    for layer in ["L1","L2","L3","L4","all"]:
        X=x if layer=="all" else x.filter(regex=f"^{layer}_")
        for setting,(source,target) in SETTINGS.items():
            for seed in CONFIG["seeds"]:
                p=splits[source][str(seed)]
                folds=p["outer"] if source==target else [dict(train=[s for s in y.index if s.startswith(source+":")],test=[s for s in y.index if s.startswith(target+":")],inner=p["deployment_inner"])]
                for f in folds:
                    inner=[]
                    for i in f["inner"]:
                        z=fold(X,duration,y,i["train"],i["validation"])
                        inner.append(pd.DataFrame(dict(speaker=i["validation"],pre=z["probability_pre"],post=z["probability_post"])))
                    v=pd.concat(inner).set_index("speaker"); tp=threshold(y.loc[v.index],v.pre); tq=threshold(y.loc[v.index],v.post)
                    z=fold(X,duration,y,f["train"],f["test"])
                    for idx,s in enumerate(f["test"]):
                        scores.append(dict(layer=layer,setting=setting,seed=seed,speaker=s,label=int(y[s]),duration=duration[s],threshold_pre=tp,threshold_post=tq,**{k:value[idx] for k,value in z.items()}))
                g=pd.DataFrame(scores); g=g[(g.layer==layer)&(g.setting==setting)&(g.seed==seed)]
                if g.speaker.duplicated().any(): raise ValueError("Duplicate probe test speaker")
                for stage in ["pre","post"]:
                    q=g["duration_"+stage]; row=dict(layer=layer,setting=setting,seed=seed,stage=stage,n_speakers=len(g),duration_mae=float(abs(q-g.duration).mean()),duration_rmse=float(np.sqrt(((q-g.duration)**2).mean())),duration_spearman=float(spearmanr(q,g.duration).statistic),**{k:v for k,v in metrics(g.label,g["probability_"+stage],g["threshold_"+stage]).items() if k!="n_speakers"})
                    summaries.append(row)
            print(layer,setting,flush=True)
    write_csv(OUT/"private/projection_predictions.csv",pd.DataFrame(scores))
    write_csv(OUT/"statistics/duration_projection.csv",pd.DataFrame(summaries))
if __name__=="__main__": run()
