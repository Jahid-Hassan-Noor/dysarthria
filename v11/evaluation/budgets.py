"""Source-locked common WavLM mean classifier on label-blind 1/5/10/20/50 budgets."""
import hashlib,numpy as np,pandas as pd
from v11.core import HERE,OUT,CONFIG,read_json,write_csv
from v11.data.manifest import cache_dir
from v11.training.nested import SETTINGS,fit_fold
from v11.statistics.metrics import metrics
BUDGETS=[1,5,10,20,50]
def main():
    full=pd.read_csv(OUT/"private/wavlm_speaker_mean.csv").set_index("speaker")
    y=pd.read_csv(OUT/"private/recordings.csv",low_memory=False).groupby("speaker").label.first(); splits=read_json(HERE/"splits/partitions.json")
    selections={}; rows=[]; results=[]
    for corpus in ["TORGO","UA-Speech"]:
        p=cache_dir(corpus); m=pd.read_csv(p/"usable_metadata.csv"); e=np.load(p/"speech_embeddings.npy",mmap_mode="r")
        for seed in CONFIG["seeds"]:
            for speaker,idx in m.groupby("physical_speaker_id").indices.items():
                rank=lambda i:hashlib.sha256(f"v11-budget:{seed}:{m.source_id.iloc[i]}".encode()).hexdigest()
                ids=sorted(idx,key=rank)[:max(BUDGETS)]
                if len(ids)!=max(BUDGETS): raise ValueError("Insufficient recordings")
                a=e[ids].reshape(len(ids),-1)
                for budget in BUDGETS:
                    selections[(corpus+":"+speaker,seed,budget)]=a[:budget].mean(axis=0,dtype=np.float64)
                    rows.extend(dict(speaker=corpus+":"+speaker,seed=seed,budget=budget,source_id=m.source_id.iloc[i]) for i in ids[:budget])
    for setting,(source,target) in SETTINGS.items():
        for seed in CONFIG["seeds"]:
            p=splits[source][str(seed)]
            folds=p["outer"] if source==target else [dict(train=[s for s in y.index if s.startswith(source+":")],test=[s for s in y.index if s.startswith(target+":")],inner=p["deployment_inner"])]
            for budget in BUDGETS:
                preds=[]
                for i,f in enumerate(folds):
                    # Only held-out feature vectors replaced; source scaler, model and inner threshold use complete source recordings.
                    X=full.copy()
                    for speaker in f["test"]: X.loc[speaker]=selections[(speaker,seed,budget)]
                    pred,_=fit_fold(X,y,f["train"],f["test"],f["inner"],seed,i,setting)
                    preds.append(pred)
                g=pd.concat(preds)
                results.append(dict(model="M01_mean_common",setting=setting,seed=seed,budget=budget,**metrics(g.label,g.probability,g.threshold)))
    write_csv(OUT/"private/recording_budget_selection.csv",pd.DataFrame(rows))
    write_csv(OUT/"statistics/recording_budget.csv",pd.DataFrame(results))
if __name__=="__main__": main()
