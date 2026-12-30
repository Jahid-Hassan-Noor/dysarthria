"""Exploratory LOSO and diagnostic utterance-overlap split; never interchange units."""
import pandas as pd,numpy as np
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from v11.core import HERE,OUT,CONFIG,read_json,write_csv
from v11.baselines.features import features
from v11.splits.protocol import partition
from v11.training.nested import fit_fold
from v11.statistics.metrics import metrics
def main():
    d=pd.read_csv(OUT/"private/recordings_enriched.csv",low_memory=False); labels=d.groupby("speaker").label.first()
    f=features(d)
    f["M01_mean_common"]=pd.read_csv(OUT/"private/wavlm_speaker_mean.csv").set_index("speaker")
    rows=[]
    for model in ["M01_mean_common","M12","M13","M14"]:
        for corpus in ["TORGO","UA-Speech"]:
            ids=list(labels[labels.index.str.startswith(corpus+":")].index)
            for seed in CONFIG["seeds"]:
                g=[]
                for i,test in enumerate(ids):
                    tr=[s for s in ids if s!=test]
                    p,_=fit_fold(f[model],labels,tr,[test],partition(tr,labels.to_dict(),seed,3),seed,i,"LOSO")
                    g.append(p)
                result=pd.concat(g); rows.append(dict(model=model,corpus=corpus,seed=seed,**metrics(result.label,result.probability,result.threshold)))
    write_csv(OUT/"statistics/loso.csv",pd.DataFrame(rows))
    # E06 on same recording-level MFCC representation, evaluation at recording level.
    # Random arm intentionally shares physical speakers and is NOT a valid generalization result.
    diag=[]
    cols=[f"mfcc{i}_{s}" for i in range(13) for s in ["mean","std"]]
    for corpus,g in d.groupby("dataset"):
        X=g[cols].to_numpy(); y=g.label.to_numpy(); speaker=g.speaker.to_numpy()
        for seed in CONFIG["seeds"]:
            for mode,splitter in [("random_utterance_diagnostic",StratifiedKFold(5,shuffle=True,random_state=seed)),("speaker_disjoint",StratifiedGroupKFold(5,shuffle=True,random_state=seed))]:
                out=np.zeros(len(g)); overlapping=[]
                for tr,te in splitter.split(X,y,groups=speaker):
                    overlap=set(speaker[tr])&set(speaker[te]); overlapping.append(len(overlap))
                    if mode=="speaker_disjoint" and overlap: raise ValueError("Leakage")
                    model=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight="balanced",solver="liblinear",random_state=42))
                    model.fit(X[tr],y[tr]); out[te]=model.predict_proba(X[te])[:,1]
                # Only a fixed .5 diagnostic threshold, no clinical operating-point comparison.
                diag.append(dict(corpus=corpus,seed=seed,mode=mode,recordings=len(g),max_overlapping_speakers=max(overlapping),**{k:v for k,v in metrics(y,out,.5).items() if k!="n_speakers"}))
    write_csv(OUT/"statistics/utterance_split_diagnostic.csv",pd.DataFrame(diag))
if __name__=="__main__": main()
