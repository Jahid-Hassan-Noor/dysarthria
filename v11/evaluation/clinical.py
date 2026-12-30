"""Descriptive failure and intelligibility audit of complete benchmark models.
Not clinical validation; intelligibility and independently rated severity differ.
"""
import numpy as np,pandas as pd
from v11.core import OUT,write_csv,read_json,sha256
from v11.statistics.metrics import metrics
def main():
    m=pd.read_csv(OUT/"private/recordings_enriched.csv",low_memory=False)
    meta=m.groupby("speaker")[["sex","intelligibility","intelligibility_group"]].first()
    rows=[]; groups=[]; thresholds=[]; agreement=[]
    for setting in ["E01","E02","E03","E04"]:
        frames=[]
        for model in ["M01_mean_common","M12","M13","M14"]:
            a=read_json(OUT/"metrics"/model/f"{setting}.json"); p=OUT/a["predictions"]
            if sha256(p)!=a["prediction_sha256"]: raise ValueError("Prediction provenance mismatch")
            d=pd.read_csv(p).join(meta,on="speaker"); d["decision"]=(d.probability>=d.threshold).astype(int); d["error"]=d.decision!=d.label; d["model"]=model; d["setting"]=setting; frames.append(d)
            for (seed,group),g in d[(d.label==1)&d.intelligibility_group.notna()].groupby(["seed","intelligibility_group"]):
                groups.append(dict(model=model,setting=setting,seed=seed,intelligibility_group=group,n_speakers=len(g),sensitivity=g.decision.mean(),false_negatives=int(g.error.sum())))
            for seed,g in d.groupby("seed"):
                for offset in [-.2,-.1,0,.1,.2]:
                    t=np.clip(g.threshold+offset,0,1)
                    thresholds.append(dict(model=model,setting=setting,seed=seed,threshold_offset=offset,**metrics(g.label,g.probability,t)))
                for sex,h in g.groupby("sex"):
                    rows.append(dict(model=model,setting=setting,seed=seed,sex=sex,n_speakers=len(h),n_positive=int(h.label.sum()),false_positives=int(((h.decision==1)&(h.label==0)).sum()),false_negatives=int(((h.decision==0)&(h.label==1)).sum())))
        all_f=pd.concat(frames); write_csv(OUT/"private"/f"speaker_error_{setting}.csv",all_f)
        for seed,g in all_f.groupby("seed"):
            e=g.pivot(index="speaker",columns="model",values="error")
            for a in e.columns:
                for b in e.columns:
                    agreement.append(dict(setting=setting,seed=seed,model_a=a,model_b=b,n_speakers=len(e),failure_agreement=float((e[a]==e[b]).mean()),both_wrong=int((e[a]&e[b]).sum())))
    write_csv(OUT/"statistics/intelligibility_errors.csv",pd.DataFrame(groups))
    write_csv(OUT/"statistics/sex_stratified_errors.csv",pd.DataFrame(rows))
    write_csv(OUT/"statistics/threshold_sensitivity.csv",pd.DataFrame(thresholds))
    write_csv(OUT/"statistics/failure_agreement.csv",pd.DataFrame(agreement))
if __name__=="__main__": main()
