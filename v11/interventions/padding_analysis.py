"""Paired physical-speaker logit shifts and descriptive dose monotonicity after padding."""
import pandas as pd,numpy as np
from v11.core import OUT,CONFIG,write_csv,read_json,sha256
def main():
    p=OUT/"private/padding/scores.csv"
    if read_json(OUT/"audit/padding.json")["source_scores_sha256"]!=sha256(p): raise ValueError("Padding scores mismatch")
    d=pd.read_csv(p); rows=[]; mono=[]
    for corpus,g in d.groupby("corpus"):
        controls=g[g.extra_silence_seconds==0]
        doses=[]
        for sec,h in g[g.extra_silence_seconds>0].groupby("extra_silence_seconds"):
            j=controls.merge(h,on=["seed","speaker"],suffixes=("_control","_padded"),validate="one_to_one")
            if len(j)!=len(controls) or not (j.label_control==j.label_padded).all(): raise ValueError("Paired membership mismatch")
            logit=lambda p:np.log(np.clip(p,1e-7,1-1e-7)/(1-np.clip(p,1e-7,1-1e-7)))
            j["shift"]=logit(j.probability_padded)-logit(j.probability_control)
            s=j.groupby(["speaker","label_control"])["shift"].mean().reset_index()
            a=s[s.label_control==0]["shift"].to_numpy(); b=s[s.label_control==1]["shift"].to_numpy()
            rng=np.random.default_rng(CONFIG["bootstrap_seed"]); n=CONFIG["bootstrap_draws"]
            sample=np.column_stack([a[rng.integers(len(a),size=(n,len(a)))],b[rng.integers(len(b),size=(n,len(b)))]])
            boot=sample.mean(axis=1)
            rows.append(dict(corpus=corpus,extra_silence_seconds=sec,n_speakers=len(s),mean_logit_shift=s["shift"].mean(),lower=np.quantile(boot,.025),upper=np.quantile(boot,.975)))
            s["dose"]=sec; doses.append(s)
        wide=pd.concat(doses).pivot(index="speaker",columns="dose",values="shift")
        x=np.column_stack([np.zeros(len(wide)),wide.to_numpy()]); diff=np.diff(x,axis=1)
        mono.append(dict(corpus=corpus,n_speakers=len(wide),nondecreasing=int((diff>=0).all(axis=1).sum()),nonincreasing=int((diff<=0).all(axis=1).sum())))
    write_csv(OUT/"statistics/padding_logit_ci.csv",pd.DataFrame(rows))
    write_csv(OUT/"statistics/padding_monotonicity.csv",pd.DataFrame(mono))
if __name__=="__main__": main()
