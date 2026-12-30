"""Fixed, outcome-agnostic speaker aggregation. No global estimated preprocessing."""
import numpy as np,pandas as pd
def aggregate(d,columns,summary=("mean","std")):
    g=d.groupby("speaker",sort=True)
    x=g[list(columns)].agg(list(summary))
    x.columns=["__".join(c) for c in x.columns]
    x=x.fillna(0)
    return x
def duration(d,column):
    g=d.groupby("speaker")[column]
    return pd.DataFrame({"mean":g.mean(),"median":g.median(),"sd":g.std(ddof=0),"short_fraction":g.apply(lambda x:(x<.5).mean())})
def features(d):
    spectrum=[f"{x}_{s}" for x in ("centroid","bandwidth","rolloff","flatness","zcr") for s in ("mean","std")]
    mfcc=[f"mfcc{i}_{s}" for i in range(13) for s in ("mean","std")]
    output={"M12":aggregate(d,mfcc),"M13":duration(d,"raw_duration"),"E10":d.groupby("speaker")[["recording_count"]].first(),"E13":aggregate(d,spectrum),"E38":duration(d,"preprocessed_duration")}
    metadata=pd.get_dummies(d[["speaker","sex"]],columns=["sex"],dtype=float).groupby("speaker").first()
    output["E13_strict"]=aggregate(d,[c for c in spectrum if not c.startswith("zcr_")])
    output["E16"]=metadata
    if {"silence_ratio","rms_energy","peak_amplitude","active_speech_duration"}.issubset(d):
        output.update(E11=aggregate(d,["silence_ratio"]),E12=aggregate(d,["rms_energy","peak_amplitude"]),E36=duration(d,"active_speech_duration"))
        output["M14"]=pd.concat([output[k].add_prefix(k+"__") for k in ["M13","E10","E11","E12","E13"]],axis=1)
    return output
