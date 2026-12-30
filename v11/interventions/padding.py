"""E24/E29 locked original-head response to artificial zero-padding after preprocessing."""
import hashlib,time,sys
import numpy as np,pandas as pd,torch
from pathlib import Path
from v11.core import ROOT,HERE,OUT,read_json,sha256,canonical_hash,write_json,write_csv,atomic
from v11.data.manifest import cache_dir
from v11.encoders.frozen import load
from v11.statistics.metrics import metrics,paired_auc
PLAN=read_json(HERE/"configs/padding.json")
def pad(a,seconds,sr=16000):
    n=round(seconds*sr); pre=n//2
    b=np.pad(a,(pre,n-pre))
    if len(b)!=len(a)+n or not np.array_equal(b[pre:pre+len(a)],a): raise ValueError("Speech samples changed")
    return b
def main():
    sys.path.insert(0,str(ROOT/"v10/v10.5")); sys.path.append(str(ROOT/"v10/v10.4"))
    from support import load_backbone
    from background_intervention import score_external
    from spread import score_condition
    b,c=load_backbone(); dev=torch.device("cpu"); torch.set_num_threads(4)
    encoder,weight,_=load("M01")
    base=OUT/"private/padding"; scores=[]; diagnostics=[]
    for corpus in ["TORGO","UA-Speech"]:
        p=cache_dir(corpus); m=pd.read_csv(p/"usable_metadata.csv"); a=np.load(p/"acoustic_features.npy",mmap_mode="r"); e=np.load(p/"speech_embeddings.npy",mmap_mode="r")
        m["row_index"]=range(len(m)); m["rank"]=m.source_id.map(lambda x:hashlib.sha256(("v11-pad:"+x).encode()).hexdigest())
        m["duration"]=a[:,-1]; subset=m[m.duration.between(.5,10)].sort_values(["physical_speaker_id","rank"]).groupby("physical_speaker_id",sort=True).head(5).reset_index(drop=True)
        if subset.groupby("physical_speaker_id").size().min()!=5: raise ValueError("Insufficient subset")
        key=canonical_hash(dict(plan=PLAN,code=sha256(__file__),weight=sha256(weight),metadata=sha256(p/"usable_metadata.csv"),ids=subset.source_id.tolist()))
        dest=base/corpus/key
        for row in subset.itertuples(index=False):
            f=dest/f"{row.source_id}.npz"
            if f.exists():
                with np.load(f,allow_pickle=False) as z: data=z["features"]; diag=float(z["identity_error"])
            else:
                original=b.preprocess_waveform(Path(row.file_path),row.mic_type,c)
                features=[]
                for sec in PLAN["conditions"]:
                    waveform=pad(original,sec,c.sample_rate)
                    with torch.inference_mode(): features.append(b._encode_batch(encoder,[waveform],c,dev)[0])
                data=np.stack(features)
                ref=e[row.row_index]
                diag=float(np.linalg.norm(data[0]-ref)/max(np.linalg.norm(ref),1e-10))
                atomic(f,lambda t:np.savez_compressed(t,features=data,identity_error=diag))
            if not np.isfinite(data).all() or diag>.001: raise ValueError(f"Identity gate failed {corpus}: {diag}")
            diagnostics.append(dict(corpus=corpus,source_id=row.source_id,identity_relative_l2=diag))
        all_features=[]
        for r in subset.itertuples():
            with np.load(dest/f"{r.source_id}.npz",allow_pickle=False) as z: all_features.append(z["features"])
        all_features=np.stack(all_features); acoustic=a[subset.row_index.to_numpy()]
        for i,sec in enumerate(PLAN["conditions"]):
            speech=all_features[:,i]
            score=score_condition(b,c,dev,subset,speech,acoustic) if corpus=="TORGO" else score_external(b,c,dev,subset,speech,acoustic)
            score["corpus"]=corpus;score["extra_silence_seconds"]=sec;score["speaker"]=corpus+":"+score.physical_speaker_id; scores.append(score)
        print(corpus,len(subset),"recordings; identity gate passed",flush=True)
    all_scores=pd.concat(scores,ignore_index=True); write_csv(base/"scores.csv",all_scores); write_csv(base/"identity_checks.csv",pd.DataFrame(diagnostics))
    rows=[]; effect=[]
    for corpus,g in all_scores.groupby("corpus"):
        for (sec,seed),h in g.groupby(["extra_silence_seconds","seed"]):
            rows.append(dict(corpus=corpus,extra_silence_seconds=sec,seed=seed,**metrics(h.label,h.probability,h.threshold)))
        control=g[g.extra_silence_seconds==0]
        for sec in PLAN["conditions"][1:]:
            h=g[g.extra_silence_seconds==sec]; stat=paired_auc(control,h)
            j=control.merge(h,on=["seed","speaker"],suffixes=("_control","_padded"),validate="one_to_one")
            logit=lambda p:np.log(np.clip(p,1e-7,1-1e-7)/(1-np.clip(p,1e-7,1-1e-7)))
            shift=logit(j.probability_padded)-logit(j.probability_control)
            effect.append(dict(corpus=corpus,extra_silence_seconds=sec,mean_logit_change=shift.mean(),median_absolute_logit_change=np.median(abs(shift)),**stat))
    write_csv(OUT/"statistics/padding_metrics.csv",pd.DataFrame(rows));write_csv(OUT/"statistics/padding_effects.csv",pd.DataFrame(effect))
    write_json(OUT/"audit/padding.json",dict(records=len(diagnostics),max_identity_relative_l2=max(d["identity_relative_l2"] for d in diagnostics),source_scores_sha256=sha256(base/"scores.csv"),plan_sha256=sha256(HERE/"configs/padding.json")))
if __name__=="__main__": main()
