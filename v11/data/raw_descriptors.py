"""Resumable raw-release descriptors. Energy VAD proxy, not clinical speech verification."""
import numpy as np, pandas as pd, soundfile as sf
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from v11.core import OUT,CONFIG,sha256,write_csv,write_json
def describe(row):
    p=Path(row.audio_path); s=p.stat()
    if s.st_size!=row.source_size or s.st_mtime_ns!=row.source_mtime_ns: raise ValueError("Recording identity changed")
    a,sr=sf.read(p,dtype="float32",always_2d=True); a=a.mean(axis=1)
    if len(a)!=row.source_frames or sr!=row.source_sample_rate or not np.isfinite(a).all(): raise ValueError("Audio differs from inventory")
    step=max(1,round(sr*.02)); pad=(-len(a))%step
    b=np.pad(a,(0,pad)).reshape(-1,step)
    rms=np.sqrt(np.mean(b*b,axis=1))
    active=rms>=.01*rms.max() if rms.max()>0 else np.zeros(len(rms),bool)
    active_seconds=float(np.sum(np.minimum(step,np.maximum(0,len(a)-np.arange(len(rms))*step))[active])/sr)
    return dict(recording_id=row.recording_id,active_speech_duration=active_seconds,silence_ratio=1-active_seconds/(len(a)/sr),rms_energy=float(np.sqrt(np.mean(a*a))),peak_amplitude=float(np.max(np.abs(a))))
def run():
    p=OUT/"private/recordings.csv"; d=pd.read_csv(p,low_memory=False)
    key=sha256(p)+"-"+sha256(Path(__file__))
    dest=OUT/"private/raw_shards"/key
    paths=[]
    for i in range(0,len(d),500):
        target=dest/f"{i:06d}.csv"; batch=d.iloc[i:i+500]
        if target.exists():
            old=pd.read_csv(target)
            if list(old.recording_id)!=list(batch.recording_id) or old.isna().any().any(): raise ValueError("Invalid saved shard")
        else:
            with ThreadPoolExecutor(max_workers=4) as pool: rows=list(pool.map(describe,batch.itertuples(index=False)))
            write_csv(target,pd.DataFrame(rows))
        paths.append(target)
    full=pd.concat([pd.read_csv(x) for x in paths],ignore_index=True)
    out=d.merge(full,on="recording_id",validate="one_to_one")
    if len(out)!=len(d): raise ValueError("Incomplete descriptor join")
    write_csv(OUT/"private/recordings_enriched.csv",out)
    write_json(OUT/"audit/raw_descriptor_manifest.json",{"manifest":sha256(p),"shards":{x.name:sha256(x) for x in paths},"output":sha256(OUT/"private/recordings_enriched.csv"),"definition":CONFIG["raw_silence_definition"]})
if __name__=="__main__": run()
