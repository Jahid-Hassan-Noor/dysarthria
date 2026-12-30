"""Manifest from frozen aligned local inventories; no downloads."""
import numpy as np, pandas as pd
from pathlib import Path
from v11.core import ROOT,OUT,CONFIG,read_json,write_json,write_csv,sha256
CACHE=ROOT/CONFIG["reference_cache"]
def cache_dir(corpus):
    return CACHE/"features" if corpus=="TORGO" else CACHE/"external_uaspeech/M3/features"
def build():
    frames=[]; sources={}
    prompts=pd.read_csv(ROOT/"v10/v10.5/outputs/prompt_match/aligned_recordings.csv",usecols=["source_id","prompt_key","transcript","prompt_type"])
    ratings=pd.read_csv(ROOT/"v10/outputs/diagnostics/official_uaspeech_intelligibility.csv").set_index("speaker_id")
    for corpus in ["TORGO","UA-Speech"]:
        folder=cache_dir(corpus)
        paths=[folder/"usable_metadata.csv",folder/"manifest.json",folder/"acoustic_features.npy"]
        metadata=pd.read_csv(paths[0]); spec=read_json(paths[1]); a=np.load(paths[2],mmap_mode="r")
        if not spec["complete"] or len(metadata)!=len(a) or len(metadata)!=spec["n_usable"] or metadata.source_id.duplicated().any(): raise ValueError("Cache identity/shape mismatch")
        if not np.isfinite(a).all(): raise ValueError("Nonfinite cache")
        for p in paths: sources[str(p.relative_to(ROOT))]=sha256(p)
        m=metadata.copy(); m["dataset"]=corpus
        m["recording_id"]=corpus+":"+m.source_id
        m["speaker"]=corpus+":"+m.physical_speaker_id
        m["diagnosis"]=m.label; m["sex"]=m.gender
        m["audio_path"]=m.file_path; m["raw_duration"]=m.source_seconds
        m["recording_count"]=m.groupby("speaker").recording_id.transform("size")
        for j,name in enumerate(spec["acoustic_names"]): m[name]=a[:,j]
        m["preprocessed_duration"]=m.duration_seconds
        if corpus=="TORGO":
            m=m.merge(prompts,on="source_id",how="left",validate="one_to_one",sort=False)
            m["prompt_id"]=m.prompt_key
            m["prompt_provenance"]=np.where(m.prompt_id.notna(),"third_party_path_aligned_not_officially_verified","unavailable")
            m["microphone"]=m.mic_type
            m["intelligibility"]=np.nan
        else:
            m["prompt_id"]=m.word_code
            m["prompt_provenance"]="official release filename word code; transcript unverified"
            m["transcript"]=None
            m["intelligibility"]=m.physical_speaker_id.map(ratings.official_intelligibility_score)
            m["intelligibility_group"]=m.physical_speaker_id.map(ratings.official_intelligibility_group)
        m["severity"]=None
        m["provenance"]=str(paths[0].relative_to(ROOT))
        m["audio_present"]=m.audio_path.map(lambda p:Path(p).is_file())
        frames.append(m)
    d=pd.concat(frames,ignore_index=True)
    validate(d)
    write_csv(OUT/"private/recordings.csv",d)
    write_json(OUT/"audit/data_manifest.json",{"inputs":sources,"recordings":len(d),"speakers":d.groupby("dataset").speaker.nunique().to_dict(),"audio_missing":int((~d.audio_present).sum()),"manifest_sha256":sha256(OUT/"private/recordings.csv"),"privacy":"Restricted local manifest; do not redistribute."})
    return d
def validate(d):
    if d.recording_id.duplicated().any() or d.groupby("speaker").label.nunique().max()!=1: raise ValueError("Invalid recording or speaker identity")
    if d.groupby("dataset").speaker.nunique().to_dict()!={"TORGO":15,"UA-Speech":28}: raise ValueError("Unexpected cohort")
    if not set(d.label)=={0,1} or (d.raw_duration<=0).any(): raise ValueError("Invalid labels/durations")
