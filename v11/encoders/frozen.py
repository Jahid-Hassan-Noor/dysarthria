"""Frozen torchaudio encoder adapter. Optional checkpoints stay in V11 only."""
import argparse,time,os
import numpy as np,pandas as pd,torch,torchaudio
from pathlib import Path
from v11.core import ROOT,HERE,OUT,CONFIG,sha256,canonical_hash,write_json,write_csv,atomic,read_json,device
from v11.data.manifest import cache_dir
BUNDLES={"M01":"WAVLM_BASE","M02":"WAVLM_LARGE","M03":"WAV2VEC2_BASE","M04":"WAV2VEC2_LARGE","M05":"HUBERT_BASE","M06":"HUBERT_LARGE"}
def pool_layers(layers,last=4):
    layers=layers[-last:]
    return torch.stack([torch.cat([x.mean(dim=1),x.std(dim=1,unbiased=False)],dim=-1)[0] for x in layers]).cpu().numpy()
def load(model_id,allow_download=False):
    ident=BUNDLES[model_id]; bundle=getattr(torchaudio.pipelines,ident)
    folder=OUT/"cache/weights"/ident
    if model_id=="M01": folder=ROOT/"v8/outputs/cache/dysarthria_detection_v8/pretrained/WAVLM_BASE"
    filename=folder/bundle._path
    if not filename.is_file() and not allow_download: raise FileNotFoundError(f"Missing checkpoint {filename}; supply authorized weights or use --allow-download")
    if model_id!="M01": folder.mkdir(parents=True,exist_ok=True)
    model=bundle.get_model(dl_kwargs={"model_dir":str(folder)}).eval().to(device())
    model.requires_grad_(False)
    return model,filename,ident
def run(model_id,allow_download=False):
    from v8.publication.common import load_pipeline
    from v11.training.nested import run as evaluate,SETTINGS
    model,checkpoint,ident=load(model_id,allow_download)
    nb=load_pipeline(ROOT/"v8/v8_publication_completion/frozen_reference/source/dysarthria_v8.ipynb")
    c=nb.Config(); rows=[]
    for corpus in ("TORGO","UA-Speech"):
        source=cache_dir(corpus)/"usable_metadata.csv"; d=pd.read_csv(source)
        key=canonical_hash(dict(model=ident,checkpoint=sha256(checkpoint),source=sha256(source),recipe=sha256(__file__),preprocess=sha256(ROOT/"v8/v8_publication_completion/frozen_reference/source/dysarthria_v8.ipynb")))
        dest=OUT/"cache/encoder"/model_id/key
        sums={}
        for n in range(0,len(d),64):
            batch=d.iloc[n:n+64]; p=dest/f"{n:06d}.npz"
            if p.exists():
                with np.load(p,allow_pickle=False) as z:
                    if list(z["ids"])!=list(batch.source_id): raise ValueError("Cache identity mismatch")
                    values=z["features"]
            else:
                features=[]
                for row in batch.itertuples(index=False):
                    a=nb.preprocess_waveform(Path(row.file_path),row.mic_type,c)
                    with torch.inference_mode():
                        layers,_=model.extract_features(torch.from_numpy(a)[None,:].to(device()))
                        features.append(pool_layers(layers))
                values=np.stack(features)
                atomic(p,lambda tmp:np.savez_compressed(tmp,ids=batch.source_id.to_numpy(dtype=str),features=values))
            if not np.isfinite(values).all() or len(values)!=len(batch): raise ValueError("Invalid extracted features")
            for row,value in zip(batch.itertuples(index=False),values):
                s=row.physical_speaker_id; total,count=sums.get(s,(np.zeros(value.shape),0)); sums[s]=(total+value,count+1)
        for s,(total,count) in sums.items(): rows.append((corpus+":"+s,(total/count).reshape(-1)))
    X=pd.DataFrame([v for _,v in rows],index=[s for s,_ in rows]).sort_index()
    write_json(OUT/"audit"/f"{model_id}_checkpoint.json",dict(bundle=ident,checkpoint_sha256=sha256(checkpoint),parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=0,device=device(),bytes=checkpoint.stat().st_size))
    d=pd.read_csv(OUT/"private/recordings.csv",low_memory=False); y=d.groupby("speaker").label.first()
    for setting in SETTINGS:
        _,summary=evaluate(X,y,read_json(HERE/"splits/partitions.json"),model_id,setting)
        print(model_id,setting,summary.roc_auc.mean(),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("model",choices=BUNDLES); p.add_argument("--allow-download",action="store_true"); a=p.parse_args(); run(a.model,a.allow_download)
