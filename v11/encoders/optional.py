"""Optional local-only Whisper/openSMILE adapters using same speaker-level benchmark."""
import argparse,numpy as np,pandas as pd
from pathlib import Path
from v11.core import ROOT,HERE,OUT,atomic,canonical_hash,device,sha256,write_json,read_json
from v11.data.manifest import cache_dir
from v8.publication.common import load_pipeline
from v11.training.nested import SETTINGS,run
def extractor(model_id,allow_download):
    if model_id in ["M10","M11"]:
        import opensmile
        smile=opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02 if model_id=="M10" else opensmile.FeatureSet.ComParE_2016,feature_level=opensmile.FeatureLevel.Functionals)
        return lambda a:smile.process_signal(a,16000).to_numpy(dtype=np.float64)[0],f"opensmile:{smile.feature_set}",{"package":opensmile.__version__}
    if model_id=="M07":
        import torch,transformers
        folder=OUT/"cache/whisper"; folder.mkdir(parents=True,exist_ok=True)
        proc=transformers.WhisperFeatureExtractor.from_pretrained("openai/whisper-base",cache_dir=folder,local_files_only=not allow_download)
        model=transformers.WhisperModel.from_pretrained("openai/whisper-base",cache_dir=folder,local_files_only=not allow_download).encoder.eval().to(device())
        model.requires_grad_(False)
        def get(a):
            # Whisper requires a 30 s mel canvas; limit pooling to real audio
            inputs=proc(a,sampling_rate=16000,return_tensors="pt").input_features.to(device())
            with torch.inference_mode(): h=model(inputs,output_hidden_states=True).hidden_states
            length=max(1,min(h[-1].shape[1],int(np.ceil(len(a)/320))))
            return np.concatenate([torch.cat([z[:,:length].mean(1),z[:,:length].std(1,unbiased=False)],dim=-1).cpu().numpy()[0] for z in h[-4:]])
        hashes={p.name:sha256(p) for p in folder.rglob("*") if p.is_file() and p.suffix in [".safetensors",".bin",".json"]}
        return get,"openai/whisper-base",{"package":transformers.__version__,"parameters":sum(p.numel() for p in model.parameters()),"trainable":0,"local_files":hashes}
    raise ValueError(model_id)
def main(model_id,allow_download=False):
    f,identifier,info=extractor(model_id,allow_download)
    notebook=ROOT/"v8/v8_publication_completion/frozen_reference/source/dysarthria_v8.ipynb"
    pipe=load_pipeline(notebook); conf=pipe.Config(); rows=[]
    for corpus in ["TORGO","UA-Speech"]:
        path=cache_dir(corpus)/"usable_metadata.csv"; d=pd.read_csv(path)
        key=canonical_hash(dict(identifier=identifier,info=info,source=sha256(path),code=sha256(__file__),preprocessing=sha256(notebook)))
        sums={}
        for n in range(0,len(d),64):
            g=d.iloc[n:n+64]; p=OUT/"cache/optional"/model_id/key/f"{n:06}.npz"
            if p.exists():
                with np.load(p,allow_pickle=False) as z:
                    if list(z["ids"])!=list(g.source_id): raise ValueError("Identity mismatch")
                    a=z["features"]
            else:
                a=np.stack([f(pipe.preprocess_waveform(Path(r.file_path),r.mic_type,conf)) for r in g.itertuples(index=False)])
                atomic(p,lambda t:np.savez_compressed(t,ids=g.source_id.to_numpy(dtype=str),features=a))
            if not np.isfinite(a).all(): raise ValueError("Nonfinite features")
            for r,v in zip(g.itertuples(index=False),a):
                curr,count=sums.get(r.physical_speaker_id,(np.zeros_like(v,dtype=float),0))
                sums[r.physical_speaker_id]=(curr+v,count+1)
        rows.extend((corpus+":"+s,v/n) for s,(v,n) in sums.items())
    X=pd.DataFrame([v for _,v in rows],index=[s for s,_ in rows])
    y=pd.read_csv(OUT/"private/recordings.csv",low_memory=False).groupby("speaker").label.first()
    write_json(OUT/"audit"/f"{model_id}_checkpoint.json",dict(identifier=identifier,**info))
    for setting in SETTINGS: run(X,y,read_json(HERE/"splits/partitions.json"),model_id,setting)
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("model",choices=["M07","M10","M11"]); p.add_argument("--allow-download",action="store_true"); a=p.parse_args(); main(a.model,a.allow_download)
