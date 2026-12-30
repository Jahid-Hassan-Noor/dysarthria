"""E71 matched frozen/full/LoRA training: fixed source-only epoch budget, resumable per fold.
Full runs require CUDA; smoke test a real WavLM forward/backward separately.
"""
import argparse,hashlib,time
import numpy as np,pandas as pd,torch
from torch import nn
from pathlib import Path
from v11.core import HERE,OUT,ROOT,CONFIG,read_json,write_json,write_csv,atomic,sha256,canonical_hash
from v11.encoders.frozen import load
from v11.statistics.metrics import threshold,metrics
from v11.training.nested import SETTINGS
PLAN=read_json(HERE/"configs/finetune.json")
class LoRALinear(nn.Module):
    def __init__(self,base,rank=8,alpha=16):
        super().__init__(); self.base=base.requires_grad_(False); self.a=nn.Linear(base.in_features,rank,bias=False); self.b=nn.Linear(rank,base.out_features,bias=False); self.scaling=alpha/rank
        nn.init.kaiming_uniform_(self.a.weight,a=np.sqrt(5)); nn.init.zeros_(self.b.weight)
    def forward(self,x): return self.base(x)+self.b(self.a(x))*self.scaling
def attach_lora(model):
    names=[]
    for name,module in list(model.named_modules()):
        if isinstance(module,nn.Linear) and any(name.endswith(t) for t in PLAN["lora_targets"]):
            parent,field=name.rsplit(".",1); setattr(model.get_submodule(parent),field,LoRALinear(module,PLAN["lora_rank"],PLAN["lora_alpha"]).to(module.weight.device)); names.append(name)
    if not names: raise ValueError("No LoRA adapters installed")
    return names
class Detector(nn.Module):
    def __init__(self,backbone,mode):
        super().__init__(); self.encoder=backbone
        self.encoder.requires_grad_(mode=="M08")
        if mode=="M09": self.adapters=attach_lora(self.encoder)
        self.head=nn.Linear(768,1).to(next(backbone.parameters()).device)
    def forward(self,a):
        layers,_=self.encoder.extract_features(a[None,:])
        return self.head(layers[-1].mean(dim=1)).reshape(())
def fit_predict(mode,metadata,train,test,seed,tag,preprocess,device):
    if set(train)&set(test): raise ValueError("Speaker leakage")
    if device.type!="cuda": raise RuntimeError("CUDA required for scientific fine-tuning")
    key=canonical_hash(dict(mode=mode,train=sorted(train),test=sorted(test),seed=seed,plan=PLAN,code=sha256(__file__),metadata=sha256(OUT/"private/recordings.csv")))
    dest=OUT/"private/finetune"/mode/tag/key; final=dest/"predictions.csv"; done=dest/"complete.json"
    if done.exists():
        a=read_json(done)
        if sha256(final)!=a["prediction_sha256"]: raise ValueError("Corrupt completed fold")
        return pd.read_csv(final)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    encoder,checkpoint,_=load("M01"); model=Detector(encoder,mode).to(device)
    optim=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=PLAN[{"M08":"learning_rate_full","M09":"learning_rate_lora","M01_matched":"learning_rate_frozen"}[mode]],weight_decay=PLAN["weight_decay"])
    state=dest/"latest.pt"; start=0
    if state.exists():
        ck=torch.load(state,map_location=device,weights_only=False)
        if ck["key"]!=key or ck["checkpoint_sha256"]!=sha256(checkpoint): raise ValueError("Checkpoint mismatch")
        model.load_state_dict(ck["model"]); optim.load_state_dict(ck["optimizer"]); start=ck["epoch"]
        torch.set_rng_state(ck["cpu_rng"].cpu()); torch.cuda.set_rng_state_all([x.cpu() for x in ck["cuda_rng"]])
    groups={s:g for s,g in metadata.groupby("speaker")}
    labels={s:int(groups[s].label.iloc[0]) for s in train}
    counts={v:sum(z==v for z in labels.values()) for v in [0,1]}
    if min(counts.values())==0: raise ValueError("Both diagnoses required")
    for epoch in range(start,PLAN["epochs"]):
        rng=np.random.default_rng(seed*1000+epoch); model.train()
        if mode!="M08": model.encoder.eval()
        for s in rng.permutation(sorted(train)):
            g=groups[s]; inds=rng.choice(len(g),size=min(len(g),PLAN["recordings_per_speaker_per_epoch"]),replace=False)
            optim.zero_grad(set_to_none=True)
            for i in inds:
                row=g.iloc[i]; a=torch.from_numpy(preprocess(row)).to(device)
                logit=model(a); target=torch.tensor(float(labels[s]),device=device)
                loss=nn.functional.binary_cross_entropy_with_logits(logit,target)*len(train)/(2*counts[labels[s]]*len(inds))
                loss.backward()
            optim.step()
        atomic(state,lambda p:torch.save(dict(key=key,epoch=epoch+1,model=model.state_dict(),optimizer=optim.state_dict(),checkpoint_sha256=sha256(checkpoint),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),p))
    model.eval(); rows=[]
    with torch.inference_mode():
        for s in sorted(test):
            logits=[float(model(torch.from_numpy(preprocess(row)).to(device)).cpu()) for row in groups[s].itertuples(index=False)]
            prob=float(torch.sigmoid(torch.tensor(np.mean(logits),dtype=torch.float64)))
            rows.append(dict(speaker=s,probability=prob))
    out=pd.DataFrame(rows); write_csv(final,out)
    write_json(done,dict(prediction_sha256=sha256(final),checkpoint_sha256=sha256(state),source_weight_sha256=sha256(checkpoint),parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),train_speakers=sorted(train),test_speakers=sorted(test)))
    return out
def main(mode,setting):
    if not torch.cuda.is_available(): raise RuntimeError("BLOCKED: CUDA unavailable; do not run reduced scientific protocol")
    from v8.publication.common import load_pipeline
    b=load_pipeline(ROOT/"v8/v8_publication_completion/frozen_reference/source/dysarthria_v8.ipynb"); c=b.Config()
    preprocess=lambda row:b.preprocess_waveform(Path(row.audio_path),row.mic_type,c)
    d=pd.read_csv(OUT/"private/recordings.csv",low_memory=False); y=d.groupby("speaker").label.first(); sources=read_json(HERE/"splits/partitions.json")
    source,target=SETTINGS[setting]; rows=[]
    for seed in CONFIG["seeds"]:
        p=sources[source][str(seed)]
        folds=p["outer"] if source==target else [dict(train=[s for s in y.index if s.startswith(source+":")],test=[s for s in y.index if s.startswith(target+":")],inner=p["deployment_inner"])]
        for i,f in enumerate(folds):
            tag=f"{setting}_{seed}_{i}"
            v=pd.concat([fit_predict(mode,d,t["train"],t["validation"],seed,tag+f"_inner{j}",preprocess,torch.device("cuda")) for j,t in enumerate(f["inner"])])
            if set(v.speaker)!=set(f["train"]) or v.speaker.duplicated().any(): raise ValueError("Inner coverage")
            t=threshold(y.loc[v.speaker],v.probability)
            write_json(OUT/"private/finetune"/mode/tag/"source_lock.json",dict(threshold=t,inner_predictions= v.to_dict("records"),source=source))
            g=fit_predict(mode,d,f["train"],f["test"],seed,tag+"_final",preprocess,torch.device("cuda"))
            g["label"]=y.loc[g.speaker].to_numpy(); g["threshold"]=t; g["seed"]=seed; rows.append(g)
    g=pd.concat(rows); write_csv(OUT/"private/finetune"/mode/f"{setting}.csv",g)
    write_csv(OUT/"metrics"/mode/f"{setting}.csv",pd.DataFrame([dict(model=mode,setting=setting,seed=s,**metrics(h.label,h.probability,h.threshold)) for s,h in g.groupby("seed")]))
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("mode",choices=["M01_matched","M08","M09"]); p.add_argument("setting",choices=SETTINGS); a=p.parse_args(); main(a.mode,a.setting)
