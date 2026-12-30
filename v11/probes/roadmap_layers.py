"""Fresh real-weight all-layer probes and recording-aligned cross-encoder CKA.
Run M01 locally; M03/M05 require exact verified checkpoints. Fixed identity
sample, source-speaker grouping and identity matching. No target-based model selection.
"""
import argparse,hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.linear_model import Ridge,RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold,StratifiedKFold
from sklearn.metrics import accuracy_score,mean_absolute_error
from v11.core import ROOT,HERE,OUT,read_json,write_csv,write_json,atomic,sha256,canonical_hash
from v11.encoders.frozen import load
from v11.evaluation.roadmap_cached import linear_cka
DEST=OUT/'statistics'/'roadmap_layers'; PRIVATE=OUT/'private'/'roadmap_layers'

def main(model_id='M01',budget=2,allow_download=False):
    d=pd.read_csv(OUT/'private/recordings_enriched.csv',low_memory=False)
    d=d[d.preprocessed_duration.between(.5,4)&d.audio_present].copy()
    d['rank']=d.recording_id.map(lambda s:hashlib.sha256(('v11-all-layer:'+s).encode()).hexdigest())
    s=d.sort_values('rank').groupby('speaker').head(budget).reset_index(drop=True)
    if s.speaker.nunique()!=43 or s.groupby('speaker').size().min()!=budget:raise ValueError('Incomplete sample')
    from v8.publication.common import load_pipeline
    from v11.encoders.frozen import pool_layers
    nb=load_pipeline(ROOT/'v8/v8_publication_completion/frozen_reference/source/dysarthria_v8.ipynb');c=nb.Config()
    model,weight,ident=load(model_id,allow_download);dev=next(model.parameters()).device;torch.set_num_threads(4)
    key=canonical_hash(dict(model=ident,weight=sha256(weight),code=sha256(__file__),ids=s.recording_id.tolist(),preprocess=sha256(ROOT/'v8/v8_publication_completion/frozen_reference/source/dysarthria_v8.ipynb')))
    out=[]
    for i,r in enumerate(s.itertuples()):
        p=PRIVATE/model_id/key/f'{i:04d}.npz'
        if p.exists():
            with np.load(p,allow_pickle=False) as z:
                if str(z['recording_id'])!=r.recording_id:raise ValueError('Cache identity mismatch')
                a=z['features']
        else:
            wave=nb.preprocess_waveform(Path(r.audio_path),r.mic_type,c)
            with torch.inference_mode():
                layers,_=model.extract_features(torch.from_numpy(wave)[None,:].to(dev))
                a=pool_layers(layers,last=len(layers))
            atomic(p,lambda q:np.savez_compressed(q,recording_id=r.recording_id,features=a))
        if not np.isfinite(a).all():raise ValueError('Nonfinite features')
        out.append(a)
        if i%10==0:print(model_id,'all-layer',i+1,'/',len(s),flush=True)
    X=np.stack(out)
    atomic(PRIVATE/(model_id+'.npz'),lambda p:np.savez_compressed(p,recording_id=s.recording_id.to_numpy(dtype=str),features=X,checkpoint_sha256=sha256(weight)))
    rows=[]
    for l in range(X.shape[1]):
        for task,labels,ix in [('duration',np.log1p(s.raw_duration),np.arange(len(s))),('diagnosis',s.label,np.arange(len(s))),('corpus',s.dataset,np.arange(len(s))),('microphone',s.mic_type,np.flatnonzero(s.dataset=='TORGO'))]:
            a=X[ix,l];y=np.asarray(labels)[ix];g=s.speaker.to_numpy()[ix]
            for fold,(tr,te) in enumerate(GroupKFold(5).split(a,y,g)):
                if set(g[tr])&set(g[te]):raise ValueError('Leakage')
                model0=make_pipeline(StandardScaler(),Ridge(alpha=10) if task=='duration' else RidgeClassifier(alpha=10,class_weight='balanced'))
                model0.fit(a[tr],y[tr]);pred=model0.predict(a[te]);metric=mean_absolute_error(y[te],pred) if task=='duration' else accuracy_score(y[te],pred)
                rows.append(dict(model=model_id,layer=l+1,task=task,fold=fold,metric='log-duration MAE' if task=='duration' else 'recording accuracy',value=metric,n_recordings=len(te),n_speakers=len(set(g[te])),speaker_overlap=0))
    write_csv(DEST/(model_id+'_all_layers.csv'),pd.DataFrame(rows))
    # Compare exact recording IDs across real models; different widths/layer counts supported.
    result=[]
    for p in sorted(PRIVATE.glob('M*.npz')):
        if p.stem==model_id:continue
        with np.load(p,allow_pickle=False) as z:
            ids=pd.Index(z['recording_id'].astype(str));idx=ids.get_indexer(s.recording_id);keep=idx>=0;B=z['features'][idx[keep]]
        if ids.has_duplicates or keep.sum()<2:raise ValueError('Invalid cross-encoder alignment')
        for l in range(X.shape[1]):
            for j in range(B.shape[1]):
                result.append(dict(model_a=model_id,model_b=p.stem,layer_a=l+1,layer_b=j+1,n_recordings=int(keep.sum()),cka=linear_cka(X[keep,l],B[:,j])))
    if result:write_csv(DEST/(model_id+'_cross_model_cka.csv'),pd.DataFrame(result))
    write_json(DEST/(model_id+'_audit.json'),dict(model=model_id,checkpoint_sha256=sha256(weight),records=len(s),speakers=s.speaker.nunique(),layers=X.shape[1],code=sha256(__file__),scope='real-weight fresh small identity sample; grouped recording probes; no clinical interpretation',cross_model_cka='computed' if result else 'blocked: a second encoder checkpoint/extraction required'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='M01',choices=['M01','M02','M03','M04','M05','M06']);p.add_argument('--budget',type=int,default=2);p.add_argument('--allow-download',action='store_true');a=p.parse_args();main(a.model,a.budget,a.allow_download)
