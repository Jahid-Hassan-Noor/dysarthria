"""Runnable matched-waveform roadmap extension.

Default is a small, explicitly scoped acoustic-model pilot. Set --model M01 for
real WavLM last-four extraction, or M03/M05 with verified local checkpoints.
A quiet-frame proxy is not a verified speech mask. Audio is kept local.
"""
import argparse, hashlib, math
from pathlib import Path
import numpy as np, pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfilt, resample_poly, stft
from scipy.fft import dct
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, LogisticRegression
from v11.core import HERE, OUT, CONFIG, write_csv, write_json, read_json, sha256, canonical_hash, atomic
from v11.evaluation.roadmap_cached import folds, summarize, linear_cka
from v11.statistics.metrics import threshold, paired_auc
SR=16000
DEST=OUT/'statistics'/'roadmap_audio'
PRIVATE=OUT/'private'/'roadmap_audio'

def energy_mask(a):
    step=320; b=np.pad(a,(0,(-len(a))%step)).reshape(-1,step)
    r=np.sqrt(np.mean(b*b,axis=1)); return np.repeat(r>=.03*r.max() if r.max()>0 else np.zeros(len(r),bool),step)[:len(a)]
def load_audio(r):
    p=Path(r.audio_path); stat=p.stat()
    if stat.st_size!=r.source_size or stat.st_mtime_ns!=r.source_mtime_ns: raise ValueError('Recording identity changed')
    x,sr=sf.read(p,dtype='float32',always_2d=True); a=x.mean(1)
    if sr!=r.source_sample_rate or len(a)!=r.source_frames: raise ValueError('Recording inventory mismatch')
    g=math.gcd(sr,SR);return resample_poly(a,SR//g,sr//g).astype(np.float32)
def pad(a,n):
    return np.pad(a,(0,max(0,int(n))))
def pv(a,rate):
    import librosa
    return librosa.effects.time_stretch(a,rate=rate,n_fft=512,hop_length=128).astype(np.float32)
def wsola(a,rate):
    """Independent waveform-similarity overlap-add, fixed 40ms synthesis frame."""
    n=max(1,round(len(a)/rate)); win=640; hop=320; delta=160
    if len(a)<win*2: raise ValueError('WSOLA needs >=80 ms')
    out=np.zeros(n+win);weight=np.zeros_like(out);window=np.hanning(win)
    for pos in range(0,n,hop):
        nominal=int(round(pos*rate)); hi=min(len(a)-win,nominal+delta);lo=max(0,min(hi,nominal-delta))
        if pos==0: best=0
        else:
            reference=out[pos:pos+hop]/np.maximum(weight[pos:pos+hop],1e-8)
            candidates=list(range(lo,hi+1,16)) or [max(0,min(len(a)-win,nominal))]
            def score(i):
                b=a[i:i+hop];return np.dot(reference,b)/(np.linalg.norm(reference)*np.linalg.norm(b)+1e-12)
            best=max(candidates,key=score)
        out[pos:pos+win]+=a[best:best+win]*window;weight[pos:pos+win]+=window
    return (out[:n]/np.maximum(weight[:n],1e-8)).astype(np.float32)
def resize(a,n):
    return pad(a,n-len(a))[:n]
def augment_noise(a,snr,rng):
    n=rng.normal(size=len(a)); return (a+n*np.sqrt(np.mean(a*a)+1e-12)/(np.sqrt(np.mean(n*n))*10**(snr/20))).astype(np.float32)
def spectral(a):
    # Deterministic cepstral spectral summaries; distinct from historical M12.
    if len(a)<512:a=pad(a,512-len(a))
    _,_,z=stft(a,fs=SR,nperseg=512,noverlap=352,boundary=None,padded=False)
    p=np.abs(z)**2; bands=np.array_split(p,40,axis=0)
    c=dct(np.log(np.stack([b.mean(0) for b in bands])+1e-10),axis=0,norm='ortho')[:13]
    return np.r_[c.mean(1),c.std(1)]
def conditions(a,seed,target_duration,donors):
    rng=np.random.default_rng(seed);mask=energy_mask(a);active=np.flatnonzero(mask)
    trimmed=a[active[0]:active[-1]+1] if len(active) else a.copy()
    quiet=np.where(mask,0,a); out={'identity':a.copy(),'E19_quiet_only':quiet,'E26_quiet_zero':np.where(mask,a,0),
          'E60_edge_trim':trimmed,'E24_pad_0.5':pad(a,SR//2),'E24_pad_1':pad(a,SR),
          'E24_pad_2':pad(a,SR*2),'E27_lowpass_3000':sosfilt(butter(4,3000,fs=SR,output='sos'),a).astype('float32'),
          'E58_noise_10':augment_noise(a,10,rng),'E58_noise_20':augment_noise(a,20,rng),
          'E59_resample_8k':resize(resample_poly(resample_poly(a,1,2),2,1),len(a)),
          'E59_pcm8':(np.round(np.clip(a,-1,1)*127)/127).astype('float32'),
          'E49_random_pad':pad(a,round(rng.uniform(0,1)*SR))}
    # Compare active-region changes separately from added silence. Total is derived, not an independent factor.
    for rate in [.8,1.25]:
        out[f'E21_pv_{rate}']=pv(a,rate)
        out[f'E22_pv_roundtrip_{rate}']=resize(pv(out[f'E21_pv_{rate}'],1/rate),len(a))
        out[f'E30_wsola_{rate}']=wsola(a,rate)
        out[f'E30_wsola_roundtrip_{rate}']=resize(wsola(out[f'E30_wsola_{rate}'],1/rate),len(a))
    # Fixed total duration by padding a faster rendition; no cropping of speech.
    faster=pv(a,1.25)
    out['E24_fast_fixed_total']=resize(faster,len(a))
    for rate in [.8,1.,1.25]:
        t=trimmed.copy() if rate==1 else pv(trimmed,rate)
        for silence in [0,.5,1.]:
            out[f'E28_rate{rate}_pad{silence}']=pad(t,round(silence*SR))
    rate=float(np.clip(len(a)/target_duration,.8,1.25))
    out['E23_duration_equalized']=pv(a,rate)
    out['E23_roundtrip']=resize(pv(out['E23_duration_equalized'],1/rate),len(a))
    # Replace ONLY target quiet samples with observed donor quiet samples, matched RMS.
    # An energy mask is not independent proof of clinical speech preservation.
    for name,donor in donors.items():
        q=donor[~energy_mask(donor)]
        n=int((~mask).sum())
        if n and len(q) and np.sqrt(np.mean(q*q))>1e-9:
            v=np.resize(q,n);rms=np.sqrt(np.mean(a[~mask]**2));z=a.copy()
            z[~mask]=v*rms/max(np.sqrt(np.mean(v*v)),1e-12);out[name]=z
    assert all(np.array_equal(out[k][mask],a[mask]) for k in out if k.startswith('E25') or k=='E26_quiet_zero')
    return {k:np.asarray(v,dtype=np.float32) for k,v in out.items()}


def extract(model_id,budget):
    d=pd.read_csv(OUT/'private/recordings_enriched.csv',low_memory=False)
    # Fixed identity-hash sample; no labels in selection. Duration bounds avoid extreme recordings.
    d=d[d.raw_duration.between(.6,6)&d.audio_present].copy()
    d['rank']=d.recording_id.map(lambda s:hashlib.sha256(('roadmap-audio:'+s).encode()).hexdigest())
    s=d.sort_values('rank').groupby('speaker').head(budget).reset_index(drop=True)
    if s.speaker.nunique()!=43 or s.groupby('speaker').size().min()!=budget: raise ValueError('Incomplete selected cohort')
    wave=[load_audio(r) for r in s.itertuples()]
    if model_id=='acoustic':
        extract_feature=spectral; checkpoint='fixed cepstral spectral summaries'
    else:
        import torch
        from v11.encoders.frozen import load,pool_layers
        model,weight,_=load(model_id);torch.set_num_threads(4);dev=next(model.parameters()).device
        def extract_feature(a):
            with torch.inference_mode():
                x,_=model.extract_features(torch.from_numpy(a)[None].to(dev));return pool_layers(x)
        checkpoint=sha256(weight)
    med=s.groupby('speaker').raw_duration.median()*SR
    rows=[]; vec={}; diag=[]
    key=canonical_hash(dict(code=sha256(__file__),checkpoint=checkpoint,ids=s.recording_id.tolist(),source=sha256(OUT/'private/recordings_enriched.csv')))
    for i,r in enumerate(s.itertuples()):
        candidates=s[(s.dataset==r.dataset)&(s.mic_type==r.mic_type)&(s.speaker!=r.speaker)]
        donors={}
        for name,match in [('E25_same_diagnosis',True),('E25_opposite_diagnosis',False)]:
            cand=candidates[(candidates.label==r.label)==match]
            for j in cand.index:
                if (~energy_mask(wave[j])).sum() and np.std(wave[j][~energy_mask(wave[j])])>1e-9:
                    donors[name]=wave[j];break
        f=PRIVATE/model_id/key/f'{i:04d}.npz'
        if f.exists():
            with np.load(f,allow_pickle=False) as z:
                if str(z['recording_id'])!=r.recording_id: raise ValueError('Feature cache identity mismatch')
                names=z['names'].tolist(); values=z['values']; lengths=z['lengths']; checks=z['checks']
        else:
            c=conditions(wave[i],i+20261223,med[r.speaker],donors);names=list(c)
            values=np.stack([extract_feature(a) for a in c.values()])
            lengths=np.array([len(a)/SR for a in c.values()])
            # Independent of classifier: active-sample exactness for same-length conditions.
            mask=energy_mask(wave[i]);checks=np.array([np.max(np.abs(a[mask]-wave[i][mask])) if len(a)==len(wave[i]) and mask.any() else np.nan for a in c.values()])
            atomic(f,lambda p:np.savez_compressed(p,recording_id=r.recording_id,names=names,values=values,lengths=lengths,checks=checks))
        if not np.isfinite(values).all(): raise ValueError('Nonfinite intervention vectors')
        for name,v,l,check in zip(names,values,lengths,checks):
            vec[(i,name)]=v
            diag.append(dict(recording_id=r.recording_id,speaker=r.speaker,condition=name,duration=l,active_sample_max_error=check,relative_representation_l2=float(np.linalg.norm(v-values[0])/max(np.linalg.norm(values[0]),1e-12))))
        if i%10==0: print('audio',model_id,i+1,'/',len(s),flush=True)
    write_csv(PRIVATE/model_id/'selection.csv',s[['recording_id','speaker','raw_duration','mic_type']])
    write_csv(PRIVATE/model_id/'diagnostics.csv',pd.DataFrame(diag))
    if model_id!='acoustic':
        atomic(OUT/'private'/'roadmap_encoder_probe'/(model_id+'.npz'),lambda p:np.savez_compressed(p,recording_id=s.recording_id.to_numpy(dtype=str),features=np.stack([vec[(i,'identity')] for i in s.index])))
    return s,vec,pd.DataFrame(diag),checkpoint


def speaker_features(s,vec,name):
    # Complete paired recording sets required for an intervention comparison.
    data={}
    for speaker,h in s.groupby('speaker'):
        if all((i,name) in vec for i in h.index):
            data[speaker]=np.stack([vec[(i,name)] for i in h.index]).mean(0).reshape(-1)
    return pd.DataFrame.from_dict(data,orient='index')


def train_head(train_sets,y,duration,train,seed,adversary=False):
    """Matched small bottleneck with optional gradient-reversal nuisance loss.
    Uses only source training observations; not end-to-end encoder fine-tuning.
    """
    z=np.concatenate([x.loc[train].to_numpy() for x in train_sets]);labels=np.tile(y.loc[train].to_numpy(),len(train_sets))
    ds=np.tile(np.log1p(duration.loc[train].to_numpy()),len(train_sets))
    scaler=StandardScaler().fit(z);pca=PCA(n_components=min(8,len(z)-1,z.shape[1]),random_state=seed).fit(scaler.transform(z))
    a=pca.transform(scaler.transform(z));a=a/np.maximum(np.std(a,axis=0),1e-6)
    scale=np.maximum(np.std(pca.transform(scaler.transform(z)),axis=0),1e-6)
    ds=(ds-ds.mean())/max(ds.std(),1e-6)
    rng=np.random.default_rng(seed); W=rng.normal(0,.15,(a.shape[1],4)); w=rng.normal(0,.15,4);v=rng.normal(0,.15,4); b=c=0.
    weights=np.where(labels==1,len(labels)/(2*sum(labels==1)),len(labels)/(2*sum(labels==0)))
    for _ in range(100):
        h=np.tanh(a@W);prob=expit(h@w+b); nuisance=h@v+c
        e=(prob-labels)*weights/len(labels);q=2*(nuisance-ds)/len(labels)
        dh=e[:,None]*w[None,:]-(.2*q[:,None]*v[None,:] if adversary else 0)
        gw=h.T@e;gv=h.T@q;gW=a.T@(dh*(1-h*h))
        W-=.04*(gW+.01*W);w-=.04*(gw+.01*w);b-=.04*e.sum();v-=.04*(gv+.01*v);c-=.04*q.sum()
    def predict(x):
        aa=pca.transform(scaler.transform(x))/scale;return expit(np.tanh(aa@W)@w+b)
    return predict


def evaluate(s,vec,diag,model_id,checkpoint):
    y=s.groupby('speaker').label.first();duration=s.groupby('speaker').raw_duration.mean()
    splits=read_json(HERE/'splits/partitions.json')
    names=sorted({name for _,name in vec}); x={name:speaker_features(s,vec,name) for name in names}
    clean=x['identity'];pred=[];mit=[]; audit=[]
    variants={'E51_control':(['identity'],False),'E49_silence_augmentation':(['identity','E49_random_pad'],False),
              'E50_noise_channel_augmentation':(['identity','E58_noise_10','E27_lowpass_3000'],False),
              'E51_duration_adversary':(['identity'],True),
              'E52_combined':(['identity','E49_random_pad','E58_noise_10','E27_lowpass_3000'],True)}
    # For E15 background-only classifier, train only on quiet-only features; E19 uses unchanged clean classifier.
    for setting in ['E01','E02','E03','E04']:
        for seed in CONFIG['seeds']:
            for fold,f in enumerate(folds(y,splits,setting,seed)):
                tr=f['train'];te=f['test']; assert not set(tr)&set(te)
                for tag,train_x in [('locked_clean',clean),('E15_quiet_trained',x['E19_quiet_only'])]:
                    def fit(ids):
                        return make_model(train_x.loc[ids],y.loc[ids])
                    inner=[]
                    for j in f['inner']:
                        m=fit(j['train']); va=j['validation'];inner.extend(zip(va,m.predict_proba(train_x.loc[va])[:,1]))
                    val,p=zip(*inner);t=threshold(y.loc[list(val)],p);m=fit(tr)
                    for name,test_x in (x.items() if tag=='locked_clean' else [('E15_quiet_only',train_x)]):
                        ids=[i for i in te if i in test_x.index]
                        if not ids: continue
                        pp=m.predict_proba(test_x.loc[ids])[:,1]
                        pred.extend(dict(setting=setting,seed=seed,fold=fold,speaker=i,label=int(y[i]),probability=float(p0),threshold=t,condition=name,training=tag) for i,p0 in zip(ids,pp))
                # Same topology, training budget and seeds in all mitigation arms.
                for name,(train_names,adv) in variants.items():
                    sets=[x[k] for k in train_names];inner=[]
                    for j in f['inner']:
                        func=train_head(sets,y,duration,j['train'],seed,adv)
                        va=j['validation'];inner.extend(zip(va,func(clean.loc[va].to_numpy())))
                    val,p=zip(*inner);t=threshold(y.loc[list(val)],p)
                    func=train_head(sets,y,duration,tr,seed,adv)
                    for c in ['identity','E24_pad_1','E58_noise_10','E27_lowpass_3000']:
                        pp=func(x[c].loc[te].to_numpy())
                        mit.extend(dict(setting=setting,seed=seed,fold=fold,speaker=i,label=int(y[i]),probability=float(q),threshold=t,condition=c,training=name) for i,q in zip(te,pp))
            print('scoring',model_id,setting,seed,flush=True)
    for name,records in [('interventions',pred),('mitigation',mit)]:
        p=pd.DataFrame(records);write_csv(PRIVATE/model_id/(name+'.csv'),p)
        stats=summarize(p,['setting','seed','training','condition'])
        write_csv(DEST/model_id/(name+'_metrics.csv'),stats)
        effects=[]
        for (setting,training),g in p.groupby(['setting','training']):
            a=g[g.condition=='identity']
            for c,b in g.groupby('condition'):
                if c=='identity' or a.empty:continue
                # Paired same speaker/seed subset; report missing pairs.
                keys=['speaker','seed']; aa=a.merge(b[keys],on=keys);bb=b.merge(a[keys],on=keys)
                if aa.label.nunique()!=2 or aa.groupby('speaker').seed.nunique().nunique()!=1:continue
                j=aa.merge(bb,on=keys,suffixes=('_a','_b')); delta=abs(j.probability_b-j.probability_a)
                effects.append(dict(setting=setting,training=training,condition=c,mean_absolute_probability_change=float(delta.mean()),**paired_auc(aa,bb)))
        write_csv(DEST/model_id/(name+'_paired.csv'),pd.DataFrame(effects))
        if name=='mitigation':
            # E53/E54 compare each candidate to topology-matched control, at identical evaluation conditions.
            comparisons=[]
            for (setting,c),g in p.groupby(['setting','condition']):
                a=g[g.training=='E51_control']
                for arm,b in g.groupby('training'):
                    if arm=='E51_control':continue
                    comparisons.append(dict(setting=setting,condition=c,arm=arm,**paired_auc(a,b)))
            write_csv(DEST/model_id/'mitigation_vs_control.csv',pd.DataFrame(comparisons))
            # E55 is diagnostic only: preserved official UA intelligibility-group sensitivity.
            meta=pd.read_csv(OUT/'private/recordings_enriched.csv',low_memory=False).groupby('speaker').intelligibility_group.first()
            q=p[(p.condition=='identity')&(p.label==1)].join(meta,on='speaker').dropna(subset=['intelligibility_group'])
            q['positive']=q.probability>=q.threshold
            write_csv(DEST/model_id/'clinical_preservation_proxy.csv',q.groupby(['setting','seed','training','intelligibility_group']).positive.agg(['mean','size']).reset_index())
    diag_summary=diag.groupby('condition').agg(n_recordings=('duration','size'),mean_duration=('duration','mean'),mean_relative_l2=('relative_representation_l2','mean'),max_active_sample_error=('active_sample_max_error','max')).reset_index()
    write_csv(DEST/model_id/'waveform_diagnostics.csv',diag_summary)
    write_json(DEST/model_id/'audit.json',dict(model=model_id,checkpoint=checkpoint,recordings=len(s),speakers=s.speaker.nunique(),source_manifest=sha256(OUT/'private/recordings_enriched.csv'),splits_sha256=sha256(HERE/'splits/partitions.json'),code=sha256(__file__),scope='exploratory small recording sample; acoustic baseline distinct from M12; energy gate not independent speech validation; no causal claim'))


def make_model(x,y):
    from sklearn.pipeline import make_pipeline
    return make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',solver='liblinear',random_state=42)).fit(x,y)

def main(model_id='acoustic',budget=2):
    s,v,d,c=extract(model_id,budget);evaluate(s,v,d,model_id,c)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='acoustic',choices=['acoustic','M01','M03','M05']);p.add_argument('--budget',type=int,default=2);a=p.parse_args();main(a.model,a.budget)
