"""Additional V11 experiments using verified aligned recording caches.

All estimates are exploratory. Frozen source partitions and physical-speaker
units are retained. Matching is explicitly transductive, label-blind diagnostic
only; it never determines model selection or thresholds.
"""
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, mean_absolute_error
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from v11.core import HERE, OUT, CONFIG, read_json, write_csv, write_json, sha256
from v11.data.manifest import cache_dir
from v11.baselines.features import duration, features
from v11.training.nested import SETTINGS, fit_fold
from v11.splits.protocol import partition
from v11.statistics.metrics import metrics, paired_auc

DEST=OUT/'statistics'/'roadmap_cached'
PRIVATE=OUT/'private'/'roadmap_cached'
MODELS=['M01_mean_common','M12','M13','M14']


def folds(y, splits, setting, seed):
    source,target=SETTINGS[setting]
    p=splits[source][str(seed)]
    if source==target: return p['outer']
    return [dict(train=list(y[y.index.str.startswith(source+':')].index),
                 test=list(y[y.index.str.startswith(target+':')].index), inner=p['deployment_inner'])]


def get_data():
    d=pd.read_csv(OUT/'private/recordings_enriched.csv',low_memory=False)
    if d.recording_id.duplicated().any(): raise ValueError('Duplicate recording IDs')
    arrays={}
    for corpus in ['TORGO','UA-Speech']:
        p=cache_dir(corpus); m=pd.read_csv(p/'usable_metadata.csv')
        array=np.load(p/'speech_embeddings.npy',mmap_mode='r')
        if len(m)!=len(array) or m.source_id.duplicated().any(): raise ValueError('Cache mismatch')
        lookup=pd.Series(np.arange(len(m)),index=m.source_id)
        idx=d.dataset==corpus
        d.loc[idx,'cache_row']=d.loc[idx,'source_id'].map(lookup)
        arrays[corpus]=array
    if d.cache_row.isna().any(): raise ValueError('Unaligned feature IDs')
    d.cache_row=d.cache_row.astype(int)
    d['rank']=d.recording_id.map(lambda s:hashlib.sha256(('v11-roadmap:'+s).encode()).hexdigest())
    d['dur_bin']=pd.cut(d.raw_duration,[0,.5,1,2,4,8,np.inf],labels=False)
    return d,arrays


def aggregate_wavlm(d, arrays, balanced=False):
    rows={}
    for speaker,g in d.groupby('speaker'):
        a=arrays[g.dataset.iloc[0]]
        def mean(q):
            idx=q.cache_row.to_numpy()
            return sum((a[idx[i:i+128]].sum(axis=0,dtype=np.float64) for i in range(0,len(idx),128)))/len(idx)
        rows[speaker]=(np.mean([mean(h) for _,h in g.groupby('dur_bin')],axis=0) if balanced else mean(g)).reshape(-1)
    return pd.DataFrame.from_dict(rows,orient='index')


def eval_locked(train_x,test_x,y,splits,setting,tag,seed,train_fraction=1.):
    """Fit only source speakers; test features can be a condition/subset."""
    results=[]
    for n,f in enumerate(folds(y,splits,setting,seed)):
        train=list(f['train']); test=list(f['test'])
        if train_fraction<1:
            rng=np.random.default_rng(seed*100+n)
            train=sorted(s for label in [0,1] for s in rng.choice(
                [s for s in train if y[s]==label],
                size=max(3,int(np.ceil(sum(y[s]==label for s in train)*train_fraction))),replace=False))
            inner=partition(train,y.to_dict(),seed,3)
        else: inner=f['inner']
        available=[s for s in test if s in test_x.index]
        if not available: continue
        X=train_x.copy()
        X.loc[available]=test_x.loc[available].to_numpy()
        pred,_=fit_fold(X,y,train,available,inner,seed,n,setting)
        pred['condition']=tag; pred['n_train']=len(train)
        results.append(pred)
    return pd.concat(results,ignore_index=True) if results else pd.DataFrame()


def summarize(pred,keys):
    rows=[]
    for kv,g in pred.groupby(keys):
        if not isinstance(kv,tuple): kv=(kv,)
        if g.speaker.duplicated().any(): raise ValueError('Duplicate physical speaker within estimate')
        z=dict(zip(keys,kv)); z.update(n_speakers=len(g),n_positive=int(g.label.sum()))
        if g.label.nunique()==2: z.update(metrics(g.label,g.probability,g.threshold))
        else: z['reason']='single diagnosis; discrimination not estimable'
        rows.append(z)
    return pd.DataFrame(rows)


def matching(d,arrays,y,splits,full):
    selections=[]; conditions={}
    for dataset,g in d.groupby('dataset'):
        groups=list(g.groupby('speaker'))
        # All-speaker intersection uses recording attributes, never diagnosis.
        # It is a target-informed *diagnostic subset*, not external validation.
        shared=set.intersection(*(set(h.prompt_id.dropna()) for _,h in groups))
        q=g[g.prompt_id.isin(shared)].sort_values('rank').drop_duplicates(['speaker','prompt_id'])
        if len(q): conditions[(dataset,'E31_prompt_exact')]=q
        for mic,h in g.groupby('mic_type'):
            if h.speaker.nunique()==g.speaker.nunique():
                conditions[(dataset,'E32_mic_'+mic)]=h
                p=h[h.prompt_id.notna()]
                if p.speaker.nunique()==g.speaker.nunique():
                    common=set.intersection(*(set(k.prompt_id) for _,k in p.groupby('speaker')))
                    j=p[p.prompt_id.isin(common)].sort_values('rank').drop_duplicates(['speaker','prompt_id'])
                    if len(j): conditions[(dataset,'E34_joint_'+mic)]=j
        conditions[(dataset,'E33_equal_count')]=g.sort_values('rank').groupby('speaker').head(50)
        # Exact histogram matching: fixed duration bins, common count per bin across all speakers.
        bins=g.groupby(['speaker','dur_bin'],observed=True).size().unstack(fill_value=0)
        minimum=bins.min(axis=0)
        mm=pd.concat([h.sort_values('rank').head(int(minimum.get(b,0))) for (s,b),h in g.groupby(['speaker','dur_bin'],observed=True)])
        if len(mm): conditions[(dataset,'E35_duration_histogram')]=mm
        lo=max(h.raw_duration.min() for _,h in groups); hi=min(h.raw_duration.max() for _,h in groups)
        if hi>=lo: conditions[(dataset,'E20_overlap')]=g[g.raw_duration.between(lo,hi)]
        for kind,h in g.groupby('prompt_type'):
            conditions[(dataset,'E37_'+kind)]=h
        # Sex-stratified cohorts are diagnostics, with no fitting on target labels.
        for sex,h in g.groupby('sex'): conditions[(dataset,'E39_'+sex)]=h
    preds=[]; coverage=[]
    all_features=features(d)
    for (dataset,tag),q in conditions.items():
        if q.empty: continue
        counts=q.groupby('speaker').size()
        coverage.append(dict(dataset=dataset,condition=tag,n_speakers=len(counts),recordings=len(q),min_records=int(counts.min()),max_records=int(counts.max()),n_available_speakers=d[d.dataset==dataset].speaker.nunique(),prompt_provenance='third-party TORGO; UA filename codes; diagnostic only'))
        selections.append(q[['recording_id','speaker']].assign(condition=tag))
        test_features={'M01_mean_common':aggregate_wavlm(q,arrays),'M13':duration(q,'raw_duration')}
        for model,x in test_features.items():
            tr=full if model=='M01_mean_common' else all_features[model]
            x.columns=tr.columns
            for setting,(_,target) in SETTINGS.items():
                if target!=dataset: continue
                for seed in CONFIG['seeds']:
                    a=eval_locked(tr,x,y,splits,setting,tag,seed)
                    if len(a): preds.append(a.assign(model=model,setting=setting))
        print('matching',dataset,tag,len(q),flush=True)
    p=pd.concat(preds,ignore_index=True)
    write_csv(PRIVATE/'matched_predictions.csv',p)
    write_csv(PRIVATE/'matched_selection.csv',pd.concat(selections))
    write_csv(DEST/'matching_coverage.csv',pd.DataFrame(coverage))
    write_csv(DEST/'matching_metrics.csv',summarize(p,['condition','model','setting','seed']))


def metadata_and_size(d,arrays,y,splits,full):
    # Fixed semantic categories; corpus-specific prompt codes are not treated as comparable.
    z=pd.DataFrame({'female':(d.sex=='female').astype(float),'head':(d.mic_type=='head').astype(float),
                    'array':(d.mic_type=='array').astype(float),'external':(d.mic_type=='external').astype(float),
                    'word':(d.prompt_type=='word').astype(float),'multiword':(d.prompt_type=='multiword').astype(float),
                    'unknown_prompt_type':d.prompt_type.isna().astype(float),'speaker':d.speaker})
    x=z.groupby('speaker').mean()
    p=[]; size=[]; bal=[]
    balanced=aggregate_wavlm(d,arrays,balanced=True); balanced.columns=full.columns
    last=full.iloc[:,-1536:]
    for setting in SETTINGS:
        for seed in CONFIG['seeds']:
            p.append(eval_locked(x,x,y,splits,setting,'E16_metadata',seed).assign(setting=setting,model='metadata'))
            for fraction in [.5,.75,1.]:
                for model,x0 in [('M01_mean_common',full),('M13',duration(d,'raw_duration'))]:
                    size.append(eval_locked(x0,x0,y,splits,setting,'E61',seed,fraction).assign(setting=setting,model=model,fraction=fraction))
            for tag,tr,te in [('E48_equal_bin_weight',balanced,full),('E48_unweighted',full,full),('E74_last_layer',last,last),('E74_last_four',full,full)]:
                bal.append(eval_locked(tr,te,y,splits,setting,tag,seed).assign(setting=setting,model='M01'))
    for name,parts,keys in [('metadata',p,['condition','setting','seed']),('training_size',size,['setting','model','fraction','seed']),('balanced_and_layers',bal,['condition','setting','seed'])]:
        q=pd.concat(parts,ignore_index=True);write_csv(PRIVATE/(name+'.csv'),q);write_csv(DEST/(name+'.csv'),summarize(q,keys))


def linear_cka(a,b):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    if a.ndim!=2 or b.ndim!=2 or len(a)!=len(b) or len(a)<2: raise ValueError('CKA requires aligned observations')
    a=a-a.mean(0);b=b-b.mean(0)
    ka=a@a.T;kb=b@b.T
    den=np.linalg.norm(ka)*np.linalg.norm(kb)
    if den==0: raise ValueError('Constant representations')
    return float(np.sum(ka*kb)/den)


def probes(d,arrays):
    s=d.sort_values('rank').groupby('speaker').head(30).reset_index(drop=True)
    a=np.stack([arrays[r.dataset][r.cache_row] for r in s.itertuples()])
    rows=[]; cka=[]
    # CKA within WavLM last four layers, same recordings; never claim cross-model CKA.
    for i in range(4):
        for j in range(i,4):
            cka.append(dict(model_a='M01',model_b='M01',layer_a=i+1,layer_b=j+1,cka=linear_cka(a[:,i],a[:,j]),n_recordings=len(s),scope='last-four cached layers'))
    # A cross-model adapter may provide an aligned recording feature file.
    # Pair by recording ID, reject missing/duplicate IDs rather than comparing arbitrary rows.
    for f in sorted((OUT/'private'/'roadmap_encoder_probe').glob('*.npz')):
        with np.load(f,allow_pickle=False) as z:
            ids=pd.Index(z['recording_id'].astype(str)); v=z['features']
            if ids.has_duplicates or len(ids)!=len(v): raise ValueError('Invalid cross-model alignment')
            idx=ids.get_indexer(s.recording_id); keep=idx>=0
            if keep.sum()<2: continue
            for i in range(4):
                for j in range(v.shape[1]):
                    cka.append(dict(model_a='M01',model_b=f.stem,layer_a=i+1,layer_b=j+1,cka=linear_cka(a[keep,i],v[idx[keep],j]),n_recordings=int(keep.sum()),scope='matched recording IDs'))
    for i in range(4):
        X=a[:,i]
        for task,labels,groups,splitter in [
            ('E42_closed_set_speaker',s.speaker,s.speaker,StratifiedKFold(3,shuffle=True,random_state=42)),
            ('E43_corpus',s.dataset,s.speaker,GroupKFold(5)),
            ('E43_microphone',s.mic_type,s.speaker,GroupKFold(5)),
            ('E40_recording_duration',np.log1p(s.raw_duration),s.speaker,GroupKFold(5)),
            ('E41_recording_diagnosis',s.label,s.speaker,GroupKFold(5))]:
            indices=np.arange(len(s))
            # Mic probe only TORGO: avoid interpreting corpus as mic.
            if task=='E43_microphone': indices=np.flatnonzero(s.dataset=='TORGO')
            yy=np.asarray(labels)[indices];gg=np.asarray(groups)[indices];xx=X[indices]
            for fold,(tr,te) in enumerate(splitter.split(xx,yy,gg)):
                overlap=len(set(gg[tr])&set(gg[te]))
                if task!='E42_closed_set_speaker' and overlap: raise ValueError('Probe leakage')
                reg=task.startswith('E40')
                est=make_pipeline(StandardScaler(),Ridge(alpha=10) if reg else RidgeClassifier(alpha=10,class_weight='balanced'))
                est.fit(xx[tr],yy[tr]); pred=est.predict(xx[te])
                value=mean_absolute_error(yy[te],pred) if reg else accuracy_score(yy[te],pred)
                rows.append(dict(task=task,layer=i+1,fold=fold,metric='log-duration MAE' if reg else 'accuracy',value=value,n_test_recordings=len(te),n_test_speakers=len(set(gg[te])),speaker_overlap=overlap,unit='recording; descriptive, clustered by speaker'))
    write_csv(DEST/'representation_probes.csv',pd.DataFrame(rows));write_csv(DEST/'cka.csv',pd.DataFrame(cka))


def holm(p):
    p=np.asarray(p,float); order=np.argsort(p); q=np.empty(len(p))
    q[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return q


def locked_predictions(model,setting):
    lock=read_json(OUT/'metrics'/model/(setting+'.json')); p=OUT/lock['predictions']
    if sha256(p)!=lock['prediction_sha256']: raise ValueError('Prediction integrity failed')
    return pd.read_csv(p)


def statistics():
    # Association test only for independently locked cross-corpus predictions.
    # Permute the target labels by physical speaker, one permutation shared by all seeds.
    rows=[]; precision=[]; pair=[]
    for setting in SETTINGS:
        data={model:locked_predictions(model,setting) for model in MODELS}
        for model,p in data.items():
            for seed,g in p.groupby('seed'):
                for label in [0,1]:
                    h=g[g.label==label]; correct=int(((h.probability>=h.threshold)==label).sum())
                    ci=binomtest(correct,len(h)).proportion_ci(confidence_level=.95)
                    precision.append(dict(setting=setting,model=model,seed=seed,label=label,n=len(h),correct=correct,lower=ci.low,upper=ci.high))
            if setting in ['E02','E04']:
                t=p.pivot(index='speaker',columns='seed',values='probability'); y=p.groupby('speaker').label.first().loc[t.index].to_numpy()
                ranks=t.rank(axis=0,method='average').to_numpy()
                n1=y.sum();n0=len(y)-n1
                auc=lambda lab:float(((lab@ranks-n1*(n1+1)/2)/(n1*n0)).mean())
                obs=auc(y);rng=np.random.default_rng(20261223)
                perm=np.stack([rng.permutation(y) for _ in range(9999)])
                vals=((perm@ranks-n1*(n1+1)/2)/(n1*n0)).mean(axis=1)
                pv=(1+np.sum(np.abs(vals-.5)>=abs(obs-.5)-1e-12))/(len(vals)+1)
                rows.append(dict(setting=setting,model=model,mean_auc=obs,permutation_p=pv,draws=len(vals),n_speakers=len(y),null='exchangeable target speaker labels; association not model superiority'))
            if model!='M01_mean_common': pair.append(dict(setting=setting,reference=model,comparison='M01_mean_common',**paired_auc(p,data['M01_mean_common'])))
    q=pd.DataFrame(rows);q['holm_p']=holm(q.permutation_p);q['family']='8 exploratory cross-corpus association tests'
    write_csv(DEST/'permutation_holm.csv',q);write_csv(DEST/'precision.csv',pd.DataFrame(precision));write_csv(DEST/'paired_comparisons.csv',pd.DataFrame(pair))


def main():
    d,arrays=get_data();y=d.groupby('speaker').label.first();splits=read_json(HERE/'splits/partitions.json')
    full=pd.read_csv(OUT/'private/wavlm_speaker_mean.csv').set_index('speaker')
    statistics();print('statistics complete',flush=True)
    probes(d,arrays);print('representation probes complete',flush=True)
    metadata_and_size(d,arrays,y,splits,full);print('metadata, learning curves and balanced training complete',flush=True)
    matching(d,arrays,y,splits,full)
    write_json(DEST/'audit.json',dict(manifest_sha256=sha256(OUT/'private/recordings_enriched.csv'),splits_sha256=sha256(HERE/'splits/partitions.json'),code_sha256=sha256(__file__),scope='exploratory; cached WavLM last four layers and baseline features; no target label selection'))
if __name__=='__main__': main()
