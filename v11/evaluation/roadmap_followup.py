"""Additional locked-score analyses, calibration, pooling, and label-gated tests."""
import numpy as np,pandas as pd
from scipy.special import expit,softmax
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from v11.core import HERE,ROOT,OUT,CONFIG,read_json,write_json,write_csv,sha256
from v11.evaluation.roadmap_cached import get_data,folds,locked_predictions,summarize
from v11.statistics.metrics import threshold,metrics,paired_auc
from v11.training.nested import SETTINGS
DEST=OUT/'statistics'/'roadmap_followup'; PRIVATE=OUT/'private'/'roadmap_followup'
COMPARATORS=['M01_mean_common','M12','M13','M14']


def calibration():
    result=[];abstain=[];seed_stability=[];pair=[];precision=[]
    labels=pd.read_csv(OUT/'private/recordings.csv',usecols=['speaker','label']).drop_duplicates().set_index('speaker').label
    for setting in SETTINGS:
        for model in COMPARATORS:
            lock=read_json(OUT/'metrics'/model/(setting+'.json')); base=OUT/lock['predictions']
            p=locked_predictions(model,setting)
            for (seed,fold),g in p.groupby(['seed','fold']):
                a=read_json(base.parent/f'{seed}_{fold}.json')
                inner=pd.DataFrame(a['inner'])
                if set(inner.speaker)!=set(a['train']) or set(inner.speaker)&set(g.speaker):raise ValueError('Source calibration leakage')
                # Obtain source outcomes from verified manifest only.
                yy=labels.loc[inner.speaker].to_numpy()
                def logit(x):return np.log(np.clip(x,1e-6,1-1e-6)/np.clip(1-x,1e-6,1-1e-6))
                cal=LogisticRegression(C=1,solver='liblinear',random_state=42).fit(logit(inner.probability.to_numpy())[:,None],yy)
                calibrated=cal.predict_proba(logit(g.probability.to_numpy())[:,None])[:,1]
                t=cal.predict_proba(logit(np.array([a['threshold']]))[:,None])[0,1]
                if cal.coef_[0,0]<=0: # retain the locked model if source calibrator reverses ranking
                    calibrated=g.probability.to_numpy();t=a['threshold'];state='rejected_nonpositive_slope'
                else:state='source_inner_oof_platt'
                for arm,probs,th in [('raw',g.probability.to_numpy(),a['threshold']),('calibrated',calibrated,t)]:
                    result.extend(dict(model=model,setting=setting,seed=seed,fold=fold,speaker=s,label=int(y),probability=float(q),threshold=th,condition=arm,calibration_state=state) for s,y,q in zip(g.speaker,g.label,probs))
                # Source-only uncertainty thresholds; no target-based threshold tuning.
                src_dist=np.abs(inner.probability-a['threshold']);tgt_dist=np.abs(g.probability-a['threshold'])
                for quantile in [0,.1,.25,.5]:
                    cutoff=float(np.quantile(src_dist,quantile)); keep=tgt_dist>=cutoff
                    abstain.extend(dict(model=model,setting=setting,seed=seed,speaker=s,label=int(y),accepted=bool(k),error=bool((q>=a['threshold'])!=y),source_quantile=quantile) for s,y,q,k in zip(g.speaker,g.label,g.probability,keep))
            for seed,g in p.groupby('seed'):seed_stability.append(dict(model=model,setting=setting,seed=seed,**metrics(g.label,g.probability,g.threshold)))
        for name,a,b in [('E36_active_vs_raw','M13','E36'),('E38_preprocessed_vs_raw','M13','E38')]:
            pair.append(dict(setting=setting,comparison=name,**paired_auc(locked_predictions(a,setting),locked_predictions(b,setting))))
    q=pd.DataFrame(result);write_csv(PRIVATE/'calibration_predictions.csv',q);write_csv(DEST/'calibration.csv',summarize(q,['setting','model','seed','condition']))
    q=pd.DataFrame(abstain);write_csv(PRIVATE/'abstention.csv',q)
    rows=[]
    for keys,g in q.groupby(['model','setting','seed','source_quantile']):
        h=g[g.accepted];rows.append(dict(zip(['model','setting','seed','source_quantile'],keys),n_speakers=len(g),accepted=len(h),coverage=len(h)/len(g),selective_error=float(h.error.mean()) if len(h) else np.nan))
    write_csv(DEST/'source_locked_abstention.csv',pd.DataFrame(rows))
    a=pd.DataFrame(seed_stability)
    write_csv(DEST/'seed_stability.csv',a.groupby(['model','setting'])[['roc_auc','balanced_accuracy','sensitivity','specificity']].agg(['mean','std','min','max']).reset_index().set_axis(['model','setting']+[f'{m}_{s}' for m in ['roc_auc','balanced_accuracy','sensitivity','specificity'] for s in ['mean','std','min','max']],axis=1))
    write_csv(DEST/'duration_definition_pairs.csv',pd.DataFrame(pair))


def pooling_fit(bags,y,train,seed,attention):
    """Same sample and learned classifier, mean vs trainable recording attention.
    Source-only PCA/scaling limits dimensionality. Not the historic frame attention model.
    """
    a=np.stack([bags[s] for s in train]); n,b,h=a.shape
    scaler=StandardScaler().fit(a.reshape(-1,h))
    pca=PCA(n_components=min(8,n*b-1,h),random_state=seed,svd_solver='randomized').fit(scaler.transform(a.reshape(-1,h)))
    def transform(a):
        n,b,h=a.shape;return pca.transform(scaler.transform(a.reshape(-1,h))).reshape(n,b,-1)
    a=transform(a);scale=np.maximum(a.std((0,1)),1e-6);a=a/scale
    yy=y.loc[train].to_numpy();weights=np.where(yy==1,n/(2*sum(yy==1)),n/(2*sum(yy==0)))
    rng=np.random.default_rng(seed);w=rng.normal(0,.1,a.shape[-1]);v=np.zeros(a.shape[-1]);bias=0.
    for _ in range(80):
        alpha=softmax(a@v,axis=1) if attention else np.full((n,b),1/b)
        pooled=np.einsum('nb,nbh->nh',alpha,a);p=expit(pooled@w+bias);e=(p-yy)*weights/n
        gw=pooled.T@e
        if attention:
            dl=e[:,None]*alpha*np.einsum('nbh,h->nb',a-pooled[:,None,:],w)
            gv=np.einsum('nb,nbh->h',dl,a);v-=.05*(gv+.01*v)
        w-=.05*(gw+.01*w);bias-=.05*e.sum()
    def pred(ids):
        x=transform(np.stack([bags[s] for s in ids]))/scale
        alpha=softmax(x@v,axis=1) if attention else np.full(x.shape[:2],1/x.shape[1])
        return expit(np.einsum('nb,nbh->nh',alpha,x)@w+bias)
    return pred


def pooling():
    d,arrays=get_data();q=d.sort_values('rank').groupby('speaker').head(10)
    projection=np.random.default_rng(20261223).normal(size=(1536,64))/np.sqrt(64)
    bags={s:arrays[g.dataset.iloc[0]][g.cache_row.to_numpy(),-1,:]@projection for s,g in q.groupby('speaker')}
    y=d.groupby('speaker').label.first();splits=read_json(HERE/'splits/partitions.json');out=[]
    for setting in SETTINGS:
        for seed in CONFIG['seeds']:
            for f in folds(y,splits,setting,seed):
                for attention in [False,True]:
                    inn=[]
                    for i in f['inner']:
                        m=pooling_fit(bags,y,i['train'],seed,attention)
                        inn.extend(zip(i['validation'],m(i['validation'])))
                    ids,p=zip(*inn);t=threshold(y.loc[list(ids)],p)
                    m=pooling_fit(bags,y,f['train'],seed,attention)
                    out.extend(dict(setting=setting,seed=seed,speaker=s,label=int(y[s]),probability=float(q),threshold=t,condition='attention' if attention else 'mean') for s,q in zip(f['test'],m(f['test'])))
        print('pooling',setting,flush=True)
    a=pd.DataFrame(out);write_csv(PRIVATE/'pooling_predictions.csv',a);write_csv(DEST/'pooling.csv',summarize(a,['setting','condition','seed']))
    effects=[]
    for setting,g in a.groupby('setting'):
        effects.append(dict(setting=setting,**paired_auc(g[g.condition=='mean'],g[g.condition=='attention'])))
    write_csv(DEST/'pooling_paired.csv',pd.DataFrame(effects))


def historic_channels_and_padding():
    rows=[];a={}
    for ch in range(2,9):
        p=ROOT/'v10'/'outputs'/'external'/f'M{ch}_speaker_predictions.csv'
        d=pd.read_csv(p);d=d[d.model_arm=='speech_only'].rename(columns={'physical_speaker_id':'speaker'})
        if d.duplicated(['seed','speaker']).any():raise ValueError('Duplicate historic prediction')
        a[ch]=d
    r=a[3]
    for ch,g in a.items():
        j=r.merge(g,on=['seed','speaker'],validate='one_to_one',suffixes=('_ref','_ch'))
        if len(j)!=len(g) or not (j.label_ref==j.label_ch).all() or not (j.checkpoint_sha256_ref==j.checkpoint_sha256_ch).all() or not np.allclose(j.threshold_ref,j.threshold_ch):raise ValueError('Historic lock mismatch')
        # Some channels have fewer speakers. Use only their paired M3 cohort.
        common=r.merge(g[['seed','speaker']],on=['seed','speaker'],validate='one_to_one')
        rows.append(dict(channel='M'+str(ch),scope='historical locked V10 reanalysis; paired available speakers, not new extraction',reference_people=r.speaker.nunique(),**paired_auc(common,g),mean_absolute_probability_change=float(abs(j.probability_ref-j.probability_ch).mean())))
    write_csv(DEST/'historic_channel_pairs.csv',pd.DataFrame(rows))
    # Actual fresh WavLM padding intervention embeddings, already identity-checked.
    identity=pd.read_csv(OUT/'private/padding/identity_checks.csv')
    rows=[]
    for r in identity.itertuples():
        files=list((OUT/'private/padding'/r.corpus).glob('*/'+r.source_id+'.npz'))
        if len(files)!=1: raise ValueError('Ambiguous/missing padding feature')
        with np.load(files[0],allow_pickle=False) as z:
            v=z['features'];err=float(z['identity_error'])
            if err>.001:raise ValueError('Padding identity gate failed')
            for i,sec in enumerate([0,.5,1,2]):
                for layer in range(v.shape[1]):
                    b=v[0,layer];c=v[i,layer]
                    rows.append(dict(corpus=r.corpus,seconds=sec,layer=layer+1,relative_l2=float(np.linalg.norm(c-b)/max(np.linalg.norm(b),1e-12)),cosine=float(np.dot(c,b)/max(np.linalg.norm(c)*np.linalg.norm(b),1e-12))))
    write_csv(DEST/'wavlm_padding_displacement.csv',pd.DataFrame(rows).groupby(['corpus','seconds','layer'])[['relative_l2','cosine']].agg(['mean','median','count']).reset_index().set_axis(['corpus','seconds','layer']+[f'{m}_{s}' for m in ['relative_l2','cosine'] for s in ['mean','median','count']],axis=1))


def gated_clinical_and_equivalence():
    # Independent labels require explicit provenance and user-supplied verified mapping.
    p=HERE/'configs'/'verified_severity.csv'; status={}
    if p.exists():
        d=pd.read_csv(p)
        required={'speaker','severity','source','verified'}
        if not required.issubset(d) or d.speaker.duplicated().any() or not d.verified.astype(str).str.lower().eq('true').all() or d.source.isna().any() or d.severity.isna().any():raise ValueError('Severity labels require unique verified source records')
        rows=[]
        for setting in SETTINGS:
            for model in COMPARATORS:
                q=locked_predictions(model,setting).merge(d,on='speaker',validate='many_to_one').query('label==1')
                q['detected']=q.probability>=q.threshold
                for (seed,severity),g in q.groupby(['seed','severity']):
                    rows.append(dict(setting=setting,model=model,seed=seed,severity=severity,n=len(g),sensitivity=g.detected.mean()))
        if rows:write_csv(DEST/'verified_severity.csv',pd.DataFrame(rows));status['E63_E65']='verified mapping used; descriptive sensitivity only'
        else:status['E63_E65']='blocked: no aligned positive cases'
    else:status['E63_E65']='blocked: independent verified clinical severity mapping not supplied; intelligibility is not severity'
    e=HERE/'configs'/'equivalence_approved.json'
    if e.exists():
        plan=read_json(e);m=float(plan['auc_margin'])
        if not (0<m<1) or not plan.get('clinical_rationale') or not plan.get('approved_by') or not plan.get('approval_date'):raise ValueError('Approved clinical margin and rationale required')
        # Conservative criterion: existing 95% paired interval entirely inside margin;
        # explicitly not a formal TOST or independent prospective confirmation.
        a=pd.read_csv(OUT/'statistics'/'paired_auc.csv');a['margin']=m;a['interval_inside_margin']=(a.lower>-m)&(a.upper<m)
        write_csv(DEST/'equivalence_interval_check.csv',a);status['E77']='approved margin; descriptive conservative interval check, not TOST'
    else:status['E77']='blocked: clinically justified prespecified margin and approval required'
    write_json(DEST/'gates.json',status)

def main():
    calibration();print('calibration, abstention, seed stability and duration comparisons complete',flush=True)
    historic_channels_and_padding();gated_clinical_and_equivalence()
    pooling()
    write_json(DEST/'audit.json',dict(code_sha256=sha256(__file__),split_sha256=sha256(HERE/'splits/partitions.json'),scope='exploratory; source OOF calibration; matched mean and recording attention on fixed 10-recording bags; last-layer fixed random projection; historical channel prediction reanalysis'))
if __name__=='__main__':main()
