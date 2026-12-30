"""Expand locally available baseline diagnostics and recording budgets."""
import hashlib
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from v11.core import HERE,OUT,CONFIG,read_json,write_json,write_csv,sha256
from v11.evaluation.roadmap_cached import get_data,eval_locked,summarize,locked_predictions
from v11.baselines.features import features
from v11.splits.protocol import partition
from v11.training.nested import fit_fold,SETTINGS
DEST=OUT/'statistics'/'roadmap_baselines';PRIVATE=OUT/'private'/'roadmap_baselines'
def main():
    d,arrays=get_data();y=d.groupby('speaker').label.first();splits=read_json(HERE/'splits/partitions.json')
    model_features=features(d);models=['M12','M13','M14']
    # E06 comparison on identical 30 recordings per speaker, intentionally overlapping arm.
    sample=d.sort_values('rank').groupby('speaker').head(30)
    vectors=np.stack([arrays[r.dataset][r.cache_row,-1] for r in sample.itertuples()])
    sample=sample.reset_index(drop=True);cols=[f'mfcc{i}_{s}' for i in range(13) for s in ['mean','std']]
    cues=['raw_duration','silence_ratio','rms_energy','peak_amplitude','active_speech_duration']
    rows=[]
    for corpus,g in sample.groupby('dataset'):
        for name,X in [('M01_last_layer',vectors[g.index]),('M12_MFCC',g[cols].to_numpy()),('M14_cues',g[cues].to_numpy()),('M13_duration',g[['raw_duration']].to_numpy())]:
            yy=g.label.to_numpy();sp=g.speaker.to_numpy()
            for seed in CONFIG['seeds']:
                for mode,split in [('random_recording_diagnostic',StratifiedKFold(5,shuffle=True,random_state=seed)),('speaker_disjoint',StratifiedGroupKFold(5,shuffle=True,random_state=seed))]:
                    p=np.zeros(len(g));over=[]
                    for tr,te in split.split(X,yy,sp):
                        over.append(len(set(sp[tr])&set(sp[te])))
                        if mode=='speaker_disjoint' and over[-1]:raise ValueError('Leakage')
                        m=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',solver='liblinear')).fit(X[tr],yy[tr]);p[te]=m.predict_proba(X[te])[:,1]
                    rows.append(dict(corpus=corpus,model=name,seed=seed,mode=mode,n_recordings=len(g),n_speakers=g.speaker.nunique(),max_overlapping_speakers=max(over),recording_auc=roc_auc_score(yy,p)))
    write_csv(DEST/'split_diagnostic.csv',pd.DataFrame(rows))
    # E07 on available raw descriptor variants not already covered by V11 LOSO.
    preds=[]
    for name in ['E10','E11','E12','E13','E13_strict','E16','E36','E38']:
        x=model_features[name]
        for corpus,g in d.groupby('dataset'):
            ids=sorted(g.speaker.unique())
            for seed in CONFIG['seeds']:
                for i,test in enumerate(ids):
                    tr=[s for s in ids if s!=test]
                    p,_=fit_fold(x,y,tr,[test],partition(tr,y.to_dict(),seed,3),seed,i,'LOSO')
                    preds.append(p.assign(model=name,setting=corpus,condition='LOSO'))
    write_csv(DEST/'additional_loso.csv',summarize(pd.concat(preds),['model','setting','seed','condition']))
    # E56 test-only recording budget, same deterministic selection as M01 budget stage.
    preds=[]
    for seed in CONFIG['seeds']:
        q=d.copy();q['budget_rank']=q.source_id.map(lambda s:hashlib.sha256(f'v11-budget:{seed}:{s}'.encode()).hexdigest())
        q=q.sort_values('budget_rank')
        for k in [1,5,10,20,50]:
            part=q.groupby('speaker').head(k).copy();part['recording_count']=part.groupby('speaker').recording_id.transform('size')
            lx=features(part)
            for name in models:
                tr=model_features[name];te=lx[name].reindex(columns=tr.columns)
                for setting in SETTINGS:
                    p=eval_locked(tr,te,y,splits,setting,'E56',seed)
                    preds.append(p.assign(model=name,setting=setting,budget=k))
    p=pd.concat(preds);write_csv(PRIVATE/'budget_predictions.csv',p);write_csv(DEST/'additional_budgets.csv',summarize(p,['model','setting','budget','seed']))
    # Sex/diagnosis balanced diagnostic subset (explicit target-label-informed scoring only).
    m=d.groupby('speaker')[['dataset','sex','label']].first();out=[];coverage=[]
    for corpus,h in m.groupby('dataset'):
        counts=h.groupby(['sex','label']).size()
        if len(counts)!=4 or counts.min()<1:
            coverage.append(dict(dataset=corpus,status='blocked: all sex-by-diagnosis cells required'));continue
        k=int(counts.min());ids=[]
        for _,g in h.groupby(['sex','label']):
            ids.extend(sorted(g.index,key=lambda s:hashlib.sha256(('v11-sex:'+s).encode()).hexdigest())[:k])
        coverage.append(dict(dataset=corpus,status='diagnostic; target-label-informed subset only',n_speakers=len(ids),per_cell=k))
        for setting,(_,target) in SETTINGS.items():
            if target!=corpus:continue
            for name in ['M01_mean_common',*models]:
                p=locked_predictions(name,setting);out.append(p[p.speaker.isin(ids)].assign(model=name,setting=setting,condition='sex_diagnosis_balanced'))
    if out:write_csv(DEST/'sex_balanced.csv',summarize(pd.concat(out),['model','setting','seed','condition']))
    write_csv(DEST/'sex_balanced_coverage.csv',pd.DataFrame(coverage))
    write_json(DEST/'audit.json',dict(code=sha256(__file__),splits=sha256(HERE/'splits/partitions.json'),scope='existing cached baseline models; exploratory recording-level split warning, LOSO, test-only budgets and label-informed diagnostic subset'))
if __name__=='__main__':main()
