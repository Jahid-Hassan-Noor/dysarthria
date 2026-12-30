"""Speaker-level metrics and paired stratified physical-speaker bootstrap."""
import numpy as np,pandas as pd
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,roc_auc_score,average_precision_score,precision_score,f1_score,brier_score_loss,log_loss)
def threshold(y,p,minimum=.9):
    y=np.asarray(y); p=np.asarray(p)
    if set(y)!={0,1} or not np.isfinite(p).all(): raise ValueError("Invalid threshold inputs")
    return float(max(((np.mean(p[y==0]<t),t) for t in np.r_[np.nextafter(p.min(),-np.inf),np.unique(p)] if np.mean(p[y==1]>=t)+1e-12>=minimum))[1])
def metrics(y,p,t):
    y=np.asarray(y,dtype=int); p=np.asarray(p); pred=(p>=t).astype(int)
    if set(y)!={0,1} or not np.isfinite(p).all() or np.any((p<0)|(p>1)): raise ValueError("Invalid probability/cohort")
    bins=np.minimum((p*10).astype(int),9)
    ece=sum(np.mean(bins==b)*abs(y[bins==b].mean()-p[bins==b].mean()) for b in np.unique(bins))
    return dict(accuracy=accuracy_score(y,pred),balanced_accuracy=balanced_accuracy_score(y,pred),roc_auc=roc_auc_score(y,p),pr_auc=average_precision_score(y,p),sensitivity=float(pred[y==1].mean()),specificity=float(1-pred[y==0].mean()),precision=precision_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),macro_f1=f1_score(y,pred,average="macro",zero_division=0),brier=brier_score_loss(y,p),ece=float(ece),log_loss=log_loss(y,p,labels=[0,1]),n_speakers=len(y))
def paired_auc(a,b,draws=2000,seed=20261122):
    keys=["seed","speaker"]
    if a.duplicated(keys).any() or b.duplicated(keys).any(): raise ValueError("Duplicate speaker/seed")
    j=a.merge(b,on=keys,validate="one_to_one",suffixes=("_a","_b"))
    if len(j)!=len(a) or len(j)!=len(b) or not (j.label_a==j.label_b).all(): raise ValueError("Mismatched pairs")
    labels=j.groupby("speaker").label_a.first()
    if (j.groupby("speaker").label_a.nunique()>1).any(): raise ValueError("Label inconsistency")
    pos=labels[labels==1].index; neg=labels[labels==0].index
    if not len(pos) or not len(neg): raise ValueError("Both diagnoses required")
    def grid(col):
        p=j.pivot(index="seed",columns="speaker",values=col)
        if p.isna().any().any(): raise ValueError("Incomplete repeated cohort")
        d=p[pos].to_numpy()[:,:,None]-p[neg].to_numpy()[:,None,:]
        return ((d>0)+.5*(d==0)).mean(axis=0)
    delta=grid("probability_b")-grid("probability_a")
    rng=np.random.default_rng(seed)
    ix=rng.integers(len(pos),size=(draws,len(pos))); iy=rng.integers(len(neg),size=(draws,len(neg)))
    boot=delta[ix[:,:,None],iy[:,None,:]].mean(axis=(1,2))
    return dict(delta=float(delta.mean()),lower=float(np.quantile(boot,.025)),upper=float(np.quantile(boot,.975)),n_speakers=len(labels),draws=draws)
