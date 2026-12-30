"""Generate figures from verified prediction artifacts and save numerical sources."""
import os
os.environ.setdefault("MPLCONFIGDIR",str(__import__("pathlib").Path(__file__).resolve().parents[1]/"outputs/cache/mpl"))
import numpy as np,pandas as pd,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve
from v11.core import OUT,CONFIG,sha256,read_json,write_json,write_csv,atomic
from v11.statistics.metrics import metrics,paired_auc
LABELS={"E01":"TORGO → TORGO","E02":"TORGO → UA","E03":"UA → UA","E04":"UA → TORGO"}
NAMES={"M01_mean_common":"WavLM Base (mean + logistic)","M12":"MFCC","M13":"Duration","M14":"Combined descriptors","E10":"Recording count","E11":"Silence ratio (proxy)","E12":"Energy / amplitude","E13":"Spectral + zero crossing","E13_strict":"Spectral only","E16":"Sex only","E36":"Active duration (proxy)","E38":"Preprocessed duration"}
def save(fig,name,source,trace):
    d=OUT/"publication"; write_csv(d/f"{name}.csv",source)
    for ext in ["png","pdf"]:
        p=d/f"{name}.{ext}"; atomic(p,lambda t:fig.savefig(t,dpi=300,bbox_inches="tight"))
    plt.close(fig)
    trace[name]={e:sha256(d/f"{name}.{e}") for e in ["csv","pdf","png"]}
def load_results():
    scores={}; frames=[]
    for folder in sorted((OUT/"metrics").iterdir()):
        for path in sorted(folder.glob("E*.json")):
            a=read_json(path); f=OUT/a["predictions"]
            if not a["validated"] or sha256(f)!=a["prediction_sha256"]: raise ValueError("Unverified prediction")
            g=pd.read_csv(f); model,setting=folder.name,path.stem
            scores[(model,setting)]=g
            for seed,h in g.groupby("seed"): frames.append(dict(model=model,setting=setting,seed=seed,**metrics(h.label,h.probability,h.threshold)))
    return scores,pd.DataFrame(frames)
def run():
    scores,metrics_df=load_results(); trace={}
    write_csv(OUT/"publication/per_seed_metrics.csv",metrics_df)
    avg=metrics_df.groupby(["model","setting"],as_index=False).mean(numeric_only=True).drop(columns="seed")
    write_csv(OUT/"publication/benchmark_mean.csv",avg)
    keep=avg[avg.model.isin(NAMES)]
    a=keep.pivot(index="model",columns="setting",values="roc_auc").reindex(index=list(NAMES),columns=list(LABELS))
    fig,ax=plt.subplots(figsize=(8.8,5.7)); im=ax.imshow(a,vmin=0,vmax=1,cmap="viridis",aspect="auto")
    ax.set_xticks(range(4),list(LABELS.values()),rotation=22,ha="right"); ax.set_yticks(range(len(a)),[NAMES[i] for i in a.index])
    for i in range(len(a)):
        for j in range(4):
            z=a.iloc[i,j]
            if np.isfinite(z): ax.text(j,i,f"{z:.3f}",ha="center",va="center",color="black" if z>.7 else "white",fontsize=10)
    fig.colorbar(im,ax=ax,label="Mean ROC-AUC"); ax.set_title("Five-seed physical-speaker benchmark")
    save(fig,"fig01_four_settings",keep,trace)
    paired=[]
    for setting in LABELS:
        for baseline in ["M13","M14","M12","E11","E38"]:
            if (baseline,setting) in scores and ("M01_mean_common",setting) in scores:
                z=paired_auc(scores[(baseline,setting)],scores[("M01_mean_common",setting)],CONFIG["bootstrap_draws"],CONFIG["bootstrap_seed"])
                paired.append(dict(setting=setting,reference=baseline,comparison="M01_mean_common",**z))
    pair=pd.DataFrame(paired); write_csv(OUT/"statistics/paired_auc.csv",pair)
    g=pair[pair.reference=="M13"]
    fig,ax=plt.subplots(figsize=(7,3)); y=np.arange(len(g)); ax.errorbar(g.delta,y,xerr=[g.delta-g.lower,g.upper-g.delta],fmt="o",color="#215f79",capsize=4)
    ax.axvline(0,color="grey",ls="--"); ax.set_yticks(y,[LABELS[s] for s in g.setting]); ax.set_xlabel("WavLM mean − duration ROC-AUC (95% speaker bootstrap CI)"); ax.invert_yaxis()
    save(fig,"fig02_paired_duration",g,trace)
    # Per-seed empirical curve coordinates with labels, not pooled independent ROC.
    curves=[]; rel=[]; risk=[]
    for model in ["M01_mean_common","M13","M12","M14"]:
        for setting in LABELS:
            if (model,setting) not in scores: continue
            for seed,g in scores[(model,setting)].groupby("seed"):
                fp,tp,_=roc_curve(g.label,g.probability); prec,rec,_=precision_recall_curve(g.label,g.probability)
                curves.extend(dict(model=model,setting=setting,seed=seed,curve=kind,x=x,y=y) for kind,X,Y in [("ROC",fp,tp),("PR",rec,prec)] for x,y in zip(X,Y))
                bins=np.minimum((g.probability*10).astype(int),9)
                for b,h in g.groupby(bins):
                    rel.append(dict(model=model,setting=setting,seed=seed,bin=b,n=len(h),mean_probability=h.probability.mean(),fraction_positive=h.label.mean()))
                h=g.assign(margin=abs(g.probability-g.threshold),error=((g.probability>=g.threshold).astype(int)!=g.label).astype(int)).sort_values(["margin","speaker"],ascending=[False,True])
                for m in range(1,len(h)+1): risk.append(dict(model=model,setting=setting,seed=seed,coverage=m/len(h),risk=h.error.iloc[:m].mean()))
    c=pd.DataFrame(curves); r=pd.DataFrame(rel); k=pd.DataFrame(risk)
    for name,table in [("roc_pr",c),("reliability",r),("risk_coverage",k)]: write_csv(OUT/"publication"/f"{name}_source.csv",table)
    fig,axes=plt.subplots(2,4,figsize=(12,5.8),sharex=True,sharey=True)
    colors={"M01_mean_common":"#225ea8","M13":"#d95f0e","M12":"#238b45","M14":"#756bb1"}
    for j,s in enumerate(LABELS):
        for i,kind in enumerate(["ROC","PR"]):
            a=axes[i,j]
            for (model,seed),g in c[(c.setting==s)&(c.curve==kind)].groupby(["model","seed"]):
                a.plot(g.x,g.y,color=colors[model],alpha=.45,lw=1,label=NAMES[model] if seed==42 and j==0 and i==0 else None)
            if i==0:a.set_title(LABELS[s])
            a.set_xlim(0,1);a.set_ylim(0,1.02);a.set_xlabel("FPR" if kind=="ROC" else "Recall")
            if j==0:a.set_ylabel("Sensitivity" if kind=="ROC" else "Precision")
    fig.legend(loc="upper center",bbox_to_anchor=(.5,1.02),ncol=4,fontsize=9)
    save(fig,"fig03_roc_pr",c,trace)
    for name,table,x,y,xlabel,ylabel in [("fig04_reliability",r,"mean_probability","fraction_positive","Mean score","Positive fraction"),("fig05_risk_coverage",k,"coverage","risk","Coverage","Error rate")]:
        fig,axes=plt.subplots(1,4,figsize=(12,3),sharex=True,sharey=True)
        for ax,s in zip(axes,LABELS):
            for (m,seed),g in table[table.setting==s].groupby(["model","seed"]):
                ax.plot(g[x],g[y],color=colors[m],alpha=.4,lw=1)
            if "reliability" in name: ax.plot([0,1],[0,1],ls="--",color="grey",lw=.8)
            ax.set(xlim=(0,1),ylim=(0,1),title=LABELS[s],xlabel=xlabel)
        axes[0].set_ylabel(ylabel)
        save(fig,name,table,trace)
    layer=avg[avg.model.str.startswith("E41_")].copy()
    if not layer.empty:
        fig,ax=plt.subplots(figsize=(7,4))
        for s,g in layer.groupby("setting"): ax.plot(range(1,5),g.sort_values("model").roc_auc,marker="o",label=LABELS[s])
        ax.set(xticks=range(1,5),xlabel="Layer position within last four WavLM layers",ylabel="Mean speaker ROC-AUC",ylim=(0,1.02)); ax.legend()
        save(fig,"fig06_last_four_layer_probe",layer,trace)
    write_json(OUT/"publication/traceability.json",dict(figures=trace,metric_table_sha256=sha256(OUT/"publication/per_seed_metrics.csv"),prediction_outputs={m+"/"+s:sha256(OUT/read_json(OUT/"metrics"/m/f"{s}.json")["predictions"]) for m,s in scores}))
if __name__=="__main__": run()
