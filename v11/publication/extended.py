"""Additional plots from executed exploratory analyses."""
import pandas as pd,numpy as np
from v11.publication.report import plt,save,LABELS
from v11.core import OUT,write_json,read_json,sha256
def main():
    trace={}
    d=pd.read_csv(OUT/"statistics/duration_projection.csv")
    g=d[d.stage=="pre"].groupby(["setting","layer"],as_index=False).mean(numeric_only=True)
    fig,axs=plt.subplots(1,2,figsize=(9,3.8))
    for s,h in g[g.layer!="all"].groupby("setting"):
        h=h.sort_values("layer"); axs[0].plot(range(1,5),h.duration_spearman,marker="o",label=LABELS[s])
    axs[0].set(xlabel="Position in last four layers",ylabel="Mean duration Spearman correlation",xticks=range(1,5),ylim=(-1,1)); axs[0].legend(fontsize=8)
    a=d[d.layer=="all"].groupby(["setting","stage"]).roc_auc.mean().unstack()
    y=np.arange(len(a)); axs[1].barh(y-.18,a.pre,height=.36,label="Before",color="#225ea8"); axs[1].barh(y+.18,a.post,height=.36,label="After",color="#d95f0e"); axs[1].set(yticks=y,yticklabels=[LABELS[k] for k in a.index],xlim=(0,1),xlabel="Mean dysarthria ROC-AUC"); axs[1].legend(fontsize=8)
    save(fig,"fig07_duration_projection",d,trace)
    d=pd.read_csv(OUT/"statistics/incremental_auc.csv")
    fig,ax=plt.subplots(figsize=(8,4)); y=np.arange(len(d)); ax.errorbar(d.delta,y,xerr=[d.delta-d.lower,d.upper-d.delta],fmt="o",capsize=3,color="#225ea8"); ax.axvline(0,color="grey",ls="--"); ax.set_yticks(y,[f"{r.baseline} | {LABELS[r.setting]}" for r in d.itertuples()]); ax.set_xlabel("Joint features − cue baseline ROC-AUC (95% speaker bootstrap CI)"); ax.invert_yaxis()
    save(fig,"fig08_incremental_value",d,trace)
    d=pd.read_csv(OUT/"statistics/utterance_split_diagnostic.csv")
    a=d.groupby(["corpus","mode"]).roc_auc.mean().unstack()
    fig,ax=plt.subplots(figsize=(6.6,3.5)); x=np.arange(len(a)); ax.bar(x-.2,a.random_utterance_diagnostic,width=.4,label="Random utterance (speaker overlap)",color="#d95f0e"); ax.bar(x+.2,a.speaker_disjoint,width=.4,label="Speaker-disjoint",color="#225ea8")
    ax.set(xticks=x,xticklabels=a.index,ylim=(0,1.06),ylabel="Recording-level ROC-AUC"); ax.legend(fontsize=8); save(fig,"fig09_split_leakage",d,trace)
    d=pd.read_csv(OUT/"statistics/failure_agreement.csv")
    fig,axes=plt.subplots(1,4,figsize=(12,3))
    for ax,s in zip(axes,LABELS):
        a=d[d.setting==s].groupby(["model_a","model_b"]).failure_agreement.mean().unstack()
        im=ax.imshow(a,vmin=0,vmax=1,cmap="Blues"); ax.set(xticks=range(len(a)),xticklabels=[m.replace("M01_mean_common","M01") for m in a.columns],yticks=range(len(a)),yticklabels=[m.replace("M01_mean_common","M01") for m in a.index],title=LABELS[s])
        for i in range(len(a)):
            for j in range(len(a)): ax.text(j,i,f"{a.iloc[i,j]:.2f}",ha="center",va="center",color="white" if a.iloc[i,j]>.6 else "black",fontsize=8)
    fig.colorbar(im,ax=axes.tolist(),label="Mean error agreement",shrink=.75); save(fig,"fig10_failure_agreement",d,trace)
    d=pd.read_csv(OUT/"statistics/intelligibility_errors.csv")
    if len(d):
        a=d.groupby(["model","setting","intelligibility_group"],as_index=False).mean(numeric_only=True)
        fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True)
        for ax,s in zip(axes,["E02","E03"]):
            h=a[a.setting==s].pivot(index="intelligibility_group",columns="model",values="sensitivity"); h.plot.bar(ax=ax,legend=False,ylim=(0,1),rot=25); ax.set(title=LABELS[s],xlabel="",ylabel="Mean sensitivity")
        axes[1].legend(fontsize=7); save(fig,"fig11_intelligibility",d,trace)
    if (OUT/"statistics/padding_metrics.csv").exists():
        d=pd.read_csv(OUT/"statistics/padding_metrics.csv")
        ci=pd.read_csv(OUT/"statistics/padding_logit_ci.csv")
        a=d.groupby(["corpus","extra_silence_seconds"],as_index=False).roc_auc.mean()
        fig,axes=plt.subplots(1,2,figsize=(8,3.6))
        for corpus,h in a.groupby("corpus"):
            axes[0].plot(h.extra_silence_seconds,h.roc_auc,marker="o",label=corpus)
        axes[0].set(xlabel="Added zero padding (s)",ylabel="Mean speaker ROC-AUC",ylim=(0,1.02)); axes[0].legend()
        for j,(corpus,h) in enumerate(ci.groupby("corpus")):
            axes[1].errorbar(h.extra_silence_seconds+(j-.5)*.05,h.mean_logit_shift,yerr=[h.mean_logit_shift-h.lower,h.upper-h.mean_logit_shift],fmt="o-",capsize=3,label=corpus)
        axes[1].axhline(0,color="grey",ls="--"); axes[1].set(xlabel="Added zero padding (s)",ylabel="Paired mean logit shift (95% CI)"); axes[1].legend()
        save(fig,"fig12_padding_dose",d.merge(ci,on=["corpus","extra_silence_seconds"],how="left"),trace)
    if (OUT/"statistics/recording_budget.csv").exists():
        d=pd.read_csv(OUT/"statistics/recording_budget.csv"); a=d.groupby(["setting","budget"],as_index=False).roc_auc.mean()
        fig,ax=plt.subplots(figsize=(7,4))
        for s,h in a.groupby("setting"): ax.plot(h.budget,h.roc_auc,marker="o",label=LABELS[s])
        ax.set(xlabel="Recordings per test speaker",ylabel="Mean speaker ROC-AUC",xticks=[1,5,10,20,50],ylim=(0,1.02)); ax.legend()
        save(fig,"fig13_recording_budgets",d,trace)
    write_json(OUT/"publication/extended_traceability.json",dict(figures=trace,inputs={p.name:sha256(p) for p in (OUT/"statistics").glob("*.csv")}))
if __name__=="__main__": main()
