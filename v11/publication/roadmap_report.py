"""Publication-style aggregate figures for the added exploratory studies."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/v11-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from v11.core import OUT,write_csv,write_json,sha256
ROOT=OUT/'statistics';DEST=OUT/'publication'
COLORS=['#176D81','#D58A43','#6E6E9B','#447D50']
def save(fig,name,data):
    DEST.mkdir(parents=True,exist_ok=True);write_csv(DEST/(name+'.csv'),data)
    fig.savefig(DEST/(name+'.pdf'),bbox_inches='tight');fig.savefig(DEST/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
def main():
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
    d=pd.read_csv(ROOT/'roadmap_cached/matching_metrics.csv')
    names={'E31_prompt_exact':'Shared prompts','E34_joint_array':'Prompt + array + count','E34_joint_head':'Prompt + head + count','E33_equal_count':'50 recordings each','E35_duration_histogram':'Equal duration histogram','E20_overlap':'Duration overlap','E32_mic_array':'Array only','E32_mic_head':'Head only'}
    a=d[(d.model=='M01_mean_common') & d.condition.isin(names)].groupby(['condition','setting']).roc_auc.mean().reset_index()
    q=a.pivot(index='condition',columns='setting',values='roc_auc').reindex(names)
    fig,ax=plt.subplots(figsize=(7.3,4.6));im=ax.imshow(q,vmin=.5,vmax=1,cmap='YlGnBu',aspect='auto')
    ax.set_xticks(range(4),q.columns);ax.set_yticks(range(len(q)),[names[x] for x in q.index])
    for i in range(len(q)):
        for j in range(4):
            x=q.iloc[i,j];ax.text(j,i,'—' if pd.isna(x) else f'{x:.2f}',ha='center',va='center',color='white' if x>.82 else '#222')
    ax.set_title('WavLM: matched diagnostic subsets (mean speaker AUC)');fig.colorbar(im,ax=ax,shrink=.75,label='ROC-AUC')
    save(fig,'fig14_roadmap_matching',a)
    d=pd.read_csv(ROOT/'roadmap_audio/acoustic/artifact_controls.csv')
    fig,axes=plt.subplots(2,2,figsize=(8,6),sharey=True)
    for ax,(setting,g) in zip(axes.ravel(),d.groupby('setting')):
        x=np.arange(len(g));ax.bar(x-.19,g.mean_abs_effect,.38,color=COLORS[0],label='Rate change');ax.bar(x+.19,g.mean_abs_roundtrip,.38,color=COLORS[1],label='Round trip')
        ax.set_xticks(x,[f'{m.upper()}\n{r:g}×' for m,r in zip(g.algorithm,g.rate)]);ax.set_title(setting);ax.grid(axis='y',alpha=.2)
    axes[0,0].set_ylabel('Mean |Δ probability|');axes[1,0].set_ylabel('Mean |Δ probability|');axes[0,0].legend(frameon=False);fig.suptitle('Acoustic pilot: time-stretch effects vs processing controls');fig.tight_layout()
    save(fig,'fig15_roadmap_artifact_controls',d)
    d=pd.read_csv(ROOT/'roadmap_audio/acoustic/mitigation_metrics.csv')
    d=d[d.condition.isin(['identity','E24_pad_1','E58_noise_10','E27_lowpass_3000'])].groupby(['setting','training','condition']).roc_auc.mean().reset_index()
    arms=['E51_control','E49_silence_augmentation','E50_noise_channel_augmentation','E51_duration_adversary','E52_combined']
    conditions=['identity','E24_pad_1','E58_noise_10','E27_lowpass_3000']
    fig,axes=plt.subplots(2,2,figsize=(9,7),sharey=True)
    for ax,(setting,g) in zip(axes.ravel(),d.groupby('setting')):
        x=np.arange(len(arms))
        for j,c in enumerate(conditions):
            y=g[g.condition==c].set_index('training').roc_auc.reindex(arms);ax.bar(x+(j-1.5)*.18,y,.18,color=COLORS[j],label=['Clean','Pad +1 s','Noise 10 dB','Low-pass'][j])
        ax.set_xticks(x,['Control','Silence','Noise +\nchannel','Adversary','Combined'],fontsize=9);ax.set_ylim(0,1.02);ax.set_title(setting);ax.grid(axis='y',alpha=.2)
    axes[0,0].set_ylabel('Mean speaker AUC');axes[1,0].set_ylabel('Mean speaker AUC');fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False);fig.suptitle('Acoustic pilot: matched mitigation arms');fig.tight_layout(rect=(0,.07,1,.95))
    save(fig,'fig16_roadmap_mitigation',d)
    d=pd.read_csv(ROOT/'roadmap_layers/M01_all_layers.csv')
    a=d.groupby(['layer','task']).value.mean().reset_index()
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for j,t in enumerate(['diagnosis','corpus','microphone']):
        z=a[a.task==t];axes[0].plot(z.layer,z.value,marker='o',ms=3,label=t.title(),color=COLORS[j])
    axes[0].set_ylabel('Mean held-out recording accuracy');axes[0].set_ylim(0,1.02);axes[0].legend(frameon=False,fontsize=9);z=a[a.task=='duration'];axes[1].plot(z.layer,z.value,marker='o',ms=3,color=COLORS[0]);axes[1].set_ylabel('Mean log-duration MAE')
    for ax in axes:ax.set_xlabel('WavLM transformer layer');ax.set_xticks(range(1,13));ax.grid(alpha=.2)
    fig.suptitle('Fresh real-weight WavLM layer probes (86 recordings; grouped folds)');fig.tight_layout()
    save(fig,'fig17_roadmap_all_layers',a)
    d=pd.read_csv(ROOT/'roadmap_cached/training_size.csv')
    a=d.groupby(['model','setting','fraction']).roc_auc.mean().reset_index()
    fig,axes=plt.subplots(1,2,figsize=(8,3.5),sharey=True)
    for ax,(model,g) in zip(axes,a.groupby('model')):
        for j,(setting,h) in enumerate(g.groupby('setting')):
            ax.plot(h.fraction*100,h.roc_auc,marker='o',label=setting,color=COLORS[j])
        ax.set(title='WavLM' if model=='M01_mean_common' else 'Duration only',xlabel='Requested source fraction (%)',ylim=(0,1.02),xticks=[50,75,100]);ax.grid(alpha=.2)
    axes[0].set_ylabel('Mean speaker AUC');axes[1].legend(frameon=False,ncol=2);fig.suptitle('Source training-size sensitivity');fig.tight_layout()
    save(fig,'fig18_roadmap_training_size',a)
    names=['fig14_roadmap_matching','fig15_roadmap_artifact_controls','fig16_roadmap_mitigation','fig17_roadmap_all_layers','fig18_roadmap_training_size']
    write_json(DEST/'roadmap_traceability.json',dict(figures={n:{ext:sha256(DEST/(n+'.'+ext)) for ext in ['csv','png','pdf']} for n in names}))
if __name__=='__main__':main()
