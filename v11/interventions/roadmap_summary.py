"""Paired diagnostic controls and feasible factorial contrasts for waveform pilot."""
import numpy as np,pandas as pd
from v11.core import OUT,write_csv,write_json,sha256
from v11.statistics.metrics import paired_auc
DEST=OUT/'statistics'/'roadmap_audio'
PRIVATE=OUT/'private'/'roadmap_audio'
def main(model='acoustic'):
    p=pd.read_csv(PRIVATE/model/'interventions.csv').query("training=='locked_clean'")
    d=pd.read_csv(PRIVATE/model/'diagnostics.csv')
    keys=['setting','seed','speaker']; wide=p.pivot(index=keys,columns='condition',values='probability')
    rows=[];mono=[];factorial=[];swaps=[]
    for setting,g in wide.groupby(level='setting'):
        for algorithm,rate in [('pv',.8),('pv',1.25),('wsola',.8),('wsola',1.25)]:
            a=f'E21_pv_{rate}' if algorithm=='pv' else f'E30_wsola_{rate}'
            b=f'E22_pv_roundtrip_{rate}' if algorithm=='pv' else f'E30_wsola_roundtrip_{rate}'
            effect=float(abs(g[a]-g.identity).mean()); sham=float(abs(g[b]-g.identity).mean())
            rows.append(dict(setting=setting,algorithm=algorithm,rate=rate,mean_abs_effect=effect,mean_abs_roundtrip=sham,artifact_gate_pass=bool(effect>sham),interpretation='descriptive probability-shift gate only; independent speech/pitch verification absent'))
        base=g[['identity','E24_pad_0.5','E24_pad_1','E24_pad_2']].groupby(level='speaker').mean()
        delta=base.iloc[:,1:].sub(base.identity,axis=0).abs().to_numpy()
        mono.append(dict(setting=setting,n_speakers=len(base),nondecreasing_absolute_change=int((np.diff(delta,axis=1)>=0).all(axis=1).sum())))
        # Difference-in-differences for rate versus silence, at predefined feasible levels.
        for rate in [.8,1.25]:
            for pad in [.5,1.]:
                diff=(g[f'E28_rate{rate}_pad{pad}']-g[f'E28_rate{rate}_pad0'])-(g[f'E28_rate1.0_pad{pad}']-g['E28_rate1.0_pad0'])
                speaker=diff.groupby(level='speaker').mean().to_numpy();rng=np.random.default_rng(20261223)
                boot=speaker[rng.integers(len(speaker),size=(2000,len(speaker)))].mean(axis=1)
                factorial.append(dict(setting=setting,rate=rate,added_silence_seconds=pad,mean_probability_interaction=float(speaker.mean()),lower=float(np.quantile(boot,.025)),upper=float(np.quantile(boot,.975)),n_speakers=len(speaker),constraint='total duration is derived'))
        a='E25_same_diagnosis';b='E25_opposite_diagnosis'
        if a in g and b in g:
            j=g[['identity',a,b]].dropna()
            if len(j):
                delta=(abs(j[b]-j.identity)-abs(j[a]-j.identity)).groupby(level='speaker').mean()
                swaps.append(dict(setting=setting,n_paired_speakers=len(delta),opposite_minus_same_abs_shift=float(delta.mean()),scope='diagnosis-aware diagnostic intervention; donor selection matched corpus/mic, quiet mask is proxy'))
    for name,a in [('artifact_controls',rows),('dose_monotonicity',mono),('factorial_interactions',factorial),('background_swap_contrast',swaps)]:
        write_csv(DEST/model/(name+'.csv'),pd.DataFrame(a))
    v=d[d.condition.isin(['identity','E23_duration_equalized','E23_roundtrip'])].groupby(['speaker','condition']).duration.std(ddof=0).unstack()
    write_csv(DEST/model/'duration_spread_summary.csv',pd.DataFrame([dict(n_speakers=len(v),mean_original_sd=v.identity.mean(),mean_equalized_sd=v.E23_duration_equalized.mean(),mean_roundtrip_sd=v.E23_roundtrip.mean(),scope='selected recordings only; no independent acoustic-artifact validation')]))
    write_json(DEST/model/'summary_audit.json',dict(source=sha256(PRIVATE/model/'interventions.csv'),code=sha256(__file__),scope='exploratory paired controls, no causal claims'))
if __name__=='__main__':main()
