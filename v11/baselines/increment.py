"""Source-only incremental feature comparison (not historical score stacking)."""
import pandas as pd
from v11.core import HERE,OUT,read_json,write_csv
from v11.baselines.features import features
from v11.training.nested import SETTINGS,run
from v11.statistics.metrics import paired_auc
def main():
    manifest=pd.read_csv(OUT/"private/recordings_enriched.csv",low_memory=False)
    y=manifest.groupby("speaker").label.first()
    base=features(manifest); wavlm=pd.read_csv(OUT/"private/wavlm_speaker_mean.csv").set_index("speaker")
    splits=read_json(HERE/"splits/partitions.json"); rows=[]
    for comparator in ["M13","M14"]:
        joint=pd.concat([base[comparator].add_prefix("cue_"),wavlm.add_prefix("ssl_")],axis=1)
        for setting in SETTINGS:
            a=read_json(OUT/"metrics"/comparator/f"{setting}.json"); old=pd.read_csv(OUT/a["predictions"])
            new,_=run(joint,y,splits,"E18_"+comparator+"_plus_ssl",setting)
            rows.append(dict(baseline=comparator,setting=setting,**paired_auc(old,new)))
    write_csv(OUT/"statistics/incremental_auc.csv",pd.DataFrame(rows))
if __name__=="__main__": main()
