import argparse,pandas as pd
from v11.core import HERE,OUT,read_json,write_csv
from v11.baselines.features import features
from v11.training.nested import run,SETTINGS
def main():
    p=argparse.ArgumentParser(); p.add_argument("--model",default="all"); p.add_argument("--setting",choices=["all",*SETTINGS],default="all"); args=p.parse_args()
    data=OUT/"private/recordings_enriched.csv"
    d=pd.read_csv(data if data.exists() else OUT/"private/recordings.csv",low_memory=False)
    labels=d.groupby("speaker").label.first()
    x=features(d); splits=read_json(HERE/"splits/partitions.json")
    for model in (x if args.model=="all" else [args.model]):
        for setting in (SETTINGS if args.setting=="all" else [args.setting]):
            _,s=run(x[model],labels,splits,model,setting)
            print(model,setting,"AUC",round(s.roc_auc.mean(),4),flush=True)
if __name__=="__main__": main()
