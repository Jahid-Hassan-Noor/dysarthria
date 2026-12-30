#!/usr/bin/env python3
"""V11 driver. A failed dependency is explicit; no substitute experiment."""
import argparse,sys,time
from pathlib import Path
if __package__ in (None,""): sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v11.core import OUT,HERE,atomic,write_json,read_json
def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["prepare","raw","reference","reference-transfer","baselines","wavlm","projection","increment","diagnostics","clinical","budgets","padding","padding-analysis","report","extended-report","registry","finalize","encoder","optional","finetune","roadmap-cached","roadmap-audio","roadmap-followup","roadmap-layers","roadmap-baselines","roadmap-summary","roadmap-report","all-local"])
    p.add_argument("--model"); p.add_argument("--budget",type=int,default=2); p.add_argument("--setting",default="all"); p.add_argument("--allow-download",action="store_true"); args=p.parse_args()
    def run(stage):
        if stage=="prepare":
            from v11.data.manifest import build
            from v11.splits.protocol import build as split
            split(build())
        elif stage=="raw":
            from v11.data.raw_descriptors import run as f; f()
        elif stage=="reference":
            from v11.evaluation.reference import run as f; f()
        elif stage=="reference-transfer":
            from v11.evaluation.reference_transfer import run as f; f()
        elif stage=="baselines":
            import pandas as pd
            from v11.baselines.features import features
            from v11.training.nested import run as f,SETTINGS
            d=pd.read_csv(OUT/"private/recordings_enriched.csv",low_memory=False)
            y=d.groupby("speaker").label.first(); x=features(d); splits=read_json(HERE/"splits/partitions.json")
            for m in ([args.model] if args.model else x):
                for s in (SETTINGS if args.setting=="all" else [args.setting]): f(x[m],y,splits,m,s)
        elif stage=="wavlm":
            from v11.features.frozen import run as f; f()
        elif stage=="projection":
            from v11.probes.duration_projection import run as f; f()
        elif stage=="increment":
            from v11.baselines.increment import main as f; f()
        elif stage=="diagnostics":
            from v11.evaluation.diagnostics import main as f; f()
        elif stage=="clinical":
            from v11.evaluation.clinical import main as f; f()
        elif stage=="budgets":
            from v11.evaluation.budgets import main as f; f()
        elif stage=="padding-analysis":
            from v11.interventions.padding_analysis import main as f; f()
        elif stage=="padding":
            from v11.interventions.padding import main as f; f()
        elif stage=="extended-report":
            from v11.publication.extended import main as f; f()
        elif stage=="finalize":
            from v11.publication.finalize import main as f; f()
        elif stage=="report":
            from v11.publication.report import run as f; f()
        elif stage=="registry":
            from v11.registry import build; build()
        elif stage=="roadmap-cached":
            from v11.evaluation.roadmap_cached import main as f; f()
        elif stage=="roadmap-audio":
            from v11.interventions.roadmap_audio import main as f; f(args.model or "acoustic",args.budget)
        elif stage=="roadmap-followup":
            from v11.evaluation.roadmap_followup import main as f; f()
        elif stage=="roadmap-layers":
            from v11.probes.roadmap_layers import main as f; f(args.model or "M01",args.budget,args.allow_download)
        elif stage=="roadmap-baselines":
            from v11.evaluation.roadmap_baselines import main as f; f()
        elif stage=="roadmap-summary":
            from v11.interventions.roadmap_summary import main as f; f(args.model or "acoustic")
        elif stage=="roadmap-report":
            from v11.publication.roadmap_report import main as f; f()
        elif stage=="encoder":
            from v11.encoders.frozen import run as f; f(args.model,args.allow_download)
        elif stage=="optional":
            from v11.encoders.optional import main as f; f(args.model,args.allow_download)
        elif stage=="finetune":
            from v11.training.finetune import main as f
            from v11.training.nested import SETTINGS
            for s in SETTINGS if args.setting=="all" else [args.setting]: f(args.model,s)
    stages=["prepare","raw","reference","reference-transfer","baselines","wavlm","projection","increment","diagnostics","clinical","budgets","padding","padding-analysis","roadmap-cached","roadmap-audio","roadmap-summary","roadmap-followup","roadmap-layers","roadmap-baselines","report","extended-report","roadmap-report","registry","finalize"] if args.stage=="all-local" else [args.stage]
    for stage in stages:
        start=time.monotonic(); status="PARTIAL"; reason="interrupted"
        try:
            run(stage)
            status="COMPLETED"; reason=""
        except Exception as ex:
            status="BLOCKED" if isinstance(ex,(FileNotFoundError,ImportError)) else "PARTIAL"
            reason=f"{type(ex).__name__}: {ex}"
            raise
        finally:
            write_json(OUT/"logs"/f"{stage}_{args.model or 'all'}_{args.setting}.json",dict(stage=stage,status=status,seconds=time.monotonic()-start,reason=reason))
if __name__=="__main__": main()
