"""Evidence-gated V11 status snapshot and reproducibility manifest."""
import pandas as pd
from pathlib import Path
from v11.core import ROOT,HERE,OUT,CONFIG,read_json,sha256,write_json,atomic
from v11.registry import build
def main():
    build()
    r=pd.read_csv(HERE/"experiment_registry.csv"); status=r.status.value_counts().to_dict()
    models=read_json(HERE/"model_registry.json")
    for m in models:
        i=m["id"]
        if i=="M01":
            m.update(parameters=94381168,trainable_encoder_parameters=0,checkpoint_sha256=sha256(ROOT/"v8/outputs/cache/dysarthria_detection_v8/pretrained/WAVLM_BASE/wavlm_base.pth"),execution_code="v11/features/frozen.py",preprocessing="frozen V8/V10 cache; UA normalized M3")
        elif i in ["M02","M03","M04","M05","M06"]:
            m.update(execution_code="v11/encoders/frozen.py")
            if m["status"]=="BLOCKED": m.update(blocker="checkpoint absent or no verified run; prior DNS failure",smoke="M01 real-weight interface only")
        elif i in ["M07","M10","M11"]:
            m.update(execution_code="v11/encoders/optional.py")
            if m["status"]=="BLOCKED": m.update(blocker="optional package or verified run unavailable",smoke="not tested")
        elif i in ["M08","M09"]:
            m.update(execution_code="v11/training/finetune.py",smoke="LoRA real WavLM backward passed" if i=="M09" else "real-weight synthetic waveform backward passed; full run not validated")
            if m["status"]=="BLOCKED": m.update(blocker="CUDA and scratch requirements; full scientific run not tested")
            if i=="M09":m["trainable_parameters_in_smoke"]=738049
            if i=="M08":m["trainable_parameters_in_smoke"]=94381937
    write_json(HERE/"model_registry.json",models)
    paths=[p for p in HERE.rglob("*") if p.is_file() and not any(x in p.parts for x in ["__pycache__","cache","private",".venv"]) and p.name not in ["reproducibility_manifest.json",".DS_Store"]]
    write_json(OUT/"audit/reproducibility_manifest.json",dict(version="V11",config=CONFIG,source_inputs=read_json(OUT/"audit/data_manifest.json"),frozen_manifest_sha256=sha256(ROOT/"v10/v10.4/source_manifest.json"),splits_sha256=sha256(HERE/"splits/partitions.json"),artifacts={str(p.relative_to(HERE)):sha256(p) for p in sorted(paths)},private_manifest_hash=sha256(OUT/"private/recordings_enriched.csv"),rights="Local only; release review required"))
    print(status)
if __name__=="__main__": main()
