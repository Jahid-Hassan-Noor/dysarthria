"""Recompute saved frozen outer-head inference from read-only cache, no retraining."""
import importlib, numpy as np,pandas as pd, torch, time
from v11.core import ROOT,OUT,CONFIG,sha256,write_json,write_csv
from v11.data.manifest import cache_dir
from v11.statistics.metrics import metrics
def run():
    common=importlib.import_module("v10.v10.4.common") if False else None
    import sys
    sys.path.insert(0,str(ROOT/"v10/v10.4"))
    import common,spread
    b,c=common.load_backbone(); device=torch.device("cpu")
    torch.set_num_threads(4)
    folder=cache_dir("TORGO")
    meta=pd.read_csv(folder/"usable_metadata.csv")
    speech=np.load(folder/"speech_embeddings.npy",mmap_mode="r")
    acoustic=np.load(folder/"acoustic_features.npy",mmap_mode="r")
    start=time.monotonic()
    out=spread.score_condition(b,c,device,meta,speech,acoustic)
    old=common.reference_predictions()
    j=out.merge(old,on=["seed","outer_fold","physical_speaker_id"],suffixes=("_new","_saved"),validate="one_to_one")
    error=float(np.max(np.abs(j.probability_new-j.probability_saved)))
    if len(j)!=75 or not (j.label_new==j.label_saved).all() or not np.allclose(j.threshold_new,j.threshold_saved,atol=1e-12,rtol=0): raise ValueError("Reference identity mismatch")
    ok=error<=1e-5
    write_csv(OUT/"private/reference_rescore.csv",out)
    write_json(OUT/"audit/reference_rescore.json",dict(n_rows=len(j),max_absolute_probability_difference=error,passed=ok,seconds=time.monotonic()-start,device=str(device),reference_sha256=sha256(ROOT/"v10/outputs/reference_training/v10_reference_speaker_oof_predictions.csv"),tolerance=1e-5,scope="cached-feature frozen-head inference only; not fresh feature extraction/training"))
    if not ok: raise ValueError("Frozen prediction disagreement")
if __name__=="__main__": run()
