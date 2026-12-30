"""Read-only verification and cached inference of all source-locked deployment heads."""
import numpy as np,pandas as pd,torch,time
from v11.core import ROOT,OUT,read_json,sha256,write_csv,write_json
from v11.data.manifest import cache_dir
from v8.publication.common import load_pipeline
def run():
    b=load_pipeline(ROOT/"v8/v8_publication_completion/frozen_reference/source/dysarthria_v8.ipynb")
    c=b.Config(); dev=torch.device("cpu"); torch.set_num_threads(4)
    root=ROOT/"v10/outputs/reference_training"; lock=read_json(root/"deployment/v8_torgo_model_lock.json")
    if lock["external_dataset_used_for_training"] or lock["external_dataset_used_for_threshold_selection"]: raise ValueError("Not source-only lock")
    for k in lock["models"]:
        for field in ["checkpoint","acoustic_scaler"]:
            if sha256(root/k[field])!=k[field+"_sha256"]: raise ValueError("Frozen lock mismatch")
    f=cache_dir("UA-Speech"); meta=pd.read_csv(f/"usable_metadata.csv"); speech=np.load(f/"speech_embeddings.npy",mmap_mode="r"); acoustic=np.load(f/"acoustic_features.npy",mmap_mode="r")
    rows=[]
    for k in lock["models"]:
        model=b._new_head(c,speech,acoustic,False,dev); model.load_state_dict(torch.load(root/k["checkpoint"],map_location=dev,weights_only=True))
        with np.load(root/k["acoustic_scaler"]) as scale: scaler=(scale["mean"],scale["scale"])
        store=b.BagStore(meta,speech,acoustic,scaler,dev)
        pred=b.predict_speakers(model,store,set(meta.physical_speaker_id),c.max_utterances_per_bag)
        pred["seed"]=k["seed"]; pred["threshold"]=k["threshold"]; rows.append(pred)
    out=pd.concat(rows,ignore_index=True)
    old=pd.read_csv(ROOT/"v10/outputs/external/M3_speaker_predictions.csv")
    joined=out.merge(old,on=["seed","physical_speaker_id"],suffixes=("_new","_old"),validate="one_to_one")
    error=float(np.max(np.abs(joined.probability_new-joined.probability_old)))
    ok=len(joined)==140 and error<=1e-5 and np.allclose(joined.threshold_new,joined.threshold_old,atol=1e-12,rtol=0) and (joined.label_new==joined.label_old).all()
    write_csv(OUT/"private/reference_transfer_rescore.csv",out)
    write_json(OUT/"audit/reference_transfer_rescore.json",dict(n_rows=len(joined),max_absolute_probability_difference=error,passed=bool(ok),scope="locked M3 cached inference only",tolerance=1e-5))
    if not ok: raise ValueError("Reference divergence")
if __name__=="__main__": run()
