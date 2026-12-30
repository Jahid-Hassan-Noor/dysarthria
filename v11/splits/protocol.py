"""Five fixed seeds; TORGO splits copied exactly. UA stratified speaker-only."""
from sklearn.model_selection import StratifiedKFold
from v11.core import ROOT,HERE,CONFIG,read_json,write_json
def partition(ids,labels,seed,k):
    ids=sorted(ids); y=[labels[x] for x in ids]
    return [{"train":[ids[i] for i in tr],"validation":[ids[i] for i in va]} for tr,va in StratifiedKFold(k,shuffle=True,random_state=seed).split(ids,y)]
def validate_inner(inner,train):
    seen=[]
    for i in inner:
        t,v=set(i["train"]),set(i["validation"])
        if t&v or t|v!=set(train): raise ValueError("Inner leakage or incomplete split")
        seen+=list(v)
    if sorted(seen)!=sorted(train): raise ValueError("Inner coverage failed")
def validate(splits,ids):
    seen=[]
    for f in splits:
        t,v=set(f["train"]),set(f["test"])
        if t&v or t|v!=set(ids): raise ValueError("Outer leakage or incomplete split")
        validate_inner(f["inner"],t); seen+=list(v)
    if sorted(seen)!=sorted(ids): raise ValueError("Outer coverage failed")
def build(d):
    result={}
    for corpus,group in d.groupby("dataset"):
        labels=group.groupby("speaker").label.first().to_dict(); ids=list(labels)
        seeds={}
        for seed in CONFIG["seeds"]:
            if corpus=="TORGO":
                folds=[]
                for i in range(CONFIG["outer_folds"]):
                    a=read_json(ROOT/CONFIG["reference_folds"]/f"seed{seed}_outer{i}/fold_audit.json")
                    pref=lambda z:[corpus+":"+x for x in z]
                    folds.append({"train":pref(a["train_physical_speakers"]),"test":pref(a["test_physical_speakers"]),"inner":[{"train":pref(x["train_physical_speakers"]),"validation":pref(x["validation_physical_speakers"])} for x in a["inner_folds"]]})
            else:
                folds=[{"train":x["train"],"test":x["validation"],"inner":partition(x["train"],labels,seed,CONFIG["inner_folds"])} for x in partition(ids,labels,seed,CONFIG["outer_folds"])]
            validate(folds,ids)
            deploy=partition(ids,labels,seed,CONFIG["transfer_inner_folds"])
            validate_inner(deploy,ids)
            seeds[str(seed)]={"outer":folds,"deployment_inner":deploy}
        result[corpus]=seeds
    write_json(HERE/"splits/partitions.json",result)
    return result
