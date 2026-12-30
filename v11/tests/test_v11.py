import unittest,tempfile
from pathlib import Path
import numpy as np,pandas as pd
from v11.core import HERE,OUT,CONFIG,read_json,sha256,atomic,writable
from v11.data.manifest import validate
from v11.splits.protocol import validate_inner,validate as validate_splits
from v11.training.nested import fit_fold
from v11.statistics.metrics import threshold,metrics,paired_auc
from v11.probes.duration_projection import transform_direction
class Protocol(unittest.TestCase):
    def test_manifest_and_partitions(self):
        d=pd.read_csv(OUT/"private/recordings.csv",low_memory=False); validate(d)
        splits=read_json(HERE/"splits/partitions.json")
        for corpus,seeds in splits.items():
            for seed,obj in seeds.items():
                ids=set(d.loc[d.dataset==corpus,"speaker"])
                validate_splits(obj["outer"],ids); validate_inner(obj["deployment_inner"],ids)
        self.assertEqual(len(d),38756)
    def test_leakage(self):
        with self.assertRaises(ValueError): validate_inner([dict(train=["a","b"],validation=["b"])],["a","b"])
    def test_target_labels_cannot_change_model_or_threshold(self):
        ids=list("abcdef"); X=pd.DataFrame(dict(x=[0.,1.,2.,3.,4.,5.]),index=ids)
        y=pd.Series([0,1,0,1,0,1],index=ids); tr=ids[:4]; te=ids[4:]
        inner=[dict(train=tr[:2],validation=tr[2:]),dict(train=tr[2:],validation=tr[:2])]
        p,l=fit_fold(X,y,tr,te,inner,42,0,"transfer")
        y.loc[te]=1-y.loc[te]
        q,k=fit_fold(X,y,tr,te,inner,42,0,"transfer")
        self.assertEqual(l,k); np.testing.assert_allclose(p.probability,q.probability)
        self.assertEqual(l["scaler_mean"],[1.5])
    def test_threshold(self):
        self.assertAlmostEqual(threshold([0,0,1,1],[.1,.4,.5,.8]),.5)
    def test_metrics(self):
        m=metrics([0,1],[.1,.9],np.array([.5,.5])); self.assertEqual(m["roc_auc"],1); self.assertAlmostEqual(m["brier"],.01)
    def test_bootstrap_paired(self):
        a=pd.DataFrame(dict(seed=[42,42,43,43],speaker=["a","b"]*2,label=[0,1]*2,probability=[.1,.9,.2,.8]))
        b=paired_auc(a,a,100); self.assertEqual((b["delta"],b["lower"],b["upper"]), (0.,0.,0.))
        with self.assertRaises(ValueError): paired_auc(pd.concat([a,a]),a,100)
    def test_projection_is_train_only_and_orthogonal(self):
        X=pd.DataFrame([[1.,2.],[2.,1.],[4.,5.],[5.,4.]])
        a,b,pa,pb,r,d=transform_direction(X.iloc[:3],X.iloc[3:],np.array([1.,2.,3.]))
        np.testing.assert_allclose(pa@d,0,atol=1e-10); np.testing.assert_allclose(pb@d,0,atol=1e-10)
        self.assertFalse(np.isclose(np.linalg.norm(r.coef_),1))
    def test_atomic_write_boundary(self):
        with self.assertRaises(ValueError): writable(HERE.parent/"illegal.txt")
        with tempfile.TemporaryDirectory(dir=OUT) as td:
            p=Path(td)/"test.txt"; atomic(p,lambda t:t.write_text("ok")); self.assertEqual(p.read_text(),"ok")
    def test_raw_cache_hash_and_geometry(self):
        d=pd.read_csv(OUT/"private/recordings_enriched.csv",low_memory=False)
        self.assertTrue(d.silence_ratio.between(0,1).all())
        self.assertTrue((d.active_speech_duration<=d.raw_duration+1e-8).all())
        self.assertEqual(sha256(OUT/"private/recordings_enriched.csv"),read_json(OUT/"audit/raw_descriptor_manifest.json")["output"])
    def test_padding_and_identity_gate(self):
        from v11.interventions.padding import pad
        a=np.array([.2,-.1,.4],dtype=np.float32)
        b=pad(a,.5,sr=4)
        np.testing.assert_array_equal(b[1:4],a)
        p=read_json(OUT/"audit/padding.json")
        self.assertEqual(p["records"],215)
        self.assertLess(p["max_identity_relative_l2"],.001)
        self.assertEqual(p["source_scores_sha256"],sha256(OUT/"private/padding/scores.csv"))
    def test_budget_coverage(self):
        d=pd.read_csv(OUT/"statistics/recording_budget.csv")
        self.assertEqual(len(d),4*5*5)
        self.assertEqual(set(d.budget),{1,5,10,20,50})
    def test_prediction_hash_and_trace(self):
        for p in (OUT/"metrics").glob("*/*.json"):
            a=read_json(p); self.assertEqual(sha256(OUT/a["predictions"]),a["prediction_sha256"])
        t=read_json(OUT/"publication/traceability.json")
        t["figures"].update(read_json(OUT/"publication/extended_traceability.json")["figures"])
        for f,values in t["figures"].items():
            for e,h in values.items(): self.assertEqual(sha256(OUT/"publication"/f"{f}.{e}"),h)
if __name__=="__main__": unittest.main()
