import unittest
import numpy as np,pandas as pd
from v11.core import HERE,OUT,sha256,read_json
from v11.evaluation.roadmap_cached import holm,linear_cka,summarize
from v11.interventions.roadmap_audio import wsola,energy_mask,pad,train_head
class Roadmap(unittest.TestCase):
    def test_holm_and_cka(self):
        np.testing.assert_allclose(holm([.01,.04,.03]),[.03,.06,.06])
        a=np.random.default_rng(1).normal(size=(20,5))
        self.assertAlmostEqual(linear_cka(a,3*a),1)
        with self.assertRaises(ValueError):linear_cka(a,a[:-1])
    def test_waveform_invariants(self):
        a=np.sin(np.arange(3200)*.05).astype('float32'); b=wsola(a,1.25)
        self.assertEqual(len(b),round(len(a)/1.25));self.assertTrue(np.isfinite(b).all())
        np.testing.assert_array_equal(pad(a,100)[:len(a)],a)
        self.assertEqual(len(energy_mask(a)),len(a))
    def test_target_label_invariance_mitigation(self):
        rng=np.random.default_rng(3);idx=list('abcdefgh');x=pd.DataFrame(rng.normal(size=(8,6)),index=idx)
        y=pd.Series([0,1,0,1,0,1,0,1],index=idx);d=pd.Series(np.arange(1,9),index=idx)
        m=train_head([x,x+.1],y,d,idx[:6],42,True)
        y.loc[idx[6:]]=1-y.loc[idx[6:]]
        n=train_head([x,x+.1],y,d,idx[:6],42,True)
        np.testing.assert_allclose(m(x.loc[idx[6:]].to_numpy()),n(x.loc[idx[6:]].to_numpy()))
    def test_duplicate_units_rejected(self):
        d=pd.DataFrame(dict(speaker=['a','a'],label=[0,1],probability=[.2,.8],threshold=.5,seed=42))
        with self.assertRaises(ValueError):summarize(d,['seed'])
    def test_matching_and_permutation(self):
        p=pd.read_csv(OUT/'statistics/roadmap_cached/matching_coverage.csv')
        q=p[p.condition.str.startswith(('E31','E34','E35','E33'))]
        self.assertTrue((q.min_records==q.max_records).all())
        p=pd.read_csv(OUT/'statistics/roadmap_cached/permutation_holm.csv')
        self.assertEqual(len(p),8);self.assertTrue((p.holm_p>=p.permutation_p).all())
        self.assertEqual(set(p.setting),{'E02','E04'})
    def test_audio_and_artifact_gates(self):
        a=read_json(OUT/'statistics/roadmap_audio/acoustic/audit.json')
        self.assertEqual((a['recordings'],a['speakers']),(86,43))
        d=pd.read_csv(OUT/'statistics/roadmap_audio/acoustic/waveform_diagnostics.csv')
        self.assertEqual(d.loc[d.condition.str.startswith('E25'),'max_active_sample_error'].max(),0)
        p=pd.read_csv(OUT/'statistics/roadmap_audio/acoustic/artifact_controls.csv')
        self.assertEqual(len(p),16);self.assertTrue((p.artifact_gate_pass==(p.mean_abs_effect>p.mean_abs_roundtrip)).all())
    def test_group_probes(self):
        p=pd.read_csv(OUT/'statistics/roadmap_layers/M01_all_layers.csv')
        self.assertEqual(p.layer.nunique(),12);self.assertTrue((p.speaker_overlap==0).all())
        p=pd.read_csv(OUT/'statistics/roadmap_cached/representation_probes.csv')
        self.assertTrue((p[~p.task.str.startswith('E42')].speaker_overlap==0).all())
    def test_private_predictions_complete(self):
        for name in ['mitigation','interventions']:
            d=pd.read_csv(OUT/'private/roadmap_audio/acoustic'/f'{name}.csv')
            self.assertFalse(d.duplicated(['setting','seed','speaker','training','condition']).any())
            g=d[d.condition=='identity'];counts=g.groupby(['setting','seed','training']).speaker.nunique()
            for (setting,seed,arm),n in counts.items():self.assertEqual(n,15 if setting in ['E01','E04'] else 28)
    def test_channels_and_gates(self):
        p=pd.read_csv(OUT/'statistics/roadmap_followup/historic_channel_pairs.csv')
        self.assertEqual(len(p),7);self.assertTrue((p.n_speakers<=p.reference_people).all())
        gate=read_json(OUT/'statistics/roadmap_followup/gates.json')
        self.assertIn('E77',gate);self.assertIn('E63_E65',gate)
    def test_figure_hashes(self):
        t=read_json(OUT/'publication/roadmap_traceability.json')
        for f,values in t['figures'].items():
            for ext,h in values.items():self.assertEqual(sha256(OUT/'publication'/f'{f}.{ext}'),h)
if __name__=='__main__':unittest.main()
