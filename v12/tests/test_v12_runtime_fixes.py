"""Regression tests for the real notebook functions and compatible-shard migration."""
import ast
import unittest
import warnings
import librosa
import numpy as np
import pandas as pd
import test_v12_cache as cache_tests
N=cache_tests.N

AUDIT=next(c.source for c in N.cells if c.cell_type=='code' and 'def safe_stretch(' in c.source)
FUNCTIONS={'active','background','stretch','noise','intervention','safe_stretch','safe_intervention','subgroup_settings'}

def audit_functions():
    nodes=[node for node in ast.parse(AUDIT).body if isinstance(node,ast.FunctionDef) and node.name in FUNCTIONS]
    ns=dict(np=np,pd=pd,librosa=librosa,SR=16000)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'actual-audit-functions','exec'),ns)
    return ns

class AudioAndSubgroupTests(unittest.TestCase):
    def test_short_audio_stretch_roundtrip_factorial(self):
        f=audit_functions();rng=np.random.default_rng(42)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for n in [1,132,150,399,512,1024,2047,2048]:
                y=rng.normal(size=n).astype(np.float32)
                for rate in [.8,1,1.25]:
                    a=f['safe_stretch'](y,rate)
                    self.assertEqual(len(a),max(1,round(n/rate)))
                    self.assertTrue(np.isfinite(a).all())
                    for kind,value in [('roundtrip',rate),('factorial',(rate,.5))]:
                        b=f['safe_intervention'](y,kind,value,rng)
                        self.assertGreater(len(b),0);self.assertTrue(np.isfinite(b).all())
    def test_long_audio_unchanged_for_migration(self):
        f=audit_functions();rng=np.random.default_rng(42);y=rng.normal(size=4096).astype(np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for kind in ['rate','roundtrip']:
                for rate in [.8,1.25]:
                    np.testing.assert_array_equal(f['intervention'](y,kind,rate,rng),f['safe_intervention'](y,kind,rate,rng))
    def test_single_corpus_subgroup(self):
        f=audit_functions();rows=[]
        for label in [0,1]:
            for i in range(3):rows.append(dict(person=f'TORGO:{label}-{i}',corpus='TORGO',label=label))
        self.assertEqual(f['subgroup_settings'](pd.DataFrame(rows)),{'E01':('TORGO','TORGO')})
        self.assertEqual(f['subgroup_settings'](pd.DataFrame(rows[:3])),{})

class MigrationTests(unittest.TestCase):
    def test_only_compatible_shards_are_reused(self):
        # Use the cache fixture without inheriting/repeating the existing test cases.
        fixture=cache_tests.CacheTests(methodName='test_cold_and_warm_cache');fixture.setUp()
        try:
            previous=fixture.plan(kind='rate',recipe='legacy')
            fixture.ns['cached_features'](previous,fixture.factory)
            fixture.calls=0
            corrected=fixture.plan(kind='rate',recipe='corrected')
            corrected['legacy_recipe_key']=previous['recipe_key']
            corrected['legacy_compatible']=lambda batch:batch==[0,1]
            result=fixture.ns['cached_features'](corrected,fixture.factory)
            self.assertEqual(fixture.calls,3)
            self.assertEqual(len(result),5)
            fixture.ns['cached_features'](corrected,fixture.never)
            self.assertEqual(fixture.calls,3)
        finally:fixture.tearDown()

if __name__=='__main__':unittest.main()
