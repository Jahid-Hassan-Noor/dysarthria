"""Regression tests of actual notebook openSMILE repair and cache behavior."""
import ast
import unittest
import numpy as np
import test_v12_cache as cache_tests

SOURCE=next(c.source for c in cache_tests.N.cells if c.cell_type=='code' and 'def opensmile_finite_extract(' in c.source)
NAMES={'opensmile_finite_extract','opensmile_safe_extractor','extractor'}

def funcs():
    nodes=[x for x in ast.parse(SOURCE).body if isinstance(x,ast.FunctionDef) and x.name in NAMES]
    g={'np':np,'SR':16000,'CHECKPOINTS':{}}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'actual-opensmile-tests','exec'),g)
    return g

class ShortAudioTests(unittest.TestCase):
    def test_finite_short_waveform_is_preserved(self):
        f=funcs()['opensmile_finite_extract'];calls=[]
        def raw(y):calls.append(len(y));return np.array([1.,2.])
        vector,repair=f(raw,np.ones(132,dtype=np.float32),2)
        np.testing.assert_array_equal(vector,[1.,2.]);self.assertIsNone(repair);self.assertEqual(calls,[132])
    def test_failed_short_waveform_is_padded_and_not_imputed(self):
        f=funcs()['opensmile_finite_extract'];calls=[];y=np.arange(686,dtype=np.float32)
        def raw(wave):
            calls.append(wave.copy());return np.full(2,np.nan) if len(wave)<1600 else np.array([wave.sum(),wave.max()])
        vector,repair=f(raw,y,2)
        self.assertEqual([len(x) for x in calls],[686,1600]);np.testing.assert_array_equal(calls[1][:686],y)
        np.testing.assert_array_equal(calls[1][686:],0);np.testing.assert_array_equal(vector,[y.sum(),y.max()])
        self.assertEqual(repair['original_samples'],686);self.assertEqual(repair['padded_samples'],1600)
    def test_unexpected_long_or_partial_nonfinite_rejected(self):
        f=funcs()['opensmile_finite_extract']
        with self.assertRaises(ValueError):f(lambda y:np.full(2,np.nan),np.ones(1600,dtype=np.float32),2)
        with self.assertRaises(ValueError):f(lambda y:np.array([1.,np.nan]),np.ones(132,dtype=np.float32),2)
    def test_real_features_when_dependency_available(self):
        try:import opensmile
        except ImportError:self.skipTest('openSMILE not installed')
        g=funcs();rng=np.random.default_rng(42)
        for mid,width in [('M10',88),('M11',6373)]:
            safe=g['opensmile_safe_extractor'](mid)
            for length in [132,150,686,955,1600,16000]:
                y=(rng.normal(size=length)*.1).astype(np.float32)
                a=safe(y);self.assertEqual(a.shape,(width,));self.assertTrue(np.isfinite(a).all())

class ParallelCacheTests(unittest.TestCase):
    def test_parallel_rows_match_serial_and_cache_reuses(self):
        fixture=cache_tests.CacheTests(methodName='test_cold_and_warm_cache');fixture.setUp()
        try:
            first=fixture.ns['cached_features'](fixture.plan(recipe='serial'),fixture.factory)
            plan=fixture.plan(recipe='parallel');plan['workers']=4
            second=fixture.ns['cached_features'](plan,fixture.factory)
            for i in first:np.testing.assert_array_equal(first[i],second[i])
            fixture.ns['cached_features'](plan,fixture.never)
        finally:fixture.tearDown()

if __name__=='__main__':unittest.main()
