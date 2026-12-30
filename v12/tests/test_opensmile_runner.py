"""Exercise the M10/M11-only report merge without requiring network or openSMILE."""
import importlib.util
from pathlib import Path
import unittest
import pandas as pd

SCRIPT=Path(__file__).resolve().parents[1]/'run_opensmile_baselines.py'
spec=importlib.util.spec_from_file_location('opensmile_runner',SCRIPT)
runner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

class RunnerTests(unittest.TestCase):
    def test_update_only_target_model(self):
        prior=pd.DataFrame({'model':['M01','M10','M11'],'setting':['E01']*3,'roc_auc':[.8,.5,.6]})
        new=pd.DataFrame({'model':['M10'],'setting':['E01'],'roc_auc':[.7]})
        result=runner.merge_model_rows(prior,new,'M10').set_index('model')
        self.assertEqual(result.loc['M01','roc_auc'],.8)
        self.assertEqual(result.loc['M11','roc_auc'],.6)
        self.assertEqual(result.loc['M10','roc_auc'],.7)
        self.assertTrue(result.index.is_unique)

    def test_mismatched_schema_rejected(self):
        with self.assertRaises(ValueError):
            runner.merge_model_rows(pd.DataFrame({'model':['M01']}),pd.DataFrame({'other':['M10']}),'M10')
