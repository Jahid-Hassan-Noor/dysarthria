"""Exercise the actual standalone notebook cache engine, without downloaded models."""
import ast, hashlib,json, tempfile, unittest
from pathlib import Path
import numpy as np,pandas as pd,torch,nbformat

NOTEBOOK=Path(__file__).resolve().parents[1]/'dysarthria_TASLP_v12_repaired.ipynb'
N=nbformat.read(NOTEBOOK,as_version=4)
ENGINE=next(c.source for c in N.cells if c.cell_type=='code' and c.source.startswith('# V12_CACHE_ENGINE'))

class CacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        paths=[]
        for i in range(5):
            p=self.root/f'audio{i}.wav';p.write_bytes(bytes([i+1])*5);paths.append(str(p))
        df=pd.DataFrame({'path':paths,'person':['TORGO:a','TORGO:b','UA-Speech:c','UA-Speech:d','UA-Speech:d'],
                         'corpus':['TORGO']*2+['UA-Speech']*3,'label':[0,1,0,1,1]})
        manifest=self.root/'recordings.csv';df.to_csv(manifest,index=False)
        self.ns=dict(Path=Path,hashlib=hashlib,json=json,np=np,pd=pd,torch=torch,df=df,
            OUT=self.root/'out',MANIFEST=manifest,DEVICE='cpu',SR=16000,SEEDS=[42],
            CACHE_ENABLED=True,CACHE_REFRESH=False,CACHE_REUSE_RESULTS=True,CACHE_SHARD_SIZE=2,CACHE_PROGRESS_EVERY=100,
            CACHE_VERIFY_AUDIO_CONTENT=False,CACHE_WAVEFORMS=False,ALLOW_DOWNLOAD=False,
            MODEL_REVISIONS={},CHECKPOINTS={})
        exec(compile(ENGINE,'cache-cell','exec'),self.ns)
        self.calls=0;self.factories=0
        def audio(path):return np.frombuffer(Path(path).read_bytes(),dtype=np.uint8).astype(float)
        self.ns['load_audio']=audio
    def tearDown(self):self.tmp.cleanup()
    def plan(self,kind='clean',recipe='recipe-a'):
        return self.ns['feature_plan']('MTEST',recipe,checkpoint={'sha':'abc'},condition={'kind':kind})
    def factory(self):
        self.factories+=1
        def feat(y):
            self.calls+=1;return np.array([y.mean(),y.std()],dtype=np.float32)
        return feat
    def never(self):raise AssertionError('Unexpected extractor load')
    def test_cold_and_warm_cache(self):
        a=self.ns['cached_features'](self.plan(),self.factory)
        self.assertEqual((self.factories,self.calls),(1,5))
        b=self.ns['cached_features'](self.plan(),self.never)
        self.assertEqual(set(a),set(b))
        for i in a:np.testing.assert_array_equal(a[i],b[i])
        self.assertEqual(len(list(self.ns['CACHE_ROOT'].rglob('*.npz'))),3)
    def test_interruption_resumes_only_missing_shards(self):
        def fail_factory():
            def f(y):
                if y[0]==3:raise KeyboardInterrupt()
                return np.array([y.mean()])
            return f
        with self.assertRaises(KeyboardInterrupt):self.ns['cached_features'](self.plan(),fail_factory)
        self.assertEqual(len(list(self.ns['CACHE_ROOT'].rglob('*.npz'))),1)
        # Resume using same feature width as interrupted run.
        seen=[]
        def f():
            def extract(y):
                seen.append(int(y[0]));return np.array([y.mean()])
            return extract
        a=self.ns['cached_features'](self.plan(),f)
        self.assertEqual(seen,[3,4,5]);self.assertEqual(len(a),5)
    def test_corruption_recomputes_only_affected_shard(self):
        self.ns['cached_features'](self.plan(),self.factory);self.calls=0
        p=next(self.ns['CACHE_ROOT'].rglob('*.npz'));p.write_bytes(b'corrupt')
        self.ns['cached_features'](self.plan(),self.factory)
        self.assertIn(self.calls,[1,2])
    def test_condition_and_recipe_isolation(self):
        self.ns['cached_features'](self.plan(),self.factory);self.calls=0
        self.ns['cached_features'](self.plan('pad'),self.factory)
        self.assertEqual(self.calls,5);self.calls=0
        self.ns['cached_features'](self.plan(recipe='changed'),self.factory)
        self.assertEqual(self.calls,5)
        a=self.ns['feature_plan']('MTEST','recipe-a',checkpoint={'sha':'other'})
        self.assertNotEqual(a['recipe_key'],self.plan()['recipe_key'])
    def test_changed_recording_isolated_to_shard(self):
        self.ns['cached_features'](self.plan(),self.factory);self.calls=0
        Path(self.ns['df'].path.iloc[2]).write_bytes(b'changed audio')
        with self.assertRaises(RuntimeError):self.ns['cached_features'](self.plan(),self.factory)
        self.ns['SOURCE_INDEX']=self.ns['make_source_index'](self.ns['df'])
        self.ns['cached_features'](self.plan(),self.factory)
        self.assertEqual(self.calls,2)
    def test_result_cache_and_refresh(self):
        count=[]
        def calc():count.append(1);return pd.DataFrame({'x':[1.,2.]})
        def val(f):
            if len(f)!=2 or not np.isfinite(f.x).all():raise ValueError('Invalid frame')
        def run(spec):return self.ns['cached_frame']('test',spec,calc,val)
        a=run({'recipe':1});b=run({'recipe':1})
        pd.testing.assert_frame_equal(a,b);self.assertEqual(len(count),1)
        run({'recipe':2});self.assertEqual(len(count),2)
        self.ns['CACHE_REFRESH']=True;self.ns['_CACHE_WRITTEN'].clear()
        run({'recipe':1});run({'recipe':1});self.assertEqual(len(count),3)
        self.ns['CACHE_REUSE_RESULTS']=False;run({'recipe':1});self.assertEqual(len(count),4)
    def test_code_signature_stable_between_cell_names(self):
        a={};b={}
        exec(compile('def f(x):\n return x in {"a","b","c"}','cell1','exec'),a)
        exec(compile('\n\n\ndef f(x):\n return x in {"a","b","c"}','cell2','exec'),b)
        self.assertEqual(self.ns['code_key'](a['f']),self.ns['code_key'](b['f']))
    def test_checkpoint_safe_roundtrip(self):
        path=self.ns['CACHE_ROOT']/'checkpoints'/'test'/'latest.pt'
        rng=np.random.default_rng(42);m=torch.nn.Linear(2,1);opt=torch.optim.AdamW(m.parameters())
        state={'fold_key':'toy','epoch':1,'model':m.state_dict(),'optimizer':opt.state_dict(),
               'numpy_rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'cuda_rng':None}
        self.ns['artifact_write'](path,'toy',lambda p:torch.save(state,p),{'epoch':1},'epoch')
        q=self.ns['artifact_read'](path,'toy',lambda p:torch.load(p,weights_only=True,map_location='cpu'),
                                   lambda x:self.assertEqual(x['epoch'],1),'epoch')
        self.assertIsNotNone(q);self.assertTrue(torch.equal(q['model']['weight'],state['model']['weight']))
        rng2=np.random.default_rng();rng2.bit_generator.state=q['numpy_rng']
        self.assertEqual(rng.random(),rng2.random())
    def test_epoch_resume_matches_uninterrupted_toy_training(self):
        # Execute the actual notebook train_fold with a tiny stochastic head and fake audio.
        source=next(c.source for c in N.cells if c.cell_type=='code' and 'def train_fold(' in c.source)
        fn=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name=='train_fold')
        g=self.ns;g['nn']=torch.nn;g['CACHE_TRAIN_EPOCHS']=True
        class ToyHead(torch.nn.Module):
            def __init__(self,mode,adv):
                super().__init__();self.d=torch.nn.Dropout(.2);self.a=torch.nn.Linear(2,1);self.b=torch.nn.Linear(2,1)
            def forward(self,x,mask):
                z=self.d(x);return self.a(z).squeeze(-1),self.b(z).squeeze(-1)
        def batch(rows,augment,rng):
            x=torch.tensor([[float(i+1),float(rng.random()) if augment else .5] for i in rows.index],dtype=torch.float32)
            return x,torch.ones_like(x),torch.tensor(rows.label.to_numpy(),dtype=torch.float32),x[:,0]
        g['SpeechHead']=ToyHead;g['batch_audio']=batch
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'actual-train-fold','exec'),g)
        train=g['df'].iloc[:3];test=g['df'].iloc[3:];path=g['CACHE_ROOT']/'checkpoints'/'toy'/'latest.pt'
        fit=g['train_fold']
        expected=fit(train,test,'frozen',42,.1,True)
        write=g['artifact_write']
        def interrupted(path,key,writer,details,scope):
            write(path,key,writer,details,scope)
            if scope=='training_epoch' and details['epoch']==1:raise KeyboardInterrupt()
        g['artifact_write']=interrupted
        with self.assertRaises(KeyboardInterrupt):fit(train,test,'frozen',42,.1,True,path,'toy-fold')
        g['artifact_write']=write
        resumed=fit(train,test,'frozen',42,.1,True,path,'toy-fold')
        pd.testing.assert_frame_equal(expected,resumed)
    def test_prediction_speaker_coverage(self):
        df=self.ns['df']
        rows=[dict(setting=s,seed=42,fold=0,person=r.person,label=r.label,prob=.5,threshold=.5,model='MTEST')
              for s,corpus in [('E01','TORGO'),('E02','UA-Speech'),('E03','UA-Speech'),('E04','TORGO')]
              for r in df.drop_duplicates('person').query('corpus==@corpus').itertuples()]
        p=pd.DataFrame(rows)
        self.ns['validate_predictions'](p,df,model='MTEST')
        with self.assertRaises(ValueError):self.ns['validate_predictions'](p.iloc[:-1],df,model='MTEST')
        with self.assertRaises(ValueError):self.ns['validate_predictions'](pd.concat([p,p.iloc[:1]]),df,model='MTEST')
    def test_disabled_cache(self):
        self.ns['CACHE_ENABLED']=False
        self.ns['cached_features'](self.plan(),self.factory)
        self.ns['cached_features'](self.plan(),self.factory)
        self.assertEqual(self.calls,10)
        self.assertFalse(any(self.ns['CACHE_ROOT'].rglob('*.npz')))

if __name__=='__main__':unittest.main()
