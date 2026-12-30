"""Install/resume only M10/M11 using the actual V12 notebook protocol.

Run in the project virtual environment. Stop any active V12 notebook first:
this runner and the notebook share the same version-isolated cache directory.
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / 'v12' / 'dysarthria_TASLP_v12_repaired.ipynb'
MODELS = ('M10', 'M11')


def install_open_smile(wheelhouse: Path | None = None) -> None:
    """Install from PyPI or a supplied wheelhouse; protect all existing versions."""
    installed = sorted({f'{d.metadata["Name"]}=={d.version}' for d in md.distributions()
                        if d.metadata.get('Name') and d.version})
    with tempfile.TemporaryDirectory() as temp:
        constraints = Path(temp) / 'existing-versions.txt'
        constraints.write_text('\n'.join(installed) + '\n')
        command = [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                   '--no-cache-dir', '--timeout', '15', '--retries', '1',
                   '--constraint', str(constraints), 'opensmile==2.6.0']
        if wheelhouse:
            command.extend(['--no-index', '--find-links', str(wheelhouse.resolve())])
        subprocess.run(command, check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True)


def smoke_test() -> None:
    import numpy as np
    import opensmile
    y = (.1 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000)).astype(np.float32)
    print('openSMILE version:', opensmile.__version__, flush=True)
    for mid, feature_set, width in [('M10', opensmile.FeatureSet.eGeMAPSv02, 88),
                                    ('M11', opensmile.FeatureSet.ComParE_2016, 6373)]:
        smile = opensmile.Smile(feature_set=feature_set,
                                feature_level=opensmile.FeatureLevel.Functionals)
        vector = smile.process_signal(y, 16000).to_numpy()
        if vector.shape != (1, width) or not np.isfinite(vector).all():
            raise RuntimeError(f'{mid} smoke test produced invalid shape or non-finite features: {vector.shape}')
        print(f'{mid}: {feature_set.name}, {width} finite functionals — PASS', flush=True)


def notebook_namespace() -> dict:
    os.chdir(ROOT)
    notebook = json.loads(NOTEBOOK.read_text())
    cells = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
    prefixes = ('from pathlib import Path', '# V12_CACHE_ENGINE', 'CHECKPOINTS =',
                'from sklearn.model_selection import cross_val_predict')
    ns = {'__name__': '__main__'}
    for prefix in prefixes:
        matching = [s for s in cells if s.startswith(prefix)]
        if len(matching) != 1:
            raise RuntimeError(f'Cannot uniquely locate V12 definition cell {prefix!r}')
        exec(compile(matching[0], str(NOTEBOOK), 'exec'), ns)
    if not ns['CACHE_ENABLED'] or ns['CACHE_REFRESH'] or not ns['CACHE_REUSE_RESULTS']:
        raise RuntimeError('Enable the notebook cache, disable refresh and enable result reuse before running.')
    return ns


def merge_model_rows(existing, incoming, model):
    """Replace only one model's rows; leave other model rows untouched."""
    import pandas as pd
    if existing is None:
        return incoming.copy()
    if list(existing.columns) != list(incoming.columns):
        raise ValueError('Existing benchmark schema does not match new benchmark schema')
    return pd.concat([existing.loc[existing.model != model], incoming], ignore_index=True)


def publish_repair_report(ns: dict) -> None:
    """Materialize a per-recording padding audit from completed cache manifests."""
    pd = ns['pd']
    records, models = [], {}
    for mid in MODELS:
        plan = ns['clean_plan'](mid)
        folder = ns['CACHE_ROOT'] / 'features' / mid / plan['recipe_key']
        manifest = json.loads((folder / 'manifests' / f"{plan['key']}.json").read_text())
        if not manifest['complete'] or manifest['records'] != len(ns['df']):
            raise RuntimeError(f'{mid} feature cache is not complete')
        migrated = 0; count = 0
        for key in manifest['shards']:
            details = json.loads((folder / 'shards' / f'{key}.npz.json').read_text())['details']
            migrated += int('migrated_from_recipe' in details)
            count += int(details['records'])
            for repair in details.get('feature_repairs', []):
                row = ns['df'].loc[int(repair['row'])]
                records.append({'model': mid, **repair, 'corpus': row['corpus'], 'person': row['person']})
        if count != len(ns['df']):raise RuntimeError(f'{mid} shard record count mismatch')
        models[mid] = {'recordings': count, 'feature_width': manifest['feature_width'],
                       'shards': len(manifest['shards']), 'migrated_shards': migrated,
                       'repaired_recordings': sum(r['model'] == mid for r in records),
                       'recipe_key': plan['recipe_key'], 'plan_key': plan['key']}
    columns=['model','row','recording_id','original_samples','padded_samples','policy','corpus','person']
    ns['atomic_csv'](ns['OUT'] / 'opensmile_short_audio_repairs.csv',pd.DataFrame(records,columns=columns))
    dependencies={name: md.version(name) for name in ('opensmile','audinterface','audformat','audobject','audresample','audeer','audmath','audiofile','numpy','pandas','librosa','soundfile')}
    ns['atomic_json'](ns['OUT'] / 'opensmile_completion.json',{'models':models,'dependencies':dependencies,
        'cohort_signature':ns['COHORT_SIGNATURE'],'audio_signature':ns['AUDIO_SIGNATURE'],
        'sample_rate':ns['SR'],'padding_policy':'original finite functionals unchanged; all-NaN clips below 1600 samples zero-padded to 1600; otherwise fail',
        'unique_repaired_recordings':len({r['recording_id'] for r in records})})
    print('Saved short-audio repair audit:',len(records),'model-recording repairs',flush=True)


def run_baselines() -> None:
    ns = notebook_namespace()
    pd = ns['pd']
    out = ns['OUT']
    summary_path, failure_path = out / 'benchmark.csv', out / 'failures.csv'
    summary = pd.read_csv(summary_path, float_precision='round_trip') if summary_path.exists() else None
    failures = (pd.read_csv(failure_path) if failure_path.exists()
                else pd.DataFrame(columns=['model', 'error']))
    ns['verify_all_sources']()
    failed = []
    for mid in MODELS:
        print(f'\n=== Resuming {mid} exclusively ===', flush=True)
        try:
            plan = ns['clean_plan'](mid)
            spec = {'feature_plan': plan['key'], 'cohort': ns['COHORT_SIGNATURE'],
                    'seeds': ns['SEEDS'],
                    'protocol': ns['code_key'](ns['speaker_features'], ns['fit_source'],
                                               ns['evaluate'], ns['validate_predictions']),
                    'runtime': ns['RUNTIME']}
            def compute():
                vectors = ns['clean_vectors'](mid, plan)
                return ns['evaluate'](ns['speaker_features'](ns['df'], vectors, mid), mid)
            pred = ns['cached_frame'](f'benchmark_{mid}', spec, compute,
                lambda p: ns['validate_predictions'](p, ns['df'], model=mid),
                publish=out / f'{mid}_predictions.csv')
            incoming = pred.groupby(['model','setting','seed']).apply(ns['metrics']).reset_index()
            summary = merge_model_rows(summary, incoming, mid)
            ns['atomic_csv'](summary_path, summary)
            failures = failures.loc[failures.model != mid].copy()
            ns['atomic_csv'](failure_path, failures)
            ns['cache_status']()
            print(incoming.groupby('setting').mean(numeric_only=True).drop(columns='seed'), flush=True)
        except Exception as exc:
            failed.append(mid)
            failures = pd.concat([failures.loc[failures.model != mid],
                                  pd.DataFrame([{'model': mid, 'error': repr(exc)}])], ignore_index=True)
            ns['atomic_csv'](failure_path, failures)
            print(f'{mid} failed: {exc!r}', file=sys.stderr, flush=True)
    ns['verify_all_sources']()
    if failed:
        raise RuntimeError(f'Incomplete models: {", ".join(failed)}. Completed cache shards remain resumable.')
    publish_repair_report(ns)
    print('Both M10 and M11 complete. Existing benchmark rows preserved.', flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install', action='store_true', help='Install openSMILE 2.6.0 if not already installed')
    parser.add_argument('--wheelhouse', type=Path, help='Install offline from a directory of official compatible wheels')
    parser.add_argument('--smoke-only', action='store_true', help='Verify feature sets without full feature extraction')
    args = parser.parse_args()
    try:
        if args.install or args.wheelhouse:
            try:
                md.version('opensmile')
            except md.PackageNotFoundError:
                install_open_smile(args.wheelhouse)
        smoke_test()
        if not args.smoke_only:
            run_baselines()
    except (ImportError, subprocess.CalledProcessError, RuntimeError, OSError) as exc:
        print(f'openSMILE baseline runner stopped: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
