# V12 caching and resumable execution

Open **`v12/dysarthria_TASLP_v12_standalone.ipynb`** in VS Code, select the
project's `.venv/bin/python` kernel, and restart the kernel after loading the
updated notebook. The cache implementation lives inside the notebook; it has
no new Python module dependency on V11.

## Configuration (already enabled)

```python
CACHE_ENABLED = True
CACHE_REFRESH = False
CACHE_REUSE_RESULTS = True
CACHE_SHARD_SIZE = 64
CACHE_VERIFY_AUDIO_CONTENT = False
CACHE_WAVEFORMS = False
CACHE_TRAIN_EPOCHS = True
```

Run the notebook normally. Every completed feature shard is persisted
atomically. Interrupt/stop and use Run All later: compatible completed result
tables are read directly; otherwise existing feature shards are verified and
only missing or damaged shards are extracted. The frozen encoder is
initialized lazily only if a feature shard needs computation.

- **CACHE_REFRESH:** restart the kernel and set True to rebuild requested
  artifacts once per kernel; it does not erase unrelated cache entries.
- **CACHE_REUSE_RESULTS:** set False to refit/rescore using the cached
  features. Intermediate training epochs may still resume unless
  `CACHE_TRAIN_EPOCHS=False`.
- **CACHE_VERIFY_AUDIO_CONTENT:** True additionally hashes each raw audio file
  at startup. The faster default checks resolved path, bytes, nanosecond
  modification and change times. A change invalidates affected shards;
  a change during a run is detected by stat checks. Strict hashing costs
  additional disk I/O.
- **CACHE_WAVEFORMS:** optional decoded 16 kHz mono audio cache, off by default
  to avoid duplicating large amounts of audio on disk.
- **CACHE_TRAIN_EPOCHS:** retains the latest verified epoch state (model,
  optimizer and RNGs) for an interrupted training fold. It is removed after
  the complete fold predictions have been safely persisted. Full encoder
  checkpoints can require substantial scratch space; turn this off if
  storage is limited.
- **MODELS, AUDIT_MODELS, TRAINABLE_TASKS:** choose a smaller list to run only
  the relevant experiments. If benchmarking a subset, note that the current
  aggregate benchmark CSV represents the models selected in that run.

## Cache layout

```text
v12/taslp_v12_outputs/cache/dysarthria_detection_v12/
  inventory.json                     # current inventory pointer and fingerprint
  inventories/<cohort-sha>.json       # source identities for each cohort
  weights/M01/<checkpoint-sha>.json   # exact model revision and file hashes
  features/<model>/<recipe-sha>/
    shards/<shard-sha>.npz            # recording identities + vectors
    shards/<shard-sha>.npz.json       # identity / checksum / shape information
    manifests/<plan-sha>.json         # completed plan and shard inventory
  runs/<task>/<run-sha>/
    result.csv                        # validated predictions or bootstrap results
    result.csv.json                   # checksum and experiment specification
  checkpoints/<training-arm>/<fold-sha>/latest.pt
  waveforms/                          # optional
  session_status.json                 # hits, misses, invalidations, writes
```

Actual Hugging Face weights use the standard existing Hugging Face cache.
The notebook prefers the local snapshot, pins the resolved immutable commit,
hashes its selected weight, config and preprocessor files, and loads the
exact local files. A missing checkpoint is downloaded only when
`ALLOW_DOWNLOAD=True`. `MODEL_REVISIONS` can explicitly pin a commit.
Older local checkpoints are not silently replaced by newly downloaded weights.

## Relationship to previous versions

- V4–V7: pipeline/source signatures and split/feature caching.
- V8: isolated run signatures, atomic NumPy/JSON/CSV/checkpoint artifacts; no
  cross-version feature substitution.
- V9: per-recording source and preprocessing fingerprints, waveform and
  encoder shards, verified checkpoint hashes.
- V11: 64-recording shards, verified IDs and finite values, source-only
  prediction artifacts and fold-level training resume.

V12 now follows the same principles while preserving its original
standalone implementation and experimental settings. Earlier V8–V11
feature representations are **not interchangeable** with V12's Hugging Face
last-layer pooling, audio preprocessing, and aggregation. Pre-cache V12
CSV outputs also lack exact feature/checkpoint/run provenance. They are
preserved but never silently imported as verified cache entries. The first
compatible run must compute the missing features once.

Cache keys incorporate actual audio identities, feature/intervention function
signatures, intervention doses and RNG recipe, exact checkpoint hashes,
sampling rate, software versions, device type and the speaker/data manifest.
Prediction keys also include feature-plan identity, source-only evaluation
recipe and seed list. Cached predictions must cover each expected physical
speaker once per evaluation setting and seed; probabilities, labels and
artifact checksums are validated.

The cache is local and covered by the repository's existing `**/cache/`
Git ignore rule. Use only one writer/notebook kernel per V12 output directory.
Do not delete the cache unless you intend to extract the features again.
It can grow considerably during the all-model, all-condition audit; invalidated
old versions remain on disk, and interrupted training states remain until
their fold completes. Adjust the experiment lists and decoded-waveform
setting to budget storage/compute.

## Verification

Run the local targeted tests:

```sh
.venv/bin/python -m unittest discover -s v12/tests -v
```

The test suite checks shard reuse, interruption/resumption, corruption
recovery, selective source invalidation, intervention/recipe/checkpoint
isolation, prediction coverage, result reuse/refresh, stable function
signatures, disabled caching and exact interruption/resume equivalence of
the actual `train_fold` logic using a small stochastic synthetic head.
This is not a full fine-tuning run.

Real-data warm-up and verification were also completed:

- M13 duration-only: all 38,756 recordings cached in 606 feature shards;
  complete four-setting, five-seed result (430 speaker predictions) saved
  and reused from a separate Python process with no extraction/refitting.
  Compared with the existing pre-cache CSV, all 430 prediction identities
  matched and maximum probability difference was approximately 1.11e-16.
- M01 WavLM Base: first 64 clean recordings cached and reused exactly,
  including across Python processes without loading the encoder.
- M01 0.5-second padding intervention: first 64 condition-specific vectors
  separately cached and reused exactly; clean and changed features are isolated.

The existing research CSVs were not overwritten during the warm-up.
Large remaining neural encoder/intervention sweeps and full GPU training
were not rerun; their caches populate progressively when the notebook runs.
This update does not claim new scientific or clinical validation.

## Runtime repair — 30 December 2026

The first full CPU sweep is very large: 38,756 recordings, 7 frozen neural
encoders, and 24 intervention conditions (6,511,008 nominal recording-condition
pairs; identical trim conditions share the feature cache). Five trainable arms
also require 60 folds each. Cache reuse makes subsequent runs faster, not the
first forward pass. Existing completed clean and unaffected intervention
artifacts retain their original keys. Do **not** delete the existing cache.

- E21/E22 and E28 now pad sub-2048-sample clips before the same pitch-preserving
  time stretch, cropping to the expected stretched duration. The actual failing
  TORGO recording at row 17566 has only 150 samples; previously it generated
  NaNs. A separate recipe key is used for these changed conditions. Older
  rate/roundtrip shards are migrated only after verifying their checksums,
  identities and finite features, and checking that each source has at least
  4096 decoded samples (both rate stages therefore use the unchanged path).
  Short/uncertain shards are recomputed; no recording is dropped or imputed.
- Microphone and prompt subsets without both corpora now evaluate applicable
  within-corpus settings instead of failing all settings. Subgroups with too
  few physical speakers in either class are explicitly marked not applicable.
- The default device remains CPU/CUDA as before, because changing device
  requires a separate cache. `DEVICE_OVERRIDE='mps'` is available as an
  explicit choice when PyTorch reports MPS support; check the printed device
  availability first. Do not mix device-specific feature results.
- For M10/M11, install the missing openSMILE dependency in the same VS Code
  kernel environment (network/package availability required):

  ```sh
  .venv/bin/python -m pip install -r v12/requirements-optional.txt
  ```

  Installing openSMILE does not invalidate the existing non-openSMILE caches.
  A missing dependency is reported explicitly. `ipywidgets` addresses the
  optional Jupyter progress-widget warning.

### Recommended targeted resume

Stop the running notebook, reopen the updated notebook, and restart its kernel.
If fixing only the currently failed M01 conditions, in Section 1 set:

```python
AUDIT_MODELS = ['M01']
AUDIT_CONDITION_IDS = ['E21', 'E22']
AUDIT_RUN_SUBGROUPS = False
TRAINABLE_TASKS = []
```

Keep `CACHE_ENABLED=True`, `CACHE_REFRESH=False` and `CACHE_REUSE_RESULTS=True`.
Keep the original `MODELS` list for the full benchmark output. Run from the
start; completed verified results are reused. Later restore the full defaults
(`AUDIT_CONDITION_IDS=None`, `AUDIT_RUN_SUBGROUPS=True`, all models and trainable
arms) to finish the complete research plan. Targeting is not equivalent to
completing the full audit. Per-encoder, per-condition, per-shard, per-fold
and per-epoch progress is printed clearly.

### M10/M11-only installation and resume

The openSMILE 2.6.0 Apple Silicon wheel is listed on official PyPI. However, the
managed execution environment could not resolve PyPI and the browser blocked the
wheel download. No substitute acoustic features have been used. Stop the active
V12 notebook before starting the standalone runner. Use the separate repaired
notebook `dysarthria_TASLP_v12_repaired.ipynb`: the open VS Code notebook autosaved
its old source over the first repair, so the separately named file protects the
changes. Both notebooks share the existing V12 cache; never run them concurrently.

From the project root, in a terminal with PyPI access:

```sh
.venv/bin/python v12/run_opensmile_baselines.py --install
```

The runner pins the packages already installed in the virtual environment during
installation, smoke-tests the real feature sets (88 eGeMAPSv02 functionals and
6,373 ComParE 2016 functionals), then runs only M10/M11 using the repaired
notebook's original feature extraction, speaker aggregation, five seeds, nested
CV and cache. It preserves pre-existing benchmark rows and failure records for
other models. With `--smoke-only` it verifies the feature sets without starting
full extraction. If using downloaded official wheels for all missing dependencies,
provide `--wheelhouse /path/to/wheelhouse` to install offline.

### openSMILE short-recording repair and parallel resume

After openSMILE 2.6.0 was installed, both feature sets passed their smoke tests,
but feature extraction stopped at row 17539 (686 samples, 42.875 ms). Its
unmodified eGeMAPSv02 and ComParE_2016 functionals were all NaN. The repaired
notebook now runs the unchanged openSMILE extractor first: any fully finite
vector is preserved exactly. Only if the vector is entirely NaN and the input
contains fewer than 1,600 samples does it right-pad the waveform with zeros to
1,600 samples (100 ms at 16 kHz) and extract again. Unexpected partially invalid
vectors, long inputs with nonfinite values, and unsuccessful repairs still raise
errors. The policy does not discard recordings or substitute feature values.

The actual cohort's 205 recordings shorter than one second were tested with
both feature sets: 31 failed short inputs were repaired, and 174 finite inputs
were verified numerically identical to the original extraction for each feature
set. The 31 inputs are from a single physical TORGO speaker; report this
concentration and consider a sensitivity analysis excluding the exceptionally
short recordings when interpreting the acoustic baseline results.

All fully finite, checksum-verified older M10 and M11 shards are compatible with
this repair because the first extraction returns those same vectors. A new
recipe key isolates the corrected features from earlier incomplete plans; the
older shards are migrated without re-extraction. Each repaired row is recorded
in shard metadata and the completed run exports `opensmile_short_audio_repairs.csv`
and `opensmile_completion.json`. Four independent CPU workers (configurable via
`OPENSMILE_WORKERS`) accelerate uncached feature extraction while preserving
manifest order. A 128-recording test confirmed exact feature-vector equivalence
between serial and parallel extraction for both feature sets. This changes
execution speed, not the speaker-disjoint evaluation protocol.

**Verified completion (30 December 2026):** both M10 and M11 finished all
38,756 recordings, 606 feature shards per model (274 migrated and 332 newly
computed), and 430 validated predictions per model. The benchmark now contains
240 rows (12 frozen/baseline models × 4 settings × 5 seeds) with zero entries in
`failures.csv`. A separate invocation reused both verified result artifacts
without feature extraction and wrote the 62-row repair audit (31 unique
recordings across two models). The actual resumed extraction times were
approximately 2.7 minutes for M10 and 3.5 minutes for M11. The upstream audit,
paired bootstrap and trainable-arm sections remain separate experiments; this
completion does not imply that the entire V12 roadmap has finished.
