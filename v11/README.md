# V11 dysarthria shortcut research (in progress)
Run from repository root with the existing environment. No previous version is modified. Scientific results are exploratory and local only.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python v11/run_v11.py all-local
.venv/bin/python -m v11.evaluation.clinical
.venv/bin/python -m unittest discover -s v11/tests -v
```

Individual driver stages: prepare, raw, reference, reference-transfer, baselines [--model M13 --setting E04], wavlm, projection, increment, diagnostics, report, registry. The cheap baseline runs resume by config, source data, code and split hash; raw waveform descriptors resume in 500-recording shards. The source-only fold model lock is persisted before target feature scoring. Registry is evidence gated rather than counting code as scientific completion.

- PROJECT_AUDIT.md — history, data, hardware, limits
- MASTER_EXPERIMENT_PLAN.md — prioritized remaining studies
- experiment_registry.csv — all 79 active items
- model_registry.json — 14 model IDs
- RESULTS.md — actual completed results and limitations
- NEXT_STEPS.md — resource and exact commands
- publication/literature/ — preliminary screening and reference audit
- publication/manuscript/ — non-submission-ready draft
- outputs/publication/ — source CSVs, vector PDFs, 300-DPI PNGs
- outputs/private/ — restricted local outputs (ignored); no redistribution without permission.

Required historical artifacts and both authorized local corpus releases are not downloaded by this driver. Current UA primary M3 is normalized release; all other channels and full set of mechanisms pending. Never use target performance for model selection. Read analysis_plan.json before extending.

## Roadmap extension (23 December 2026)
Open `notebooks/dysarthria_v11.ipynb` in VS Code; default **reuse** mode displays
the actual new local results. Set **selected** to run the new stages, or
**run-local** to rebuild all supported local stages. See `ROADMAP_COMPLETION.md`
for the exact scope, findings, and remaining scientific gates. Added stages:
`roadmap-cached`, `roadmap-baselines`, `roadmap-audio`, `roadmap-summary`,
`roadmap-followup`, `roadmap-layers`, `roadmap-report`.
