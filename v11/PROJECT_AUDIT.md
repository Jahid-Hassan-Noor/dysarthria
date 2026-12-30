# V11 project audit — 22 December 2026

## Scope and preservation
V11 is isolated under `v11/`. Existing uncommitted changes in README, .gitignore, V10.5 scripts/results, tests, and CMPB_Overleaf_Ready were present before work and not reset. No historical experiment was retrained or overwritten. The original 159-item V10.4 preflight passed before and after V11 (see `outputs/audit/preflight.log` and `postflight.log`). This does not prove every historical file is bitwise preserved: only the frozen manifest was exhaustively hash-checked. Git status retains the original modified/untracked paths plus V11. No Git commit or push was made.

The supervisory roadmap was read, including the 79 active E IDs (E05 retired), models M01–M14 and literature L01–L10. `experiment_registry.csv` classifies each individual experiment and cites historical evidence where present. `experiment_applicability.csv` is a preliminary applicability map; refine the broad model/setting entries before unavailable mechanism studies.

## Historical review and reusable components
| Version | Evidence / status | Reuse and limits |
|---|---|---|
| V4–V6 | `v4/dysarthria-v4.ipynb`, `v5/dysarthria_v5.ipynb`, `v6/dysarthria_v6.ipynb` plus backups and official UA inventory under V6 outputs | historical notebook exploration; not direct V10-comparable; no rerun |
| V7 | `v7/README.md`, `v7/outputs/v7_final_model_lock.json`, corrected architecture and split audits | physical speaker grouping and locked external methodology; session-level arm diagnostic only |
| V8 | `v8/README.md`, `v8/v8_publication_completion/frozen_reference/snapshot_manifest.json`, frozen run/features and weights | reusable WavLM Base, acoustic features, masks, speaker heads, published protocol |
| V9 | `v9/README.md`, `v9/v9_publication/v9_final_research_audit.json` | active-speech experiments and HuBERT exploratory only; different preprocessing, not direct comparison |
| V10 | `v10/outputs/reference_training/v10_primary_freeze.json`, `v10_reference_reproduction.json`, `v10/outputs/external/M3_speaker_predictions.csv`, `v10/publication/traceability_manifest.json` | existing reference preserves historical training; 75 TORGO and 140 UA locked predictions re-inferred from cached features |
| V10.3 | `v10/outputs/v10_3_rate/rate_intervention_summary.json` | inconclusive tempo control, retain |
| V10.4 | `v10/v10.4/RESULTS.md`, `source_manifest.json`, spread/background/increment summaries | duration-spread intervention artifact gate failed; edge classification not proof of dependence |
| V10.5 | `v10/v10.5/RESULTS.md`, `outputs/prompt_match/coverage.json`, `outputs/prompt_match/speaker_scores.csv` | 87 shared prompts; matched result and background quiet-frame intervention exploratory; annotation remains third-party and speech contamination possible |
| Manuscript | `CMPB_Overleaf_Ready/main.tex`, `references.bib`, `Supplementary_Material/Supplementary_Material.tex`, reproducibility manifests | historical CAS/Elsevier source preserved; V11 draft separate; no claim full line-by-line source verification |

Read root README, FINAL_PUBLICATION_CHECKLIST and REPRODUCIBILITY_AUDIT; version documents captured in `outputs/audit/version_docs.txt`; notebook filenames/cell counts/execution counts/headings/hashes in `outputs/audit/notebook_inventory.json`. This is targeted audit and structural inventory, not exhaustive line-by-line inspection of every historic notebook cell or large artifact.

## Environment
Apple Silicon arm64; Python 3.12.14; torch 2.14.0; 16 GiB RAM, ~3.3 GiB available at initial probe, 10 logical CPUs; ~91 GiB free at initial check. Current process could not access MPS or CUDA. Installed requirements passed pip check and 16 pinned historical packages. Exact current package metadata in environment.json. transformers, peft, opensmile absent. Checkpoint DNS lookup to download.pytorch.org failed (curl exit 6). No unauthorized corpus downloads.

### Resource estimates (not measured full run)
Existing frozen arrays are memory-mapped, ~0.95 GB across both corpora (38,756 × 4 × 1,536 × float32), plus compact acoustic arrays. Additional Base encoder shards ~0.95 GB/model uncompressed; Large ~1.27 GB/model (four layers mean+SD of 1,024 features). Add weight files roughly 0.4 GB Base and 1.2–1.3 GB Large. CPU feature runtime must be benchmarked with a timed representative batch after obtaining checkpoint; 38,756 files × observed seconds/recording. MPS may be present on host but inaccessible to this process. Full WavLM training 94.4M backbone parameters, >1.1 GB for model+Adam states alone per checkpoint plus gradients/activations; across 260 inner and final fits per matched configuration retained checkpoints can exceed 200 GB. Reserve separate 350–450 GB scratch per full-fine-tuned arm and CUDA GPU with 16–24 GB or more, verify actual memory/time from pilot. No reduction in outer folds, seeds or test recordings is authorized. LoRA smoke shows 738,049 trainable parameters including head; current checkpoint format still stores frozen backbone. Fine tuning budget proposed and fixed before scientific execution, must be reviewed.

## Data and tests
38,756 recording manifest rows: TORGO 17,630 / 15, UA-Speech normalized M3 21,126 / 28. Full raw-release waveform RMS, peak, 20 ms energy-frame speech/silence proxy computed for every row with identity checks. Official UA word-code metadata, available intelligibility, sex, channel and provenance retained; independent severity labels unavailable. TORGO official per-utterance prompt files unavailable; third-party index path alignment is not independent verification. UA raw duration refers to the normalized released recording container. All private recording paths, predictions, fold details and checkpoints stay locally ignored by Git.

47 historical tests passed (25 root + 22 V8). V11 12 substantive tests passed, including target-label flip invariance, exact partitions, hashes, geometry, paired bootstrap and figures. Real WavLM inference and LoRA/full-fine-tune synthetic waveform backward smokes passed (M09 738,049 and M08 94,381,937 trainable parameters including head). Tests and outputs do not establish external prospective clinical validation. Tests do not cover full GPU training recovery or all unimplemented interventions.
