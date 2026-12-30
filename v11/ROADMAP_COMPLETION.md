# V11 roadmap completion update — 23 December 2026

## Open in VS Code

Open `v11/notebooks/dysarthria_v11.ipynb` from the project root and select
`.venv/bin/python` (Python 3.12). The notebook remains a project notebook; it
uses the authorized local corpus releases, frozen V8/V10 artifacts and V11 Python
modules. No library or network copy of restricted data was made.

- `EXECUTION_MODE = "reuse"`: inspect verified saved results (default).
- `EXECUTION_MODE = "selected"`: execute the new roadmap stages, in order.
- `EXECUTION_MODE = "run-local"`: rebuild original and new local stages.
- `MECHANISM_MODELS = ["M01"]` (or M03/M05 with exact local weights): optional
  expensive full waveform-pilot sweep. `EXTRA_LAYER_MODELS = ["M03","M05"]`
  enables real recording-aligned cross-model CKA when checkpoints exist.
- `OPTIONAL_MODELS` and `FINE_TUNE_MODELS` retain their original explicit opt-ins.

All 79 active E IDs have an implementation path or explicit gate; E05 is retired.
The registry is an evidence inventory, not a scientific-completion counter:
**6 VALIDATED, 67 PARTIAL, 6 BLOCKED** after local execution. There are no
blank code paths or PENDING entries. PARTIAL means a covered scope is not
the complete experimental design. Blocked means a scientific prerequisite is absent.

## New implemented/executed scopes

| Stage | IDs and actual local scope |
|---|---|
| roadmap-cached | E16 metadata, E17/E75 paired intervals, E20/E31–E35/E37/E39 matched diagnostic subsets, E40–E43 recording probes, E45 within-layer CKA, E48 duration-bin balanced source summaries, E61 source size, E74 last vs last-four, E76/E78 target-speaker permutation + Holm, E79 exact class-wise precision |
| roadmap-baselines | E06 additional deliberately overlapping vs grouped recording-level splits; E07 eight additional LOSO descriptor variants; E39 explicit sex/diagnosis-balanced diagnostic subset; E56 M12–14 recording budgets |
| roadmap-audio | E15/E19/E21–E30/E44/E49–E55/E58–E60 waveform pilot: 86 recordings / 43 speakers, independent WSOLA + phase vocoder, controls, same/opposite donor background swap, low-pass, noise, resampling, 8-bit quantization; source-only acoustic head; matched nuisance-aware training arms |
| roadmap-summary | E21/E22/E30 round-trip artifact check; E23 spread comparison; E25 matched donor contrast; E28 rate×added-silence interaction; E29 dose monotonicity |
| roadmap-followup | E08 seed dispersion; E36/E38 paired duration definitions; E44 real WavLM padding displacement; E57 paired historical channel predictions; E67 source-OOF calibration; E68 source-locked abstention; E73 matched recording-attention/mean head; E63/E65 independent severity and E77 approved-margin gates |
| roadmap-layers | E40/E41/E43 all 12 actual WavLM layers, 86 recordings, held-out speaker groups; E45 cross-encoder adapter pairs exact recording IDs, waiting for another verified encoder |
| roadmap-report | Figures 14–18 with source CSVs, vector PDF, PNG at 300 DPI, hash traceability |

### Interpretation of key observed results

- Shared-prompt diagnostic WavLM AUC (E01/E02/E03/E04) was 0.893, 0.974,
  1.000 and 0.696. Equal-duration-histogram diagnostic AUC was 0.836, 0.851,
  1.000 and 0.821. TORGO shared prompts: 88 per speaker; joint array prompt
  count 87 per speaker, joint head 9. UA word-code matching: 255 per speaker.
  These are **label-blind, target-attribute-informed diagnostic subsets**,
  not independent external validation. The TORGO transcript mapping is
  third-party, not verified official ground truth.
- In the 86-recording acoustic pilot the average within-speaker duration SD
  decreased from 0.399 to 0.082 seconds, with the round trip restoring the
  original duration SD. This does not establish a clinically pure duration intervention.
- 15 of 16 time-stretch comparison cells failed the descriptive probability-shift
  artifact gate (round trip >= intended rate-change effect). Neither algorithm
  establishes a causal speaking-rate mechanism; independent pitch and speech-content
  validation is absent. Energy-active samples are preserved exactly in the
  available quiet-frame swap conditions, but possible weak speech contamination remains.
- The matched acoustic mitigation arms do not show consistent clean discrimination
  improvement. They are not end-to-end WavLM mitigation. The original-duration
  nuisance regression target is used in the gradient-reversal pilot.
- The target-speaker permutation test uses 9999 draws with the same permutation
  across seeds and Holm adjustment across eight exploratory association tests.
  It is not a paired superiority test, nor confirmatory evidence of a causal effect.
- Several UA microphone channels have fewer than 28 people (M2 23, M4 26,
  M8 27); channel comparisons use each channel's exact paired M3 cohort and
  check checkpoint and threshold equality. No fresh all-channel extraction is claimed.

## Exact remaining blockers

| ID | Requirement | Why blocked / next action |
|---|---|---|
| E45 | Cross-model CKA | Second verified encoder extraction on the identical recording IDs; run roadmap-layers for M03/M05 after obtaining weights. |
| E63/E65 | Independent severity / mild dysarthria | No verified independent clinical severity labels. Supply `v11/configs/verified_severity.csv` with speaker,severity,source,verified (unique physical-speaker ID, true verification and documented source). Intelligibility is not severity. |
| E71 | Matched frozen/full/LoRA | CUDA and scratch, exact checkpoint and training budget. Use existing finetune driver on supported hardware. |
| E72 | Base/Large comparisons | Exact verified pretrained weights and full common-protocol execution. |
| E77 | Equivalence | Clinically justified approved margin prior to future confirmatory evaluation. Supply `v11/configs/equivalence_approved.json` with auc_margin, clinical_rationale, approved_by, approval_date. The implemented conservative interval-bounds check is descriptive, not formal TOST. |

M02–M07, M10–M11 remain blocked by weights/optional dependencies as previously
documented; M08/M09 require CUDA and scratch. Many PARTIAL experiments require
full representative SSL sweeps, independent speech-preservation checks, and more
recording coverage. M01/M03/M05 real-waveform mechanism adapters are runnable,
but only the local acoustic pilot and the prior WavLM padding, new WavLM all-layer
and cached benchmark studies have been executed. No full-model validation or
clinical recommendation is implied. All literature L01–L10 entries remain
preliminary pending primary full-text verification, exact evaluation unit and
eligibility; no unverified metrics were created.

## Reproducibility

The new local stages use the five original seeds, physical-speaker partitions
and source inner OOF thresholds. Aggregate CSVs are under
`outputs/statistics/roadmap_*`; private recording selections, fold predictions
and embeddings are under ignored `outputs/private/roadmap_*`. Figure data
and hashes reside in `outputs/publication/roadmap_traceability.json`.
The previous frozen V10.4 artifacts and old project versions were not edited.
22 V11 unit tests passed (12 previous + 10 roadmap tests as reported by unittest).

Notebook verification: the local execution sandbox refused the TCP socket
binding needed to launch a Jupyter kernel (PermissionError). The notebook's
code cells are additionally checked in sequence in the project Python
interpreter; VS Code kernel launch itself must be checked on the user's host.

In-process validation completed successfully: all 27 code cells executed in
order with saved display outputs, and the notebook schema validated; no cell
error outputs. Jupyter kernel launch remains untested due to sandbox sockets.
