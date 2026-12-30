# Dysarthria detection research

This repository contains the code, executed notebooks, publication figures, and compact result tables for a sequence of dysarthria detection experiments. The main studies use speech recordings from **TORGO** for training and internal evaluation, and the official **UASpeech** corpus for locked external evaluation where the protocol permits it. The later versions focus on speaker-independent evaluation and on whether duration, recording conditions, or background audio can explain apparent discrimination.

**Start here:** Read the [V10.5 results](v10/v10.5/RESULTS.md) for the latest exploratory follow-ups, including prompt-matched TORGO duration. The [V10 publication tables and figures](v10/publication/) summarize the frozen reference model and its comparisons. The notebooks retain executed outputs, so the saved findings can be inspected without downloading the datasets.

The [manuscript revision suggestions](MANUSCRIPT_REVISION_SUGGESTIONS.md) supply a revised abstract and conclusion plus shorter Tables 7 and 10, with the original wording and reasons for each change. Compact views of the densest repository tables are in [`v10/publication/tables/`](v10/publication/tables/); their linked CSVs retain full precision.

## Reproducibility status

The V4–V9 folders document historical development. V10 is the frozen publication reference; V10.4 and V10.5 contain secondary, post hoc analyses. The reference uses frozen WavLM Base representations, a speaker-attention head, nested physical-speaker folds, and thresholds selected inside training folds. The public repository contains code and compact results, while licensed audio, extracted features, and checkpoints remain local.

| Stage | Command | Required inputs | Verified status |
| --- | --- | --- | --- |
| Lightweight checks | `python -m unittest -q tests.test_v10_4_reproducibility` | Python 3.12 and `requirements-ci.txt` | PASS in a fresh local CI environment (10 tests); remote CI NOT TESTED |
| Local preflight | `.venv/bin/python v10/v10.4/preflight.py` | Pinned environment, frozen V8/V10 inputs, TORGO audio | PASS on the research machine; BLOCKED on a fresh clone |
| Frozen-input audit | `.venv/bin/python v10/v10.4/run_v10_4.py audit` | 159 manifest entries, including 158 frozen inputs | PASS on the research machine; BLOCKED on a fresh clone |
| V10 reference training | Run the executed [`v10/dysarthria_10.ipynb`](v10/dysarthria_10.ipynb) | Authorized corpora, frozen V8 cache and weights | NOT TESTED in this audit |
| V10.4 secondary analyses and report | `.venv/bin/python v10/v10.4/run_v10_4.py all` | Frozen inputs and authorized TORGO audio | PASS on the research machine; BLOCKED on a fresh clone |
| V10.5 prompt-matched TORGO duration | `.venv/bin/python v10/v10.5/build_torgo_prompt_map.py` then `.venv/bin/python v10/v10.5/run_v10_5.py prompt_match` | Frozen inputs, TORGO audio, pinned public text index | PASS on the research machine; BLOCKED on a fresh clone |

See [REPRODUCIBILITY_AUDIT.md](REPRODUCIBILITY_AUDIT.md) for commands, hashes, remaining limits, and the distinction between a validated local rerun and public-clone reproduction. The dataset-free [GitHub Actions workflow](.github/workflows/reproducibility.yml) passed its synthetic tests on [run 43566370131](https://github.com/Jahid-Hassan-Noor/dysarthria/actions/runs/43566370131); it does not reproduce the licensed-data experiments.

## Repository guide

| Path | Contents |
| --- | --- |
| [`v4/`](v4/)–[`v6/`](v6/) | Historical notebook experiments and their small saved figures/results. |
| [`v7/`](v7/) | Methodology repair, grouped speaker evaluation, external validation code, and selected publication outputs. |
| [`v8/`](v8/) | Main WavLM speech-only notebook, publication workflow code, figures, and tables. |
| [`v9/`](v9/) and [`v9/v9_publication/`](v9/v9_publication/) | Active-speech experiment, generated publication products, and feasibility audit. |
| [`v10/`](v10/) | Frozen V8-preserving reference study, diagnostics, and publication products. |
| [`v10/v10.4/`](v10/v10.4/) | Secondary analyses, Python modules, result summaries, and figures. |
| [`v10/v10.5/`](v10/v10.5/) | Prompt-matched duration and background intervention follow-ups. |
| [`tests/`](tests/) | Repository-level publication checks; V8-specific tests are under [`v8/tests/`](v8/tests/). |

The version folders are retained because later analyses refer to frozen inputs and earlier protocols. The large local artifacts were left in place on the research machine but are excluded from Git: raw corpora, downloaded dataset shards, caches, extracted embeddings, pretrained weights, checkpoints, archives, and most recording-level predictions. The committed outputs are intended for reviewing results, not for resuming a full training run from a fresh clone.

## Results and figures

The figures below are included in this repository and display directly on GitHub. ROC-AUC measures how well scores rank speakers across possible thresholds; balanced accuracy averages sensitivity and specificity at a chosen threshold. The five TORGO seeds reuse the same 15 physical speakers, so they are repeated evaluations of one small cohort.

### V10.4: threshold, duration, and background controls

![Three V10.4 charts: threshold rule, duration increment, and background-edge control](v10/v10.4/outputs/figures/fig01_v10_4_saved_and_background.png)

The left panel shows mean balanced accuracy of **0.854** with the original threshold and **0.818** with Youden J; the paired confidence interval for the change includes zero. In the middle, adding V10 scores to a fitted duration stack raises AUC from **0.896** to **0.921**, but the gain of **0.025** has a 95% speaker-bootstrap interval of **[-0.104, 0.196]**. At right, a classifier trained on low-energy recording edges reaches **0.804 AUC** versus **0.721** for locked speech heads on the same source recordings. The paired interval includes zero, and those edges may contain speech. See the [V10.4 analysis](v10/v10.4/RESULTS.md).

### V10.4: duration-spread intervention

![V10.4 locked-model response to changing duration spread and speaker-level effects](v10/v10.4/outputs/figures/fig02_v10_4_spread_intervention.png)

Changing each speaker's within-speaker duration spread shifted the model's scores: mean high-spread minus low-spread logit was **-0.192**. Yet the same-length audio-processing control produced a larger typical absolute score shift (**0.690**) than the spread comparison (**0.065**), and its AUC fell from **0.864** to **0.761**. The predeclared artifact control failed, so the intervention is **inconclusive** as evidence of a duration mechanism.

### V10: speech model versus duration-only comparator

![TORGO ROC-AUC and balanced accuracy for V10 and the duration-only comparator](v10/publication/figures/fig16_paired_duration_v10_2.png)

The duration-only comparator ranks TORGO speakers better by point estimate (**0.964 AUC** versus **0.850** for V10). At their selected thresholds, V10 has higher balanced accuracy (**0.854** versus **0.689**). The paired speaker-bootstrap intervals for both differences include zero. Ranking and thresholded classification therefore tell different parts of the story, and duration remains an important potential confound. See the [paired interval table](v10/outputs/v10_2/duration_paired_speaker_bootstrap_ci.csv).

### V10.5: TORGO prompt- and microphone-matched duration

![Matched TORGO duration AUC and full raw-duration distributions](v10/v10.5/outputs/prompt_match/fig01_prompt_matching.png)

Using 87 identical prompts and the array microphone for every one of the 15 speakers, the raw-duration baseline reached **0.825 AUC**, versus **0.964** on the original unmatched recordings. The paired change was **−0.139 [95% speaker-bootstrap CI −0.393, +0.057]**. Word-only and multiword-only matched baselines reached **0.879** and **0.811** AUC. Joint matching lowered the near-perfect estimate by point estimate, while a duration signal remains within the matched subset. This exploratory result uses a path-aligned third-party TORGO text index; see the [V10.5 findings](v10/v10.5/RESULTS.md).

### V10: locked UASpeech M3 evaluation

![V10 UASpeech M3 ROC and precision-recall curves across five seeds](v10/publication/figures/fig07_uaspeech_m3_roc_pr.png)

Across **28 UASpeech speakers**, mean ROC-AUC is **0.966** and precision-recall AUC is **0.976**. At the locked threshold, balanced accuracy is **0.860**, sensitivity **0.720**, and specificity **1.000**: strong ranking still leaves some dysarthric speakers undetected at that threshold. This is a locked cross-corpus evaluation of a previously evaluated corpus, not a new prospective cohort. See the [M3 metric table](v10/publication/tables/table05_uaspeech_m3.md).

### V9: why its M3 result is unavailable

![V9 UASpeech M3 speakers below the required 20 eligible recordings](v9/v9_publication/figures/fig09_m3_fixed_budget_feasibility.png)

V9 required **20 eligible one-second recordings per speaker**. The bars show the **15 of 28** M3 speakers below that line, including several with none. Thus V9 does **not** report an M3 performance estimate under this protocol. Its evidence requirement differs from V10's; the two versions' M3 results cannot be compared as if they used the same protocol. See the [V9 feasibility audit](v9/v9_publication/README.md).

These results show discrimination under the evaluated V10 protocol, while the duration, background, and processing controls leave the source of that discrimination unresolved. A high AUC alone does not establish a clinical dysarthria mechanism. No dataset is needed to view these saved figures. For a rerun, use authorized TORGO and UASpeech copies and restore the frozen artifacts named in the version documentation. For more detail, browse the [V10 tables and figures](v10/publication/), [V9 publication outputs](v9/v9_publication/), or the executed [V10](v10/dysarthria_10.ipynb), [V9](v9/dysarthria_v9.ipynb), and [V8](v8/dysarthria_v8.ipynb) notebooks.

## Set up a local environment

Run commands from the repository root. The pinned dependency list was validated with Python 3.12.14 on a local Apple Silicon environment; it is a compatible local execution environment, not a complete historical lockfile. The frozen V8 manifest records librosa 1.0.0 and TorchAudio 2.11.0; other historical package versions are not fully recorded. PyTorch device selection in the notebooks falls back to CPU when MPS is unavailable. Linux CPU/CUDA installation and a clean installation of the full list have not been tested here.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-mac.txt
.venv/bin/python -m jupyter lab
```

Set the dataset locations **before** starting a notebook kernel:

```bash
export TORGO_DATASET_PATH="/absolute/path/to/TORGO"
export UASPEECH_DATASET_PATH="/absolute/path/to/UASpeech"
```

`TORGO_DATASET_PATH` should point to the corpus folder containing `F_Con`, `F_Dys`, `M_Con`, and `M_Dys`. `UASPEECH_DATASET_PATH` should point to the official UASpeech directory with the normalized control and dysarthric channel folders. The V8 notebook documents the path defaults and other runtime options in [`v8/README.md`](v8/README.md). Set environment variables in the shell that launches Jupyter, or set them before the dataset-loading cell and restart the kernel.

For the primary historical workflow, open [`v8/dysarthria_v8.ipynb`](v8/dysarthria_v8.ipynb) and run cells in order. Its publication workflow and external evaluation require the raw corpora, the pretrained WavLM Base weights, and the local frozen-reference artifacts described in [`v8/README.md`](v8/README.md). Follow the version-specific README before attempting another version; these experiments are not interchangeable one-command runs.

The V10.4 runner is now located at:

```bash
.venv/bin/python v10/v10.4/run_v10_4.py all
```

Its stages are `audit`, `reanalyses`, `background`, `spread`, and `report`. The path and manifest checks work from the current repository layout. A fresh GitHub clone still needs the frozen V8/V10 caches and checkpoints excluded from Git, plus local TORGO WAV files and WavLM weights. The `audit` stage lists missing frozen inputs before a rerun. See [`v10/v10.4/README.md`](v10/v10.4/README.md) and [`v10/v10.4/source_manifest.json`](v10/v10.4/source_manifest.json) for the required paths. The saved V10.4 tables and figures remain available without rerunning it.

## What GitHub contains

The `.gitignore` keeps datasets and machine-specific working files local. In particular, this repository does **not** distribute TORGO or UASpeech audio, the downloaded EasyCall data, model weights, training checkpoints, feature arrays, cache trees, or large per-recording prediction exports. Publication PNG/PDF figures, their source tables, compact metrics and audits, notebooks, and code are included. Some provenance manifests retain hashes and paths for excluded files so that a full local rerun can verify the original frozen inputs after they are restored.

The project is research software and its saved results are not a clinical diagnostic tool.
