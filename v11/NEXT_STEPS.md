# Remaining execution
The installed torch build provides the model interfaces, but the extra weights are missing and DNS access is unavailable. Obtain model weights using an authorized network and place the exact torchaudio files in the V11 cache locations recorded in outputs/audit/encoder_smoke.log; verify hashes on arrival. Do not repurpose historical V9 HuBERT numbers. Run with supported GPU accelerator and sufficient disk. Commands:
```sh
.venv/bin/python v11/run_v11.py encoder --model M03 --allow-download
.venv/bin/python v11/run_v11.py encoder --model M05 --allow-download
.venv/bin/python v11/run_v11.py encoder --model M02 --allow-download
.venv/bin/python v11/run_v11.py encoder --model M04 --allow-download
.venv/bin/python v11/run_v11.py encoder --model M06 --allow-download
# Create a separate V11 environment with optional deps; do not alter .venv.
python3 -m venv v11/.venv
v11/.venv/bin/pip install -r v11/requirements.txt -r v11/requirements-optional.txt
v11/.venv/bin/python v11/run_v11.py optional --model M10
v11/.venv/bin/python v11/run_v11.py optional --model M11
v11/.venv/bin/python v11/run_v11.py optional --model M07 --allow-download
# CUDA machine with authorized local artifacts, verified portable environment, and sufficient scratch:
python v11/run_v11.py finetune --model M01_matched
python v11/run_v11.py finetune --model M09
python v11/run_v11.py finetune --model M08
```
M02–M06 adapter has actual M01 interface smoke only; M07/M10/M11 optional adapters are not execution validated. LoRA and full-fine-tune real-weight synthetic backward smokes passed; full-scale matched training/checkpoint recovery untested. GPU preflight before running; a complete CUDA dependency lock and disk-efficient checkpoint retention policy still need validation. The Mac pins may not be portable to CUDA.
After reviewer models, implement unmet counterfactuals E19–E30 and robust sham/independent time stretch, official prompt verification, full representation probes, mitigation and robustness in registry dependency order. Pending/partial items are not represented as validated. Literature: obtain remaining original full texts, complete eligibility and full-text extraction for 18 screened studies, confirm evaluation units/subsets and source lock; verify final journal detailed author guidelines/format and source [42] reference numbering. Approve an equivalence margin before analysis. All data stay local until rights confirmed.

## 23 December roadmap extension
The formerly pending E-ID code paths have been added; see `ROADMAP_COMPLETION.md`
and the notebook. Run the notebook in selected mode to rebuild the local scopes.
For expensive real-weight mechanism studies:
```sh
.venv/bin/python v11/run_v11.py roadmap-layers --model M03 --budget 2
.venv/bin/python v11/run_v11.py roadmap-layers --model M05 --budget 2
.venv/bin/python v11/run_v11.py roadmap-audio --model M01 --budget 2
.venv/bin/python v11/run_v11.py roadmap-summary --model M01
# repeat waveform sweep and summary for M03/M05 once exact weights are present
.venv/bin/python v11/run_v11.py registry
.venv/bin/python v11/run_v11.py finalize
```
These are explicitly scoped, deterministic pilots. Increase the recording budget
only with a prespecified reviewed protocol. Full matched encoder training,
independent speech preservation, and clinical gates remain as described.
