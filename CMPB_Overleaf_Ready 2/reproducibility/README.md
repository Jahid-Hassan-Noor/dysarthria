# Locked cross-corpus audit files

This folder accompanies the manuscript. It contains the five TORGO-fitted deployment heads and scalers, their recorded SHA-256 hashes and thresholds, inner-fold and outer-fold TORGO speaker IDs and predictions, and UA-Speech M3 per-speaker predictions. Each seed has 15 outer TORGO speakers and 28 UA-Speech speakers. The inner-fold file has 12 training speakers for each of 25 outer folds.

The deployment/v8_torgo_model_lock.json file lists the model and scaler hashes, TORGO-derived thresholds, pretrained encoder hash, and the primary M3 channel. Model and scaler files are stored at the paths named in the lock, relative to this folder. SHA256SUMS checks the files in this folder. The pretrained WavLM binary and raw corpus audio are not redistributed.

The reference_run_manifest.json file records the primary run configuration with portable paths. The plans in analysis_plans/ have different timing: the V10.3 rate plan preceded that intervention; V10.4 and V10.5 describe exploratory follow-ups specified after main results were seen. audit_manifest.json maps each copied file to the project source. The lock concerns this fixed-model run. Earlier project exposure to UA-Speech limits claims of independent external validation, and this archive does not prove the historical timing of that exposure.

The split IDs, predictions, hashes, and plans permit recalculation and inspection of the reported results without access to the raw speech recordings. Re-running acoustic feature extraction requires authorized access to TORGO and UA-Speech.

## Exploratory TORGO prompt matching

`prompt_match/selection_ids.csv` lists the 1,305 selected recordings (87 for each of 15 physical speakers), with local recording IDs, relative paths, array-microphone identifiers, SHA-256 digests of normalized prompt text, and raw and processed durations. It contains no transcript text. `speaker_scores.csv` contains the original and restricted per-speaker predictions by seed and analysis arm. The package also includes per-seed metrics, the 2,000-draw paired physical-speaker bootstrap table, duration features and distributions, annotation coverage, and the original inventory's annotated prompt mix. These are exploratory outputs on the same 15 speakers.

The transcript mapping came from the pinned third-party [np-torgo CSV](https://huggingface.co/datasets/jindaznb/np-torgo/resolve/c8727bcc236e546df3bc8551a67f71e1c1596408/torgo%20%281%29.csv), SHA-256 `b07df83c13ce4a3f114dbf1d469419b234716974df1f83d6e1f2c44a0ac5cc47`. The generated local `torgo_prompts.csv` mapping has SHA-256 `43e2fc9a4ff0aa5cce6fee8a62df821048f9380557c20cebf8fb1fcb70a81a71`. Path alignment found 16,394 of 17,630 recordings, with no duplicate four-field identities or disagreement between simultaneously recorded microphones. The original TORGO `prompts/` files were unavailable in the local audio mirror and workspace, so transcript accuracy was not independently checked against them. The [official corpus page and terms](https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html) govern access; this archive omits audio, the third-party CSV, and transcript text.

To regenerate with authorized local data from the repository root:

1. Run `python3 v10/v10.5/build_torgo_prompt_map.py` to download and hash-check the pinned CSV and align it to `v8/v8_publication_completion/frozen_reference/run/features/usable_metadata.csv`.
2. Run `python3 v10/v10.5/prompt_match.py` to select the 87 shared prompts, score the saved nested speaker folds, and recalculate the paired bootstrap with 2,000 diagnosis-stratified physical-speaker draws (seed `20261021`). This requires the local TORGO audio mirror, frozen embeddings, and locked outer checkpoints.
3. Run `python3 CMPB_Overleaf_Ready/reproducibility/rebuild_prompt_audit.py` to copy only shareable derived outputs, update the manifest and checksums.
4. Run `python3 CMPB_Overleaf_Ready/reproducibility/verify_audit.py` to check archive integrity and headline AUCs. If the original TORGO archives with `prompts/` are obtained, compare each selected speaker/session/utterance transcript with those files before claiming independent prompt validation.

The original duration AUC of 0.964 uses the unmatched inventory. The exploratory 0.825 estimate jointly restricts prompt, microphone, and recording count; its change cannot be assigned to prompt mix alone.

Run `python3 verify_audit.py` from any directory to verify all file checksums, the five model hashes and thresholds, fold separation, the two primary mean AUCs, and the prompt-match selection and score tables.
