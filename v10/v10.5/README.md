# Dysarthria V10.5 exploratory confound follow-ups

V10.5 adds prompt-matched duration analysis and speech-preserving background interventions to the frozen V10 speech-only detector. These are exploratory follow-ups, not original pre-specified analyses. V10.4 and earlier inputs remain read-only. The WavLM encoder, outer-fold heads, deployment heads, and thresholds are unchanged.

## Run

From the repository root:

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_v10_5_followups.py' -v
.venv/bin/python v10/v10.5/build_torgo_prompt_map.py
.venv/bin/python v10/v10.5/run_v10_5.py all
```

Stages are `prompt_match`, `background_torgo`, and `background_uaspeech`. Individual modules can also be run directly. Outputs are under `v10/v10.5/outputs/`, with CSV source data and PNG/PDF figures. `analysis_plan.json` fixes the intervention and statistical recipe.

The builder downloads a pinned, text-only [public TORGO index](https://huggingface.co/datasets/jindaznb/np-torgo) and checks its SHA-256 before aligning all 16,394 index rows to frozen WAV identities by original speaker, session, microphone, and utterance filename. It checks duplicate identities, speaker agreement, and paired-microphone transcript agreement. The local audio-only release has no prompt files; 1,236 of its 17,630 recordings are not annotated in this index. The downloaded `torgo_prompts.csv` is local and ignored by Git. A separately verified map can still be passed with `--prompt-map PATH` (columns: `source_id` or `relative_path`, and `prompt_id` or `transcript`). An utterance sequence number across speakers is not a prompt identity.

The matched analysis uses the **array microphone for all speakers**, selected without labels because it has the largest exact shared-prompt set: 87 prompts (74 words, 13 multiword sentences), one recording per prompt and speaker. It compares raw and frozen-preprocessed duration distributions, retrains the original four-statistic logistic baseline in the saved speaker-disjoint nested folds on all prompts and separately by prompt type, and scores cached matched WavLM features with the corresponding locked outer-fold heads. Incremental stacking is withheld because matched-subset inner-fold WavLM predictions do not exist. This is an exploratory analysis of a small matched subset using a third-party prompt index, not a validation of the index against the original TORGO prompt files.

For the intervention, three recordings per speaker are chosen from the existing V8 low-energy-edge selections, subject to a post-trim quiet-frame gate. Original, sham, neutralized, cross-source swapped, half-intensity, and double-intensity waveforms are encoded. Only low-energy samples in the actual WavLM-bound waveform change, with 5 ms fades to limit boundary clicks. The sham performs the same mask-based copy while restoring the original samples exactly. Each condition is scored by the saved TORGO held-out heads or the TORGO-trained UASpeech M3 deployment heads, with their locked thresholds. UASpeech labels are used only for final evaluation and stratified uncertainty.

`snr_proxy_db` is the foreground-frame RMS divided by quiet-frame RMS, not a source-separated SNR. Low-energy edges and frames may contain speech; the waveform integrity test proves preservation only outside the edited frames. Three utterances per speaker limit power. Five seeds repeat the same speakers, so intervals resample physical speakers rather than treating seeds as independent observations.
