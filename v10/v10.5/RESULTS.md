# Dysarthria V10.5: exploratory follow-up findings

These analyses follow the frozen V10.4 study and were not original pre-specified analyses. The speech-only WavLM weights, saved held-out TORGO heads, TORGO-trained UASpeech M3 deployment heads, and decision thresholds were unchanged. Five seeds reuse the same physical speakers; bootstrap intervals resample people within diagnosis, not seeds.

## A. TORGO prompt-matched duration

The [official corpus documentation](https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html) distinguishes non-words, short words, restricted sentences, and unrestricted sentences and specifies per-utterance `prompts/` files. The local WAV-only mirror lacks those files. A pinned [public TORGO text index](https://huggingface.co/datasets/jindaznb/np-torgo) supplied original speaker/session/microphone/utterance paths and prompt text. Exact path alignment, without matching sequence numbers across speakers, covered **16,394 of 17,630** frozen recordings and all 15 speakers. There were no duplicate source identities or disagreements between simultaneous microphones. The third-party index was not independently checked against the original `prompts/` files.

The array microphone yielded **87 exact shared prompts**: 74 single words and 13 multiword sentences. One deterministic recording was selected for every speaker and prompt, yielding **87 recordings per speaker** (1,305 total). This is 7.4% of the original recording inventory. The duration baseline used the same four features, class-balanced logistic fit, saved nested physical-speaker folds, and inner-fold threshold rule as the original comparison.

In the **original annotated inventory**, the speaker-weighted multiword share was **25.1% for controls** and **23.4% for dysarthric speakers** across both microphones; on the array microphone alone it was **25.1% and 22.2%**. Simple word-versus-sentence proportions therefore were similar, with controls slightly higher. Annotation coverage was unequal: **95.1%** of control and **89.1%** of dysarthric recordings overall (array: **94.6%** and **85.3%**). Unannotated recordings may include other TORGO prompt types, so the full-corpus composition is not established. The speaker and group audits are in `original_prompt_mix_by_speaker.csv` and `original_prompt_mix_by_group.csv`.

| TORGO condition | Recordings per speaker | Mean five-seed held-out speaker ROC-AUC | Balanced accuracy |
| --- | ---: | ---: | ---: |
| Original duration baseline, unmatched | Unequal | 0.964 | 0.689 |
| Prompt- and array-matched raw duration | 87 | **0.825** | 0.548 |
| Matched single words, raw duration | 74 | 0.879 | 0.732 |
| Matched multiword sentences, raw duration | 13 | 0.811 | 0.559 |
| Matched frozen-preprocessed duration | 87 | 0.786 | 0.518 |
| Original WavLM detector, unmatched | Unequal | 0.850 | 0.854 |
| Matched WavLM detector | 87 | 0.750 | 0.632 |

For matched raw duration minus the original duration baseline, the paired speaker-bootstrap AUC difference was **−0.139 [95% CI −0.393, +0.057]**. Thus the point estimate fell substantially after prompt and microphone matching, but the small cohort does not establish a nonzero change. Both word-only and sentence-only baselines still ranked speakers above chance by point estimate; their differences from the original baseline also had intervals crossing zero. The matched WavLM AUC was 0.750, and its difference from matched raw duration was −0.075 [−0.354, +0.225]. All five seeds reuse the same people.

The raw-duration distributions retain different tails despite identical prompts. The pooled dysarthric/control medians were **2.40/3.00 s** across all prompts, while their 95th percentiles were **9.47/6.15 s**. For words alone, the medians were **2.10/2.85 s** and 95th percentiles **4.15/3.62 s**; for multiword sentences they were **7.43/5.55 s** and **15.73/7.58 s**. The descriptive in-sample AUC of speaker duration SD fell from 1.000 on the original data to **0.893** after matching, with overlap between patients and controls. These distributions and the full duration tail are saved in `outputs/prompt_match/duration_distribution.csv` and `fig01_prompt_matching.pdf`.

Joint matching lowered the original near-perfect point estimate, but this comparison also changes recording count and selects a smaller annotated subset. It cannot isolate which change caused the decline. It does not attribute the residual matched signal to dysarthria alone: speaking rate, pauses, recording boundaries, and the third-party annotations remain possible contributors. Matched WavLM inner-fold predictions are unavailable, so incremental stacking on this subset is not estimated.

## B. Speech-preserving background interventions

Three predeclared, hash-ranked recordings per speaker were taken from the V8 objectively selected quiet-edge set, subject to at least 100 ms of quiet frames remaining after the frozen trim. A different-speaker, same-microphone donor was selected without diagnosis labels. Interventions were applied to the exact post-trim waveform encoded by WavLM, with 5 ms fades at quiet-frame boundaries. Original and sham were identical by construction. The complements of edited frames were bit-identical, durations were unchanged, and no clipping or non-finite samples were observed.

| Corpus and condition | ROC-AUC | Balanced accuracy | Sensitivity | Specificity | Brier | ECE10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TORGO original/sham | 0.586 | 0.489 | 0.750 | 0.229 | 0.361 | 0.396 |
| TORGO neutralized | 0.596 | 0.493 | 0.900 | 0.086 | 0.331 | 0.351 |
| TORGO swapped | 0.521 | 0.434 | 0.725 | 0.143 | 0.395 | 0.433 |
| TORGO half intensity | 0.579 | 0.498 | 0.825 | 0.171 | 0.374 | 0.394 |
| TORGO double intensity | 0.614 | 0.518 | 0.750 | 0.286 | 0.341 | 0.373 |
| UA-Speech M3 original/sham | 0.915 | 0.826 | 0.760 | 0.892 | 0.147 | 0.165 |
| UA-Speech M3 neutralized | 0.951 | 0.747 | 0.987 | 0.508 | 0.151 | 0.206 |
| UA-Speech M3 swapped | 0.943 | 0.875 | 0.827 | 0.923 | 0.106 | 0.128 |
| UA-Speech M3 half intensity | 0.870 | 0.763 | 0.787 | 0.738 | 0.180 | 0.193 |
| UA-Speech M3 double intensity | 0.923 | 0.862 | 0.800 | 0.923 | 0.122 | 0.140 |

Values are means of five seed-pooled speaker metrics on this **three-recording subset**, not replacements for the original full-cohort performance estimates. TORGO's subset baseline AUC of 0.586 is much lower than the published full-cohort 0.850, so its intervention effects have limited generality.

Paired, diagnosis-stratified physical-speaker bootstrap comparisons against sham (2,000 draws):

| Corpus, intervention | Mean logit change [95% CI] | ROC-AUC change [95% CI] | Locked decisions changed |
| --- | ---: | ---: | ---: |
| TORGO neutralized | +0.226 [-0.381, +1.003] | +0.011 [-0.111, +0.104] | 15/75 repeated speaker-seed evaluations |
| TORGO swapped | -0.118 [-0.843, +0.881] | -0.064 [-0.271, +0.089] | 12/75 |
| TORGO half intensity | +0.370 [+0.056, +0.732] | -0.007 [-0.086, +0.064] | 5/75 |
| TORGO double intensity | -0.313 [-0.588, -0.066] | +0.029 [-0.025, +0.086] | 2/75 |
| UA-Speech neutralized | +2.384 [+1.673, +3.114] | +0.036 [-0.023, +0.121] | 42/140 repeated speaker-seed evaluations |
| UA-Speech swapped | +0.130 [-0.325, +0.643] | +0.028 [-0.016, +0.093] | 9/140 |
| UA-Speech half intensity | +1.132 [+0.763, +1.584] | -0.045 [-0.114, -0.003] | 14/140 |
| UA-Speech double intensity | +0.003 [-0.346, +0.445] | +0.008 [-0.028, +0.051] | 9/140 |

UA-Speech neutralization increased sensitivity but reduced specificity from 0.892 to 0.508; the paired specificity difference was -0.385 [95% CI -0.600, -0.185]. The detector clearly responds to low-energy waveform changes while speech is present, beyond the exact sham copy. The cross-source swap's mean logit and AUC intervals include zero in both corpora. These data therefore support **sensitivity to manipulated quiet-frame content and intensity**, especially on UA-Speech, but do not isolate a recording-background mechanism: low-energy frames and donor edges may contain weak speech, and some altered acoustic cues may arise from replacement despite the fades.

Quiet frames covered 41.7% of TORGO and 43.4% of UA-Speech samples on average, but only 0.32% and 1.33% of waveform energy respectively. Maximum edited-frame energy fractions were 2.22% and 7.18%. This quantifies a small energy footprint, not proof that every edited sample was speech-free. SNR values in `waveform_diagnostics.csv` are speech-frame/quiet-frame RMS proxies, not reference-separated SNR. Three recordings per speaker substantially reduce power and, for TORGO, change the evaluated content distribution.

## Manuscript implications

- Report the prompt- and array-matched duration AUC of 0.825 alongside the original 0.964, the paired interval, and the word/sentence distribution checks. Qualify claims of a near-perfect duration ceiling to the original unmatched sample.
- Add the intervention as an exploratory follow-up: UA-Speech locked predictions move when low-energy frames are modified after trimming, including large neutralization-related decision changes. Describe the strong sensitivity/specificity tradeoff, not only AUC.
- Avoid claiming a pure background-artifact cause. State that quiet-frame speech contamination and the small per-speaker subset leave mechanism identification inconclusive. A larger, independently speech-verified segment set and verified TORGO prompts are needed before a causal claim.

No manuscript or supplementary file was changed. Full per-seed metrics, paired confidence intervals, speaker scores, waveform checks, source data tables, PNG/PDF figures, and source hashes are under `v10/v10.5/outputs/` and `provenance.json`.
