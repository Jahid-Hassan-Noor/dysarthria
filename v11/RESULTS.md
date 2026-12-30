# V11 interim results (exploratory, verified outputs only)

## Cohort and reproduced reference
43 physical people: TORGO 15; official UA-Speech M3 28. 38,756 recording rows. Five repeated seeds do not increase the independent sample size. Cached inference with the original frozen V10 heads passed both corpora (75 and 140 repeated speaker predictions, absolute maximum discrepancy 5.55e-8 and 8.78e-8). No fresh historical training or feature extraction.

## New four-setting benchmark
Mean five-seed speaker ROC-AUC; not pooled recording metrics. Fixed-C logistic on speaker summaries, source-only preprocessing and threshold; M01 mean model is **not** V10 attention.

| Comparator | TORGO held-out | TORGO→UA | UA held-out | UA→TORGO |
|---|---:|---:|---:|---:|
| WavLM Base mean + logistic | .907 | .969 | 1.000 | .839 |
| MFCC | .868 | .810 | .987 | .500 |
| Duration | .961 | 1.000 | .998 | .929 |
| Combined descriptors | .864 | .944 | .982 | .679 |
| Count only | .843 | .600 | .575 | .857 |
| Silence proxy | .796 | .985 | .936 | .875 |
| Energy/amplitude | .850 | .554 | .510 | .679 |
| Spectral + zero crossing | .675 | .872 | .967 | .232 |
| Strict spectral only | .693 | .872 | .948 | .446 |
| Sex only | .277 | .521 | .346 | .527 |
| Active duration proxy | .896 | .872 | .999 | .714 |
| Preprocessed duration | .971 | .974 | .975 | .911 |

Sources: outputs/publication/benchmark_mean.csv and per_seed_metrics.csv, fig01_four_settings; individual run artifacts under outputs/private. AUC alone is not threshold performance: WavLM reverse-transfer sensitivity 1.000, specificity .114, balanced accuracy .557. Duration forward transfer AUC 1.000 but balanced accuracy .653. Sex-only and low spectral reverse transfer are retained; no sign flip after inspection.

WavLM mean vs duration paired physical-speaker bootstrap differences (2,000 paired diagnosis-stratified draws): TORGO −.054 [−.232,.089]; TORGO→UA −.031 [−.103,.000]; UA +.002 [.000,.012]; UA→TORGO −.089 [−.375,.143]. These are descriptive non-simultaneous intervals (no equivalence or confirmatory significance claim). See outputs/statistics/paired_auc.csv.

## Additional executed V11 studies
- **E06 diagnostic**: MFCC recording-level random split vs speaker-disjoint mean AUC, TORGO .837 vs .577; UA .984 vs .947. Overlap: all 15/28 speakers in random arm; zero in grouped arm. This intentionally invalid random control is never a primary estimate.
- **E07 LOSO**: common WavLM .839 TORGO and 1.000 UA; duration .964 and 1.000. Nested source-only threshold; selected four models, five seeds.
- **E18 incremental feature-level comparison**, distinct from historical score stacking: WavLM + duration relative to duration alone ΔAUC −.054, −.031, +.002, −.071. WavLM + descriptors relative to descriptors alone +.043, +.026, +.018, +.179. Wide paired intervals and small samples; no confirmatory claims; feature dimensionality differs. See outputs/statistics/incremental_auc.csv.
- **E40/41/46/47**: last-four-layer speaker-mean duration/dysarthria probes and linear projection. Mean Spearman duration pre/post: .744/.509 (TORGO), .799/.727 (TORGO→UA), .888/.784 (UA), .807/.514 (UA→TORGO). Corresponding AUC .907/.875, .969/.933, 1/1, .839/.804. Projection leaves residual duration information and is not a causal intervention on the original detector. No claim clinical improvement.
- **E64/66/67/68/69/70**: descriptive official UA intelligibility errors, sex-stratified counts, locked operating point sensitivity, calibration bins, risk/coverage and cross-model error agreement. No clinically validated selective threshold, independently rated severity or calibrator was fitted.

## Historical findings retained
V10.3 speaking-rate and V10.4 duration-spread experiments remain inconclusive due to larger processing-control responses. V10.5 verified path alignment to third-party prompts, not official transcripts; 87 shared prompts reduced raw duration AUC .964→.825 with interval crossing zero. Background quiet-frame perturbations change frozen-head outputs but potentially alter weak speech. Do not claim a pure recording-background mechanism or that eliminating duration improves clinical validity.

## Limitations
Four complete configurations under the new common protocol (M01 mean, M12–14) and additional cue variants. M01 is partial as the intended attention-vs-common-head cross-setting comparison remains; M02–M11 scientific executions blocked by absent weights/optional dependencies or CUDA/storage. The 79-type framework is not fully complete; registry explicitly distinguishes partial vs validated. No prospective untouched validation, independent clinical severity labels, complete literature benchmarking, or verified submission-ready manuscript. Most interventions and mitigation studies remain pending. Figures/CSV are locally generated derived data, not cleared for public distribution.

## New post-preprocessing locked-head padding intervention (E24/E29)
Prespecified five identity-hash-selected recordings per speaker (215 total). Original waveform samples exactly preserved; zero padding 0.5/1/2 seconds before and after, no cropping/retrimming. Fresh identity embeddings match historical cache (max relative L2 1.51e-5, predefined gate 0.001). This controlled artificial padding simultaneously changes silence and total duration, not independently; no claim of actual natural-silence mechanism. TORGO subset AUC at 0/.5/1/2 s: .861/.796/.821/.771; UA M3 .975/.911/.837/.680. UA 2 s paired AUC difference −.295 [−.503,−.117]; mean logit change +1.209 [+.405,+1.991]. TORGO 2 s ΔAUC −.089 [−.361,+.193]. UA speaker mean shifts nondecreasing with dose for 12/28 (not universal) and TORGO 4/15. Descriptive paired intervals unadjusted; subset only. Source: outputs/statistics/padding_metrics.csv, padding_effects.csv, padding_logit_ci.csv, padding_monotonicity.csv; figure 12.

## Recording budget E56 (common WavLM only)
Each test speaker's subset is ranked by a fixed hash per seed; training and threshold retain complete source recordings, including within folds. Mean AUC for 1/5/10/20/50 recordings: TORGO .750/.832/.857/.900/.886; TORGO→UA .736/.884/.927/.928/.951; UA .971/.996/.998/.999/1.000; UA→TORGO .711/.821/.829/.868/.846. No independent draws treated as participants; additional model budgets pending. Source: outputs/statistics/recording_budget.csv; figure 13.

## Roadmap extension results (23 December 2026)
See `ROADMAP_COMPLETION.md` for verified aggregate outputs, expanded matched
subsets, all-layer probes, source-only calibration/abstention, paired microphone
scores, acoustic intervention and mitigation pilot, permutation/Holm, and
remaining gates. New figures 14–18 and their source tables are in
`outputs/publication/`. The artifact gate failed in 15/16 acoustic time-stretch
comparison cells: the prior inconclusive mechanism conclusion is retained.
