# Supplementary material (working draft)
S1. Data cohort and source inventory: outputs/audit/data_manifest.json; private recording manifest and split definitions remain local.
S2. All per-seed metrics: outputs/publication/per_seed_metrics.csv. Metrics computed once per physical speaker per seed, then averaged across seeds.
S3. Paired AUC confidence intervals: outputs/statistics/paired_auc.csv; incremental features outputs/statistics/incremental_auc.csv.
S4. Probe/projection summary: outputs/statistics/duration_projection.csv, last-four-layer position not full encoder depth.
S5. Diagnostic leakage and LOSO: outputs/statistics/utterance_split_diagnostic.csv, outputs/statistics/loso.csv.
S6. Clinical descriptive errors: outputs/statistics/intelligibility_errors.csv and failure_agreement.csv, thresholds and calibration figures.
S7. Historical artifact controls preserved separately (V10.3 rate, V10.4 spread and V10.5 background and prompt matching); not new V11 intervention results.
S8. Reproducibility: audit logs, frozen-input preflight, reference rescoring, config and hashes, data rights.
S9. Controlled padding: configs/padding.json, outputs/audit/padding.json, output statistics padding_metrics.csv, padding_effects.csv, padding_logit_ci.csv and padding_monotonicity.csv. Subset 215 recordings; identity gate satisfied.
S10. Recording-budget sensitivity: outputs/statistics/recording_budget.csv, 1/5/10/20/50 per physical test speaker, fully source-locked.
