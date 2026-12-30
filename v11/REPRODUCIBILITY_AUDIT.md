# V11 reproducibility audit
- Before/after V10.4 frozen-manifest preflight: PASS 159 entries, original five seeds and 25 outer folds.
- Root old tests: PASS 25; V8 tests: PASS 22; V11 tests: PASS 12. Logs and exit codes in outputs/audit.
- V10 TORGO locked-head cached inference: PASS 75 predictions, max absolute CPU error 5.55e-8 (tolerance 1e-5).
- V10 UA-Speech M3 deployment lock: verified checkpoint and scaler hashes, PASS re-inference 140 predictions, max absolute error 8.78e-8.
- No fresh V10 feature extraction or training. Historical reference uses attention; V11 common model uses utterance mean and fixed-C speaker logistic.
- Fixed V11 source splits, original TORGO partitions, 5 declared seeds; target labels never influence model/scaler/threshold fitting. Source-only deployment inner OOF threshold lock written before target scoring for current benchmark runs. Target labels flipped in unit test without changing source fit, threshold or target probabilities.
- Raw feature shards identity-checked, V11 aggregate artifacts SHA256; CSV runs and model lock per fold. For optional encoders, resume shards by source IDs, checkpoint and preprocessing hashes; no full-run validation under unavailable resources.
- Separate current dependency record and artifact manifest; no claim reproducibility from a clean clone. Non-Mac/CUDA execution and full fine-tuning recovery remain untested.
- Source-data CSVs for generated figures and metrics traceability; no restricted data distributed. Review all derived outputs for license compliance before sharing.

23 December: ten additional roadmap tests passed alongside the previous V11
suite (22 total). New aggregate and private evidence is separated, layer
probe source checkpoint and recording scopes are audited, and figures 14–18
have hash-linked numerical sources. See ROADMAP_COMPLETION.md.
