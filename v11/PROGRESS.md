# Progress snapshot
- Phase 1: Audit completed to targeted files/notebook inventory, preserved frozen inputs, 47 existing tests pass. Not every history cell exhaustively reviewed.
- Phase 2: Manifest, descriptors, splits, source-only training locks, feature caching, resumption, hashes, atomic writes, 12 V11 tests.
- Phase 3: Frozen reference reproduction on cached features complete; extra weights absent DNS-blocked. Torchaudio adapter, optional Whisper/openSMILE adapter, matched frozen/full/LoRA code; real LoRA/full-fine-tune synthetic backward smoke only.
- Phase 4: Four settings complete for common WavLM mean, MFCC, duration, combined descriptor baseline, eight other cue variants, and four partial layer probes; not all 14 models.
- Phase 5: Six shortcut experiments validated within defined scope; LOSO, random-split diagnostic, source-only increment and paired comparisons executed; matching not expanded beyond historic work.
- Phase 6: Prior artifact-control failures preserved; added controlled artificial post-preprocessing padding; other counterfactuals pending.
- Phase 7: Last-four WavLM speaker-level duration projection/probes executed, other representation investigations pending.
- Phase 8: Source-only linear projection experiment executed; full shortcut-aware training/mitigation pending.
- Phase 9: Descriptive clinical/threshold/calibration/error/LOSO analyses and speaker-bootstrap contrasts, incomplete robustness and inferential analyses.
- Phase 10: Partial literature screening, 18 retrieved records with priority-source extraction, working manuscript draft, source-linked figures and supplementary tables. Not a final submission.
See experiment_registry.csv and model_registry.json for truth, NEXT_STEPS.md for execution commands.

Additional execution: E24/E29 post-preprocessing padding of 215 recordings with actual locked V10 heads, identity gate passed, paired logit and AUC effect intervals computed. E56 common WavLM budgets 1/5/10/20/50 in four settings. These remain scoped partial analyses, not full factorial or all-architecture validation.

23 December: all 79 active E IDs have an implementation path or explicit gate;
new local analyses and five figures were executed. Registry: 6 VALIDATED,
67 PARTIAL, 6 BLOCKED, no PENDING. See ROADMAP_COMPLETION.md. This is code
coverage and scoped evidence, not completion of all 79 scientific experiments.
