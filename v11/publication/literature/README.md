# Protocol-aware literature screening — preliminary
The supervisor's roadmap (Dysarthria_Experimental_Roadmap_Final.docx, page 9) defines L01–L10. A targeted literature search retrieved 18 distinct records (not a systematic exhaustive search). The screening CSV records provenance and uncertainty; only the three priority studies and Kadirvelu et al. have substantive primary-text extraction. Incomplete entries are **screening leads**, not eligible final benchmark rows. Distinguish binary detection, severity classification and recognition; no comparison of WER to detection accuracy or speaker AUC.

| ID | Scope | Status |
|---|---|---|
| L01 | Identify TORGO detection studies | PARTIAL |
| L02 | Identify UA-Speech detection studies | PARTIAL |
| L03 | Contemporary SSL models | PARTIAL |
| L04 | Traditional acoustic features | PARTIAL |
| L05 | Speaker-disjoint status | PARTIAL |
| L06 | Performance, sample size, evaluation unit | PARTIAL |
| L07 | Leakage risk and shortcuts | PARTIAL |
| L08 | Transfer direction | PARTIAL |
| L09 | Research gaps | PARTIAL |
| L10 | Protocol-aware final table | PARTIAL — screening CSV is not final |

Schu et al. directly examined recording confounds and independently trained non-speech classifiers. Javanmardi et al. studied fine-tuning and bidirectional transfer; their balanced detection accuracy is not equivalent to speaker-level AUC. Korzekwa et al. used LOSO and report both word- and speaker-level detection. Kadirvelu et al. studied severity using a speaker-identity regularization objective, not binary detection. The V11 contribution is therefore not merely use of SSL or cross-corpus testing; it must distinguish cue availability, encoded information, counterfactual detector dependence and mitigation, with identical split/control conventions. A final novelty claim requires remaining full-text screening and interventions.

Do not claim that all 18 are eligible or fully verified. The initial 18-record screening falls within the requested range; complete eligibility checks and full-text extraction remain pending. No extra corpus was used in computational experiments. Sources accessed 2026-12-22.

Journal scope: IEEE Signal Processing Society's [TASLP scope](https://signalprocessingsociety.org/publications-resources/ieee-transactions-audio-speech-and-language-processing) includes audio/speech classification and ML, and encourages reproducibility; fit is plausible, not acceptance. Confirm current detailed author guidelines and indexing before submission.
