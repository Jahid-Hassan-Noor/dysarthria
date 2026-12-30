CMPB manuscript: Overleaf-ready source
=====================================

Upload the entire CMPB_Overleaf_Ready.zip file as a new Overleaf project.

MAIN DOCUMENT (set as the Overleaf Main document):
    main.tex  [at project root]

Compiler: pdfLaTeX (BibTeX handled automatically by Overleaf/latexmk).

Supplementary_Material/Supplementary_Material.tex is a separate,
independently compilable document. To build the supplementary PDF,
switch the Main document to that .tex file and compile, then switch back.

The reproducibility/ folder contains TORGO fold IDs and speaker predictions,
UA-Speech M3 per-speaker predictions, five locked deployment heads and
scalers, SHA-256 checksums, a portable run manifest, and the analysis plans.
It also contains the exploratory TORGO prompt-matching selection IDs,
per-speaker scores, paired-bootstrap results, pinned third-party source
URL/hash, regeneration instructions, and verifier. Prompt text and audio
are excluded; the original TORGO prompts/ files were unavailable locally
for independent transcript validation.
Include this folder with the submission source package. The plans are marked
by timing; earlier project exposure to UA-Speech limits claims of
independent external validation despite the hash lock in the current test.

ROOT CAUSE OF PREVIOUS TIMEOUT:
The former 6615 x 5145 paletted PNG Figure_1_v4.png took around
17 extra seconds per LaTeX pass on local testing. The relabeled design
figure is embedded in:
    figures/Figure_1_v4_optimized.pdf
The pre-relabel source and regeneration script are in figures/. main.tex
references the updated PDF. No figures are omitted.
The original PNG is in your original CMPB_Final.zip if you need it.

References: the AdamW ICLR 2019 entry has no page range, so its
BibTeX record type is changed to @misc with the conference venue;
this removes the elsarticle-num.bst 'empty pages' warning.

The manuscript now distinguishes numerical cue-only matching from
equivalence and restricted-input response from ordinary-speech reliance.
Table 4 uses the exact two-sided 95% binomial interval [0.753, 1.000]
for 13/13 UA-Speech controls; the methods explain the degenerate
specificity and duration-AUC bootstrap boundaries. Figures and saved
analysis results are retained.

If Overleaf shows outdated warnings after upload, use Recompile from
Scratch once. You do not need to turn on draft graphics.
