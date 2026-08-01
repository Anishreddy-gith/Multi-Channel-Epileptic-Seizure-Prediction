# Camera-Ready Revision Changelog

## Scope

This revision creates new deliverables (`paper_final.tex`, `refs.bib`, and `paper_final.pdf`) and does not modify the prior manuscript, experimental outputs, figures, tables, checkpoints, or source code.

## Changes from `paper/conference_paper.pdf`

- Rewrote the abstract to state the evaluation risk, audit scope, measured headline results, and bounded conclusion in one sequence.
- Refined the title to **"Interpretable Failure Analysis for Understanding Patient-Wise CHB-MIT for Seizure Prediction"** so it foregrounds the paper's audit-based methodological contribution without changing its scope or results.
- Added IEEE keywords.
- Sharpened the Introduction novelty paragraph: the contribution is a traceable audit trail that interprets a near-prevalence result, not a new architecture, clinical system, or claim about the viability of CHB-MIT or deep learning.
- Tightened Related Work and replaced the unverified `kudale2026domain` citation with the DOI-verified class-imbalance reference `buda2018systematic`.
- Added explicit in-text references for all four figures and retained only existing generated figure assets.
- Standardized model-table headers as PR-AUC and F1, and added frozen epochs, workers, and focal-loss gamma to the training description/table.
- Condensed Discussion redundancy and converted Limitations and Future Work into a compact list to preserve the six-page IEEE layout.
- Applied a local non-floating placement to Table VII so it follows the Results text that introduces it.
- Created a self-contained 20-entry `refs.bib` containing the references cited by the final manuscript.
- Corrected the CHB-MIT dataset entry to the official PhysioNet-recommended citation (John Guttag, version 1.0.0, 2010).
- Added seven verified, inline-cited references on patient-independent EEG evaluation, leakage, CHB-MIT study-design pitfalls, dataset reproducibility, calibration, and hybrid seizure modeling. The new entries are cited as [21]--[27]; no experimental result, table, figure, or scientific conclusion was changed.

## Build Validation

- Compiler: `pdflatex` with `IEEEtran` and `bibtex`.
- Output: six pages, including references.
- Bibliography: 27 cited entries and 27 generated bibliography entries.
- No unresolved citations, references, fatal LaTeX errors, or overfull horizontal boxes were reported in the final log.
