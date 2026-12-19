# Writing Report (`bestpaper-writing` + Modular ACL Main v6.0 Release)

## 1. Paper Framing & Full Revision Progression (v1 → v2.1 → v3.0 → v3.1 → v4.0 → v5.0 → v5.2 → v6.0)

- **Title**: *Does Confidence Track Knowledge? Disentangling Generation, Verification, and Metacognition under Controlled Pretraining Exposure*
- **Narrative Architecture**: Scientific **RQ1–RQ4** narrative (zero internal workflow/stage labels across prose, captions, tables, figures, and appendix):
  - **Controlled Pretraining Exposure**: frozen architecture-matched `LittleLearner` / `Unfiltered` pairs (`0.6B`/`1.3B`/`5B`, Base / Chatty SFT / GRPO-Math-Expert) on `MathCAMPS` and `ScienceQA`.
  - **Cross-Family Post-Training Replication**: independent non-Qwen 7B `allenai/OLMo-2-1124-7B` (`Base → SFT → DPO → RLVR`) on `MMLU-570`, `ScienceQA-560`, and competition `MATH-200` ($K=8$), plus `Qwen2.5-1.5B` (Base vs. Instruct).
- **Major Upgrades in v6.0 (Unified VERPO/GLES Red–Orange–Blue Palette & High Visual-Density 8-Page Main Body)**:
  1. *Unified VERPO/GLES Red–Orange–Blue Visual Identity*: Rebuilt all 10 vector PDF figures (`paper/fig/*.pdf`) plus LaTeX theme accents (`ACLBlue #0072B2`, `ACLSky #56B4E9`, `ACLRed #C83B4F`, `ACLOrange #D55E00`, `RQBg #F2F6FA`, blue `\cmark` / red `\xmark`) to match the color-blind-safe VERPO/GLES semantic palette, verified with zero legacy hex RGB codes across all 10 PDFs.
  2. *High Main-Body Visual & Table Density (`8 Figures + 7 Tables` in strictly 8.0 pages)*:
     - Tightened dual-panel figure heights to `6.30 × 1.62–1.68 in` (overview `6.30 × 2.55 in`) and trimmed main prose so **every single page 1–8 carries high-impact visual anchors** (no pure-text walls).
     - Promoted three high-value analysis figures from the Appendix into the main body (`Figure 3`: 5B grade decay & Grade 8 format-shortcut collapse; `Figure 5`: 3-scale mid-layer probes & 80-permutation orthogonality null; `Figure 8`: identical K–5 R-Tuning double dissociation & LL-5B follow-up modes) and removed duplicate appendix figure floats.
     - Promoted a new compact single-column **Table 7** (`Inside-Out` hidden-knowledge over-refusal + multi-turn follow-up transitions across paired 5B and external 7B `OLMo-2`) onto Page 8, and converted remaining appendix tables to pure booktabs mirror-symmetric formatting (zero vertical rules).
     - Synced the VERPO/GLES Red–Orange–Blue palette and sleek `1.58–1.75 in` layout guideline into `bestpaper-writing/references/figures.md`.
  3. *Lightweight Confidence Expression & P-Accept v5 Blind Review*:
     - Benchmarked zero-extra-pass `Trace-1×` and $2\times$/$3\times$ `Trace+k-Check` against raw/Platt `P(True)`, calibrated sequence log-probability, `1-Check-Only`, frozen white-box heads, and 17-decode consistency across all three scales and 7B `OLMo-2`.
     - Verified under `p-accept` v5 Standard Protocol (**Strong Accept**, `#1.00 / 11` across all six dimensions, `3 / 3` swap-consistent pairwise wins; [p_accept_report.pdf](p_accept_report.pdf), [p_accept_v5_report.md](../experiment_result/stages/p_accept_v5_report.md)).

## 2. Compilation, Checker & Overleaf Bundle Verification (v6.0)

- **`bestpaper-writing` Automated Checks**: `check_draft.py` = **`0` errors** across all 7 main sections and all 5 appendices; `check_figures.py` = **`0` errors** across all 10 figures and 25 tables; `pdftotext` leak scan = **`0` stage/tier leaks**; PDF vector RGB audit = **`0` legacy colors**.
- **LaTeX Compilation (`pdflatex` + `bibtex`, official `[review]` ACL two-column style)**:
  - Exit status: `0` · LaTeX errors: **`0`** · BibTeX warnings: **`0`** · Overfull `\hbox`/`\vbox`: **`0`** · `\scriptsize`/`\tiny` occurrences: **`0`**
  - Length: **30 pages total**; Sections 1–5 end cleanly at the bottom of **Page 8** (**8 sleek red–orange–blue figures + 7 symmetric pure-booktabs tables**); Limitations + Ethics Statement + References start cleanly at the top of Page 9.
- **Overleaf Bundle**: [LittleLearner_Calib_ACL_Overleaf_v6.0.zip](../LittleLearner_Calib_ACL_Overleaf_v6.0.zip) (37 clean source/figure files, POSIX `/` paths, case-sensitive dependency check passed, standalone clean-directory compile verified at 30 pages / 0 warnings).
