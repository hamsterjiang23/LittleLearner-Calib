# Writing Report (`bestpaper-writing` + Modular ACL Main v5.2 Release)

## 1. Paper Framing & Full Revision Progression (v1 → v2.1 → v3.0 → v3.1 → v4.0 → v5.0 → v5.1 → v5.2)

- **Title**: *Does Confidence Track Knowledge? Disentangling Generation, Verification, and Metacognition under Controlled Pretraining Exposure*
- **Narrative Architecture**: Scientific **RQ1–RQ4** narrative (zero internal workflow/stage labels across prose, captions, tables, figures, and appendix):
  - **Controlled Pretraining Exposure**: frozen architecture-matched `LittleLearner` / `Unfiltered` pairs (`0.6B`/`1.3B`/`5B`, Base / Chatty SFT / GRPO-Math-Expert) on `MathCAMPS` and `ScienceQA`.
  - **Cross-Family Post-Training Replication**: independent non-Qwen 7B `allenai/OLMo-2-1124-7B` (`Base → SFT → DPO → RLVR`) on `MMLU-570`, `ScienceQA-560`, and competition `MATH-200` ($K=8$), plus `Qwen2.5-1.5B` (Base vs. Instruct).
- **Major Upgrades in v5.0–v5.2 (`bestpaper-writing` Audit, Symmetric High-Density Tables, Sleek Figures & Clean Narrative)**:
  1. *Zero Internal Stage/Chronology Leaks*: Eliminated all internal workflow labels (`Stage 9`, `Stage 4`, `Tier 1`/`Tier 2`, `phase`) from main text, tables, vector PDF figures (`fig_overview.pdf`, `fig5_lightweight_stage9.pdf`), and Appendices C–E; added automated `ERROR` enforcement to `bestpaper-writing` (`SKILL.md`, `style-rules.md`, `experiments.md`, `figures.md`, `check_draft.py`, `check_figures.py`).
  2. *Low Prose Density, High Visual/Table Density, Mirror-Symmetric Tables & Sleek Figures*:
     - Compressed main-body prose for fluent readability, shortened **Conclusion** to one crisp 4-sentence paragraph, and tightened **Limitations** and **Ethics Statement** into compact scannable blocks.
     - Promoted a new mirror-symmetric **Table 4** (`RQ3`: 3-scale linear vs. GELU MLP probes + 7B `OLMo-2` off-domain calibration) into Page 6, upgraded **Table 5B** into a mirror-symmetric 4-vs-4 side-by-side causal merging comparison (`LL-5B` vs. `OLMo-2-7B`), and upgraded **Table 6** into a mirror-symmetric 5-vs-5 active mitigation audit (adding `Unf-5B` post-mitigation MLP).
     - Fixed `tabular*` column stretching with zero-width `\makebox[0pt][l]` panel banners across main and appendix multi-panel tables for uniform horizontal density, and tightened main figure heights (`~1.92–2.18 in` dual plots, `3.12 in` overview) so all **6 main tables + 5 main figures** sit cleanly within 8 pages.
  3. *Lightweight Confidence Expression & P-Accept v5 Blind Review*:
     - Benchmarked zero-extra-pass `Trace-1×` and $2\times$/$3\times$ `Trace+k-Check` against raw/Platt `P(True)`, calibrated sequence log-probability, `1-Check-Only`, frozen white-box heads, and 17-decode consistency across all three scales and 7B `OLMo-2`.
     - Verified under `p-accept` v5 Standard Protocol (**Strong Accept**, `#1.00 / 11` across all six dimensions, `3 / 3` swap-consistent pairwise wins; [p_accept_report.pdf](p_accept_report.pdf), [p_accept_v5_report.md](../experiment_result/stages/p_accept_v5_report.md)) and resolved every review critique.

## 2. Compilation, Checker & Overleaf Bundle Verification (v5.2)

- **`bestpaper-writing` Automated Checks**: `check_draft.py` = **`0` errors** across all 7 main sections and all 5 appendices; `check_figures.py` = **`0` errors** across all 10 figures and 24 tables; `pdftotext` figure scan = **`0` stage/tier leaks**.
- **LaTeX Compilation (`pdflatex` + `bibtex`, official `[review]` ACL two-column style)**:
  - Exit status: `0` · LaTeX errors: **`0`** · BibTeX warnings: **`0`** · Overfull `\hbox`/`\vbox`: **`0`** · `\scriptsize`/`\tiny` occurrences: **`0`**
  - Length: **31 pages total**; Sections 1–5 end cleanly inside **Page 8** (6 symmetric main tables + 5 sleek main figures); Limitations + Ethics Statement follow concisely on Pages 8–9.
- **Overleaf Bundle**: [LittleLearner_Calib_ACL_Overleaf_v5.2.zip](../LittleLearner_Calib_ACL_Overleaf_v5.2.zip) (37 clean source/figure files, POSIX `/` paths, case-sensitive dependency check passed, standalone clean-directory compile verified at 31 pages / 0 warnings).
