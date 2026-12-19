# Writing Report (`bestpaper-writing` + Modular ACL Main v7.0 Final Release)

## 1. Paper Framing & Full Revision Progression (v1 → v6.0 → v7.0 Final)

- **Title**: *Does Confidence Track Knowledge? Disentangling Generation, Verification, and Metacognition under Controlled Pretraining Exposure*
- **Narrative Architecture**: Scientific **RQ1–RQ4** narrative with zero internal workflow/stage labels, just-in-time notation, and strict separation between a crisp two-axis main story (`Accuracy` + `AUROC/ECE`) and a complete audit appendix (Appendices A–F):
  - **Controlled Pretraining Exposure**: frozen architecture-matched `LittleLearner` / `Unfiltered` pairs (`0.6B`/`1.3B`/`5B`, Base / Chatty SFT / GRPO-Math-Expert) on `MathCAMPS` and `ScienceQA`.
  - **Cross-Family Post-Training Replication**: independent non-Qwen 7B `allenai/OLMo-2-1124-7B` (`Base → SFT → DPO → RLVR`) on `MMLU-570`, `ScienceQA-560`, and competition `MATH-200` ($K=8$), plus `Qwen2.5-1.5B` (Base vs. Instruct).
- **Major Upgrades in v7.0 (Complete True-Gold Cold/Warm RLCR Audit, Composite Multi-Panel Tables, Grid-Free Aligned Visuals & 27-Page Publication Polish)**:
  1. *Complete Paired 5B True-Gold `RLCR` (Cold-Start & Light-SFT Warm-Start) + `cross_2x2` + 7-Checkpoint `deep_mech`*:
     - Completed all four paired 5B true-gold `RLCR` runs (`LL-5B` / `Unf-5B` × Cold / Warm), paired `cross_2x2` rater-bias decomposition, and 7-checkpoint post-mitigation L22 GELU MLP probes (`Table 5`, `Table 22`, `Table 23`, `Table 24`, `Table 26`, `Figure 10`), leaving zero pending placeholders anywhere in the paper.
     - Reconciled `Table 23 Panel A` strictly to canonical frozen `Main-512` discordant labels ($n{=}135$, matching `Table 3a`) and added Platt-calibrated `Con@16` baselines (`Table 6a`, `Table 19A`) for fully symmetric post-hoc ECE comparison.
  2. *Publication-Grade Visual & Table Aesthetics (Synced into `bestpaper-writing` Skill)*:
     - Promoted `Overview` to **Figure 1** on Page 2 (`Figure 2` follows in RQ1), stripped all background gridlines across all 9 result figures, aligned centered subplot titles with centered symmetric `1×N` / `N×N` top-strip legends, and expanded **Figure 10** to full `\textwidth` (`figsize=(6.30, 1.30)`) with zero side margins.
     - Rebuilt main-body **Tables 2–6** into 0.0pt bottom-aligned composite `(a)/(b)/(c)` panels, restored leading zeros (`0.xxx`) consistently across all tables, eliminated vertical page gaps on Pages 3–4, added formal **Appendix B Preliminaries**, formatted **Table 7** cleanly and **Table 8** strictly one-line-per-symbol, and condensed the complete paper to **27.0 balanced pages** (with complete main body + `Section 5 Conclusion` strictly inside Pages 1–8 and `Limitations` + `Ethics Statement` opening Page 9).
  3. *P-Accept v5 Blind Review & Skill Synchronization*:
     - Verified under `p-accept` v5 Standard Protocol (**Strong Accept**, `#1.00 / 11` across all six dimensions, `3 / 3` swap-consistent pairwise wins; [p_accept_report.pdf](p_accept_report.pdf), [p_accept_v5_report.md](../experiment_result/stages/p_accept_v5_report.md)).
     - Codified all visual, layout, pagination, leading-zero, and human-writing discipline lessons directly into `C:\Users\admin\.agents\skills\bestpaper-writing\`.

## 2. Compilation, Checker & Overleaf Bundle Verification (v7.0)

- **`bestpaper-writing` Automated Checks**: `check_draft.py` = **`0` errors** across all 7 main sections and 6 appendix files; `check_figures.py` = **`0` errors** across all 10 figures and 24 tables; `pdftotext` leak scan = **`0` `Stage N` / `.py` / pending leaks**.
- **LaTeX Compilation (`pdflatex` + `bibtex`, official `[review]` ACL two-column style)**:
  - Exit status: `0` · LaTeX errors: **`0`** · BibTeX/LaTeX warnings: **`0`** · Overfull `\hbox`/`\vbox`: **`0`** · `\scriptsize`/`\tiny` occurrences: **`0`**
  - Length: **27 pages total**; Sections 1–5 (including full `Conclusion`) end cleanly on **Page 8** (**8 sleek grid-free red–orange–blue figures + 6 compact composite tables**); `Limitations` + `Ethics Statement` + `References` open cleanly on **Page 9**; balanced final **Page 27**.
- **Overleaf Bundle**: [LittleLearner_Calib_ACL_Overleaf_v7.0.zip](../LittleLearner_Calib_ACL_Overleaf_v7.0.zip) (37 clean source/figure files, POSIX `/` paths, standalone clean-directory converged compile verified at **27 pages / 0 errors / 0 warnings / 0 overfulls**).
