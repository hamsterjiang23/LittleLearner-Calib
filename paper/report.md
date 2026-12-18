# Writing Report (`bestpaper-writing` + Modular ACL Main v4.0 Release)

## 1. Paper Framing & Full Revision Progression (v1 → v2.1 → v3.0 → v3.1 → v4.0)

- **Title**: *Does Confidence Track Knowledge? Disentangling Generation, Verification, and Metacognition under Controlled Pretraining Exposure*
- **Narrative Architecture**: Two-Tier Claim Architecture + plain-language **RQ1–RQ4** narrative (eliminating dense custom acronyms and code-style jargon across abstract, prose, headers, and captions):
  - **Tier 1 (Controlled Pretraining Exposure Causality)**: strictly scoped to frozen architecture-matched `LittleLearner` / `Unfiltered` pairs (`0.6B`/`1.3B`/`5B`, Base / Chatty SFT / GRPO-Math-Expert) on `MathCAMPS` and `ScienceQA`.
  - **Tier 2 (Cross-Family Post-Training Readout Replication)**: independent non-Qwen 7B four-stage same-backbone chain (`allenai/OLMo-2-1124-7B`: `Base → SFT → DPO → Instruct/RLVR`) on `MMLU-570` (all 57 subjects), `ScienceQA-560`, and competition `MATH-200` ($K=8$), plus `Qwen2.5-1.5B` (Base vs. Instruct).
- **Major Upgrades in v4.0 (Stage 9 Integration & De-Jargonized Typography Overhaul)**:
  1. *De-Jargonization Across the Entire Manuscript*: Replaced invented branding/code terms (`BoundaryAudit`, `DualGate`, `PrefillPct`, `Split-IV`, `late25`, `rot0/rot1`, `gold>neg`, `ret`, cryptic 2-letter Table 1 headers `CPE/IM/AV/XD/CD`) with plain, crisp ACL terminology.
  2. *Stage 9 Five-Paradigm Post-Mitigation & Mechanistic Interpretability Audit* (integrated into Abstract, Introduction, Method, RQ4, Related Work, Conclusion, Limitations, Extended Related Work, Notation, Statistical Protocol, and new **Appendix E** [Post_Mitigation_Audit.tex](Appendix/Post_Mitigation_Audit.tex) with two print-native vector figures [fig_stage9_mitigations.pdf](fig/fig_stage9_mitigations.pdf) and [fig_stage9_anatomy.pdf](fig/fig_stage9_anatomy.pdf)):
     - Audits five major post-mitigation paradigms on strictly disjoint math splits: Prompting + Zero-Training Activation Steering, `R-Tuning` (`K–5` / `Mix`), `Calibration-Tuning` (`K–5` / `Mix`), `Unwavering-FQ` (`Vanilla` & `Epistemic` DPO), and `RLCR` (Brier + abstention-reward RL), alongside `LL-5B Chatty` pre-GRPO SFT, paired 5B post-mitigation $2\times 2$ rater-bias decomposition, `Inside-Out` hidden-knowledge over-refusal audit, paired 1.3B replication, and non-Qwen 7B `OLMo-2 (DPO/RLVR)` follow-up/steering controls.
     - Proves via paired 5B post-mitigation 2-layer GELU MLP probes that no active mitigation creates new blind-spot self-knowledge, while mid-layer causal refusal-direction surgery (`L22 + L33`) shows that `R-Tuning` shifts a signed familiarity-refusal axis past threshold (recoverable at inference via negative steering on both 5B models) and writes a learned downstream refusal output circuit absent in frozen GRPO models.
  3. *Appendix Readability, Locality & Single-Column / Multi-Panel Compaction*:
     - Eliminated detached end-of-appendix table dumps by pairing every archival subsection with concise qualitative explanation directly beside its tables/figures.
     - Converted narrow tables to single-column `\begin{table}[t]` or side-by-side double-column `minipage` pairs, merged 6 pairs of related double-column tables into unified 2-panel `table*` blocks, merged post-mitigation $2\times 2$ rater-bias shares into Panel A of Table 21, and tightened float spacing.
     - Enforced readable `\footnotesize` typography across **100% of tables** (zero `\scriptsize` or `\tiny` anywhere in the paper) and enlarged vector figure fonts for effortless print readability.

## 2. Compilation & Visual Verification (v4.0)

- **LaTeX Compilation (`pdflatex` + `bibtex`, official `[review]` ACL two-column style)**:
  - Exit status: `0` · LaTeX errors: **`0`** · BibTeX errors/warnings: **`0`** · Undefined refs / warnings: **`0`** · Overfull `\hbox`/`\vbox`: **`0`** · `\scriptsize`/`\tiny` occurrences: **`0`**
  - Main body length: **Strict $\le 8$ pages** (Sections 1–5 end cleanly on Page 8; mandatory Limitations + Ethics Statement follow immediately on Pages 8–9; full official two-column Appendix A–E with balanced side-by-side archival tables).
  - Visual PNG page inspection verified crisp native typography, clean text-table locality, balanced single-column and side-by-side layouts, and zero overlapping labels across both main pages and Appendix D/E.
- **Prior Blind Peer-Anchored Verification (v3.1 baseline)**:
  - `p-accept` v4 Standard Protocol ($K=10$ ACL 2025 PDFs, $M=3$, vision ON, bidirectional pairwise ON): **Strong Accept** (`#1.00 / 11` across all six dimensions, `3 / 3` swap-consistent pairwise wins; archived at [p_accept_report.pdf](p_accept_report.pdf) and [p_accept_v4_final.md](../experiment_result/stages/p_accept_v4_final.md)).
