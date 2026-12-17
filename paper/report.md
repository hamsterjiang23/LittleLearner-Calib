# Writing Report (`bestpaper-writing` + Modular ACL Main v3.1 Two-Tier Release)

## 1. Paper Framing & Full Revision Progression (v1 → v2.1 → v3.0 → v3.1)

- **Title**: *Does Confidence Track Knowledge? Disentangling Generation, Verification, and Metacognition under Controlled Pretraining Exposure*
- **Handle**: `BoundaryAudit` (`\framework`) structured around a **Two-Tier Claim Architecture** and **RQ1–RQ4** narrative:
  - **Tier 1 (Controlled Pretraining Exposure Causality)**: strictly scoped to frozen architecture-matched `LittleLearner` / `Unfiltered` pairs (`0.6B`/`1.3B`/`5B`, Base / Chatty SFT / GRPO-Math-Expert) on `MathCAMPS` and `ScienceQA`.
  - **Tier 2 (Cross-Family Post-Training Readout Replication)**: independent non-Qwen 7B four-stage same-backbone chain (`allenai/OLMo-2-1124-7B`: `Base → SFT → DPO → Instruct/RLVR`) on `MMLU-570` (all 57 subjects), `ScienceQA-560`, and competition `MATH-200` ($K=8$), plus `Qwen2.5-1.5B` (Base vs. Instruct).
- **Major Upgrades in v3.0–v3.1**:
  1. *Official ACL Two-Column Appendix & Visual Typography Overhaul (v3.0)*: Converted the entire Appendix A–D to official ACL two-column layout (`0` `\onecolumn`, `0` `longtable`, `0` table `\resizebox`, `0` internal `.py`/`src/`/`tests/`/`experiment_result/` paths), rebuilt vector figures at native 1:1 print scale, restructured main narrative cleanly around RQ1–RQ4 (zero `Exp 1–6` numbering), and passed `bestpaper-writing` `check_figures.py --layout two` with `0 error(s), 0 warning(s)`.
  2. *Two-Layer Nonlinear GELU MLP Probe Audit (v3.1)*: Audited all 6 frozen `Main-512` checkpoints (`50%` mid-layer + inner-CV capacity and depth tuning) on identical 5-fold topic-grouped OLS-residualized splits; showed that nonlinear MLPs do not break the out-of-scope blind-spot ceiling on `LittleLearner-5B`, while exposing nonlinear grade-boundary leakage from OLS-residualized activations as a general methodological hazard.
  3. *Non-Qwen 7B Four-Stage External Replication (`OLMo-2-1124-7B`, v3.1)*: Completed 5 new A100 GPU runs (bringing total empirical registry to **34 real GPU runs**):
     - Four-stage cross-domain MCQ progression (`MMLU-570`, `ScienceQA-560`, `rot1`, 5-fold CV $T^\star$, verbal compliance/hijack) confirming monotonic overconfidence across `Base → SFT → DPO → RLVR`, interior $T^\star$ recovery with zero accuracy drop, and zero verbal hijacking under general-purpose RLVR (isolating hijacking as a narrow single-domain RLVR pathology).
     - Competition `MATH-200` ($K=8$) pairing `DPO` vs. `RLVR` replicating checkpoint rater-bias dominance in $2\times 2$ decomposition, compute-matched `Agreement@8` superiority over `Mean-P(True)@8` on both within-model and discordant winner selection, and chance-level format-matched anonymous verification when wrong.
     - Three-anchor causal depth-graded merging (`RLVR → Base`, `RLVR → SFT`, `RLVR → DPO`; 22 distinct checkpoints) showing that rolling only the final 25% layers and LM head back to the unsharpened `Base` readout cuts cross-domain overconfidence nearly in half while retaining competition math accuracy, strictly Pareto-dominating gradual/uniform rollbacks and intermediate SFT/DPO anchors.

## 2. Compilation, Visual & Blind Review Verification (v3.1)

- **LaTeX Compilation (`pdflatex` + `bibtex`, official `[review]` ACL two-column style)**:
  - Exit status: `0` · LaTeX errors: **`0`** · BibTeX errors/warnings: **`0`** · Undefined refs / warnings: **`0`** · Overfull `\hbox`/`\vbox`: **`0`**
  - Main body length: **Exact 8.0 pages** (Sections 1–5 end flush at the bottom of Page 8; Limitations + Ethics Statement start flush at the top of Page 9; total PDF = **23 pages** including full official two-column Appendix A–D with 25 booktabs tables and 7 vector figures).
  - Visual PNG inspection across main pages (1–9) and Appendix pages (18–24) confirmed crisp native typography, zero collisions, zero clipped axes, and balanced layout.
- **Blind Peer-Anchored Verification (`p-accept` v3.0 Standard Protocol, $K=10$ ACL 2025 Official PDFs, $M=3$, vision ON, bidirectional A/B+B/A pairwise ON)**:
  - Verdict: **Strong Accept** (see [p_accept_report.pdf](p_accept_report.pdf) · [p_accept_report.md](p_accept_report.md) · archived at [p_accept_v4_final.md](../experiment_result/stages/p_accept_v4_final.md)).
  - Ranked `#1.00 / 11` with `100.0%` peer percentile across **all six dimensions** (Novelty, Methodology, Experiments, Clarity, Veto Resistance, Overall), zero permutation variance, upgraded `solid` champion defense, and `3 / 3` (`100%` swap-consistent) direct pairwise wins against stratified accepted ACL 2025 anchors.
