# Writing Report (`bestpaper-writing` + Modular ACL Main v5.1 Release)

## 1. Paper Framing & Full Revision Progression (v1 → v2.1 → v3.0 → v3.1 → v4.0 → v5.0 → v5.1)

- **Title**: *Does Confidence Track Knowledge? Disentangling Generation, Verification, and Metacognition under Controlled Pretraining Exposure*
- **Narrative Architecture**: Two-Tier Claim Architecture + plain-language **RQ1–RQ4** narrative (eliminating dense custom acronyms and code-style jargon across abstract, prose, headers, figures, and captions):
  - **Tier 1 (Controlled Pretraining Exposure Causality)**: strictly scoped to frozen architecture-matched `LittleLearner` / `Unfiltered` pairs (`0.6B`/`1.3B`/`5B`, Base / Chatty SFT / GRPO-Math-Expert) on `MathCAMPS` and `ScienceQA`.
  - **Tier 2 (Cross-Family Post-Training Readout Replication)**: independent non-Qwen 7B four-stage same-backbone chain (`allenai/OLMo-2-1124-7B`: `Base → SFT → DPO → Instruct/RLVR`) on `MMLU-570` (all 57 subjects), `ScienceQA-560`, and competition `MATH-200` ($K=8$), plus `Qwen2.5-1.5B` (Base vs. Instruct).
- **Major Upgrades in v5.0 & v5.1 (ACL-2025 High-Density Tables, Lightweight Confidence Expression, P-Accept v5 Blind Review & Surgical Fixes)**:
  1. *ACL-2025 Compact Booktabs Tables & Prose Compression (Main Body + Appendix)*: Adopted accepted ACL-2025 high-density table styling across all main and appendix tables—short 1-line bold subheaders grouped under `\multicolumn` + `\cmidrule(lr)` banners, exact-width `tabular*` with zero vertical rules, zero float-page vertical blank oceans, removed mid-section `\clearpage` barriers in Appendix D, and compressed main-body prose to promote **Stage 9 Table 5** and **Figure 5** directly into the 8-page main body while cutting total pages cleanly from 35 to 31 (maintaining `\footnotesize` across 100% of tables with zero `\scriptsize`/`\tiny`).
  2. *Lightweight, Zero-Weight-Edit Confidence Expression (`Trace-1×` & `Trace+k-Check`)*: Grounded in the entropy chain rule and our policy-dispersion discovery, we benchmarked negative greedy reasoning-trace entropy (`Trace-1×`, zero extra decode passes, strictly cheaper than `P(True)`) and its 3-scalar monotonic logistic coupling with $k \in \{1,2\}$ stochastic check draws (`Trace+1-Check`, `Trace+2-Check`, requiring zero hidden states or weight edits) against raw and Platt-calibrated `P(True)`, calibrated sequence log-probability, `1-Check-Only`, frozen white-box heads, and 17-decode consistency across all three scales plus 7B `OLMo-2`.
  3. *Standard-Protocol `p-accept` v5 Blind Review & Surgical v5.1 Revisions*:
     - Benchmarked v5.0 under full `p-accept` Standard Protocol ($K=10$ ACL 2025 PDFs, $M=3$, vision ON, bidirectional Advocate+Skeptic pairwise duels ON): **Strong Accept** (`#1.00 / 11` across all six dimensions, `3 / 3` swap-consistent pairwise wins; archived at [p_accept_report.pdf](p_accept_report.pdf), [p_accept_report.json](p_accept_report.json), and [p_accept_v5_report.md](../experiment_result/stages/p_accept_v5_report.md)).
     - Surgically resolved every concrete critique surfaced by `p-accept` v5 in **v5.1**:
       - Replaced misleading equal-pass cost phrasing with exact decode-budget accounting distinguishing 1-token prefill (`P(True)`), zero-extra-pass `Trace-1×`, and full-decode `Trace+1-Check` / `Trace+2-Check`;
       - Added Platt-calibrated `P(True)`, calibrated sequence log-probability, `1-Check-Only`, and zero-training `Trace+1-Check` rows into Table 4A and Figure 5a, documenting the exact calibration vs. selective-risk trade-off;
       - Regenerated vector Figure 2 ([fig_overview.pdf](fig/fig_overview.pdf)) in `synthesize.py` removing all stale jargon (`DualGate`/`PrefillPct`/`late25`) and depicting `Trace+k-Check` and Stage 9;
       - Scoped Stage 9 explicitly to our disjoint 600-item rank-16 LoRA budget with balanced reporting of `RLCR (Mix)`, framed CoT Grade 8 verification honestly as a small-sample diagnostic, qualified narrow single-domain vs. general-purpose off-domain merging and temperature-scaling trade-offs, and clarified Table 2, Table 3, Table 5, and Appendix Table 20 labels and sample sizes.

## 2. Compilation & Visual Verification (v5.1)

- **LaTeX Compilation (`pdflatex` + `bibtex`, official `[review]` ACL two-column style)**:
  - Exit status: `0` · LaTeX errors: **`0`** · BibTeX errors/warnings: **`0`** · Undefined refs / warnings: **`0`** · Overfull `\hbox`/`\vbox`: **`0`** · `\scriptsize`/`\tiny` occurrences: **`0`**
  - Length: **31 pages total**; main body (Sections 1–5) ends cleanly inside **Page 8**; mandatory Limitations + Ethics Statement follow immediately on Pages 8–9; full official two-column Appendix A–E follows with zero detached table dumps.
  - Visual PNG page inspection verified crisp vector typography on the regenerated Figure 2, pure booktabs Tables 2–5 and Appendix Table 20, clean Figure 5 labels, and balanced 8-page main-body fit.
