# Writing Report (`bestpaper-writing` + Modular ACL Main v8.0 Final Release)

## 1. Paper Framing & Full Revision Progression (v1 → v7.0 → v8.0 ARR-Hardened Final)

- **Title**: *Does Confidence Track Knowledge? Disentangling Generation, Verification, and Metacognition under Controlled Pretraining Exposure*
- **Narrative Architecture**: Scientific **RQ1–RQ4** narrative with zero internal workflow/stage labels, just-in-time notation, and strict separation between a crisp two-axis main story (`Accuracy` + `AUROC/ECE`) and a complete audit appendix (Appendices A–F):
  - **Controlled Pretraining Exposure**: frozen architecture-matched `LittleLearner` / `Unfiltered` pairs (`0.6B`/`1.3B`/`5B`, Base / Chatty SFT / GRPO-Math-Expert) on `MathCAMPS` and `ScienceQA`.
  - **Cross-Family Post-Training Replication**: independent non-Qwen 7B `allenai/OLMo-2-1124-7B` (`Base → SFT → DPO → RLVR`) on `MMLU-570`, `ScienceQA-560`, and competition `MATH-200` ($K=8$), plus `Qwen2.5-1.5B` (Base vs. Instruct).
- **Major Upgrades in v8.0 (Full ARR Reviewer Revision Package: All 3 Clarity Fixes + All 3 Full-Scale A100 GPU Upgrades)**:
  1. *Zero-Cost Precision & Clarity Hardening*:
     - Added crisp inline micro-definitions on first mention in the main text for *verbal hijacking* (Section 3.3) and *Boundary-Gated (wb)* white-box heads (Section 3.4).
     - Explicitly separated training-free ranking/individuation (`Trace+1-Check` 0-train) from supervised 3-scalar Platt calibration (`ECE`) across Abstract, Introduction, and Section 3.4.
     - Explicitly distinguished genuine recalibration on general-purpose `OLMo-2` from uniform-floor probability flattening (`T* (flat floor)`) on hijacked near-chance `LL-5B ScienceQA` in Section 3.4, Table 6, and Figure 6(b).
  2. *Three Full-Scale A100 GPU Confirmatory Upgrades*:
     - **Full `Main-512` 5B 256-Token CoT Verification** (`ctrl-cot-verify-grpo-5b-main512`, all 512 items including all 52 Grade 8 blind-spot items): tightened Figure 4(b) CIs dramatically and confirmed that CoT lifts arithmetic checking in K–5 and overlapping Grades 6–7 while leaving `LL-5B` at exact chance on unseen Grade 8 equations (`Table 3c`, `Figure 4b`, `Table 14`).
     - **Full `Main-512` 5B Pure-Base Two-Shot CoT** (`audit-base-cot-main512-5b-75c3da983d91`, all 512 items, $K=8$, nearly 3× more discordant pairs): reproduced zero-GRPO/zero-SFT competence gaps, inverse explicit overconfidence, rater-bias dominance, and `Trace-1×`/`Con@8` individuation (`Table 2a`, `Table 3a–b`, `Table 11B`).
     - **Paired 5B `RLCR (Warm)` Reward/KL Sensitivity Ablation** (`rlcr_warm_kl` and `rlcr_warm_mild` + 11-phase `cross_2x2` + 9-checkpoint `deep_mech`): proved `Unf-5B`'s earlier default warm-start collapse stemmed from heavy seeding and weak KL reward hacking—gentler seeding plus stronger KL cleanly restores `Unf-5B`'s K–5 accuracy, positive selectivity, and near-zero `ScienceQA` over-refusal—yet `LL-5B` still reproduces the exposure-driven split, oscillating between massive off-domain over-refusal and zero Grade 8 abstention while remaining null on canonical paired individuation and flat at chance in L22 nonlinear MLP probes across all nine checkpoints (`Table 5a`, `Table 22`, `Table 23`, `Table 26`, `Figure 10`).
  3. *v7.0 Visual & Layout Heritage Preserved*:
     - VERPO/GLES Red–Orange–Blue grid-free vector figures (`Overview` as **Figure 1**, centered titles + symmetric top-strip legends, crisp white in-bar labels on **Figure 10**), 0.0pt bottom-aligned composite main tables (**Tables 2–6**) and side-by-side appendix tables (**Tables 13–14**, **Tables 25–26**), uniform leading zeros, one-line-per-symbol **Table 8**, formal **Appendix B Preliminaries**, and `p-accept` v5 **Strong Accept** baseline ([p_accept_report.pdf](p_accept_report.pdf)).

## 2. Compilation, Checker & Overleaf Bundle Verification (v8.0)

- **`bestpaper-writing` Automated Checks**: `check_draft.py` = **`0` errors** across all 7 main sections and 6 appendix files; `check_figures.py` = **`0` errors** across all 10 figures and 24 tables; `pdftotext` leak scan = **`0` `Stage N` / `.py` / pending leaks**.
- **LaTeX Compilation (`pdflatex` + `bibtex`, official `[review]` ACL two-column style)**:
  - Exit status: `0` · LaTeX errors: **`0`** · BibTeX/LaTeX warnings: **`0`** · Overfull `\hbox`/`\vbox`: **`0`** · `\scriptsize`/`\tiny` occurrences: **`0`**
  - Length: **27 pages total**; Sections 1–5 (including full `Conclusion`) fit strictly inside **Pages 1–8** with **exact uniform float pacing (`1, 1, 2, 2, 2, 2, 2, 2` across Pages 1–8: 8 sleek grid-free red–orange–blue figures + 6 compact composite tables, zero 0-float pages and zero 3-float pileups)**; `Limitations` + `Ethics Statement` + `References` open cleanly at the top of **Page 9**; balanced Appendix **Pages 13–27** (`Table 24` on Page 26, `Figure 10` + aligned `Tables 25–26` + balanced prose on final **Page 27**); single-line **Table 7/8** & zero bare `\multicolumn` across all 26 tables.
- **Overleaf Bundle**: [LittleLearner_Calib_ACL_Overleaf_v8.0.zip](../LittleLearner_Calib_ACL_Overleaf_v8.0.zip) (37 clean source/figure files, POSIX `/` paths, standalone clean-directory converged compile verified at **27 pages / 0 errors / 0 warnings / 0 overfulls**).
