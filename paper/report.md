# v8.3 论文复核与交付（2026-12-26）

- **统计口径**　答前主分析采用 Avg@8，并列出按 greedy 正误计算的敏感性结果。单题与零方差的验答统计不报告区间或显著性。详见[复核记录](../experiment_result/README.md#v83-replay)。`[verified: main_sections/experiments.tex L37，Appendix/Statistical_Protocol.tex L8–10]`
- **干预结果**　图 6、图 9 和附录使用分离目标的 Cold、W-KL 结果。图 6 空分母以短横线表示。表 27 的 LL Cold 小学答对后改错为 39.1%。跨层结果的描述限于相应层和冻结正确性标签。`[verified: main_sections/experiments.tex L130，Appendix/Post_Mitigation_Audit.tex L135、L224–226、L251]`
- **交付**　[匿名稿](main.pdf) 和 [Overleaf 工程](../LittleLearner_Calib_ACL_Overleaf_v8.3.zip) 保留审稿格式。署名预印本另存在本机。匿名与署名包分别含 36、37 个文件，署名包带 main.bbl。两个版本均为 27 页，结论在第 8 页，第 9 页为局限性，第 12 页为附录目录。`[verified: v8.3 ZIP 清单、pdftotext 第 8、9、12 页]`
- **排版与写作检查**　最终编译无未解引用、LaTeX Warning 或 Overfull。匿名与署名稿分别有 117、101 条 Underfull 松排提示。写作检查摘要通过，引言有 5 条密度和句式提示。图表检查提示生成与验答图的首次引用位置，源文件中方法段已在图前引用。`[verified: main.log 的 Underfull 统计，check_draft.py 输出 0 errors 5 warnings，check_figures.py 输出 0 errors 1 warning，main_sections/method.tex L14、L24]`

---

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
