# Writing Report (`bestpaper-writing` + GLES/VERPO Modular ACL Architecture)

## 1. Paper Framing & Routing

- **Title**: *Does Confidence Track Knowledge? Disentangling Generation, Verification, and Metacognition under Controlled Pretraining Exposure*
- **Handle**: `BoundaryAudit` (`\framework`)
- **Primary Route**: **L4 (`re-examination`) + L5 (`mechanism`)** — tension types `belief-overturned` (explicit verbal/logit confidence fails to track controlled pretraining boundaries and fails item-level individuated metacognition) + `unexplained-phenomenon` (same-backbone RLVR causes cross-domain calibration collapse on science while conserving internal linear subspaces via late-layer readout rotation).
- **Single-Sentence Claim**: Under controlled pretraining exposure across frozen architecture-matched pairs, single-pass explicit confidence fails to track true item-level competence due to elicitation dissociation and checkpoint rater bias, whereas disjoint rollout consistency reliably identifies individual model competence and fold-safe residualized hidden-state probes reveal orthogonal curriculum-boundary encoding plus late-layer post-training readout rotation.
- **Core Insight**: Holding architecture, parameter scale, and post-training constant across `LittleLearner` (K–5) and `Unfiltered` pairs separates domain-level boundary awareness from item-level individuated self-knowledge, format-induced verification illusions from true knowledge-bounded verification, and conserved internal cognitive geometry from late-layer post-training readout distortion.
- **Closest Prior Work**: Moran & Whiting (2026) (*LLMs Show No Signs of Verbalized Individuated Metacognition*), Bereket & Leskovec (2025) (*Uncalibrated Reasoning: GRPO Induces Overconfidence*), Sahoo et al. (2026) (*Linear Probes Detect Task Format*), Sanz-Guerrero et al. (2026), and Li et al. (2026) (`LittleLearner`).

## 2. Claim-to-Evidence Map

| Claim | Section | Quantitative Evidence (Tables / Figures) | Scope / Calibration Boundary |
|---|---|---|---|
| Controlled pretraining creates a monotonic multi-scale competence chasm on `Main-512` | `sec:exp1` | `tab:exp1`, `fig:gen-vs-verify`, `tab:app-basecot` | Open-ended math evaluated on official matched GRPO pairs (0.6B/1.3B/5B); pure-Base math floor documented in `tab:app-basecot`. |
| Elicitation double dissociation: zero-CoT `PrefillPct` transitions at 5B while `P(True)` stays inversely calibrated | `sec:exp1` | `tab:exp1`, `fig:inverse-boundary`a, `tab:app-5b-scope` | Confirmatory on frozen `Main-512` ($K=16$); `P(True)` ceiling saturation quantified in log-odds space. |
| Coarse domain sensitivity at 5B does not confer within-scope item-level individuated metacognition; disjoint agreement succeeds across scales | `sec:exp2` | `tab:exp2`, `fig:individuated-probes`a | Within-standard permutation tests + Split-Sample IV on disjoint rollout halves; 1.3B Beyond discordant $L$-wins cell is sparse ($n=5$). |
| Cross-model `P(True)` gaps reflect checkpoint rater bias; style-matched verification collapses beyond K–5; CoT-Verify separates compute-bound vs. knowledge-bound limits | `sec:exp3` | `tab:exp3`, `fig:gen-vs-verify`, `fig:posttraining-cot`b, `tab:app-cotverify` | Exact $2\times 2$ identity + `TF`/`FT` swap control; Grade 8 covers `8.EE.C.7` linear equations; full `Main-512` matrix is single-pass paired with stratified CoT-Verify. |
| Larger sampling budget monotonically lowers stable errors; `P(True)` is blind inside $S=1.0$; residualized probes uncover orthogonal boundaries and pretraining-gated correctness | `sec:exp4` | `tab:exp4`, `fig:individuated-probes`b | Nested $K \in \{4, 8, 16\}$; frozen `fp32` hidden states with fold-safe OLS removal of length, grade, and equation confounds. |
| Math GRPO causes multi-scale non-math ScienceQA calibration collapse while conserving internal subspaces; pure-Base anti-verification is position-invariant; external `Qwen2.5-1.5B` replicates core phenomena | `sec:exp5` | `tab:exp5`, `fig:posttraining-cot`a,c,d, `tab:app-transfer` | Option rotation (`rot1`) separates letter-sensitive Base MCQ/MSP priors (explicitly qualified in Limitations) from position-invariant letter-free anonymous text verification. |

## 3. Figure & Table Plan

- **Main Body (Strictly 8.0 Pages: Sections 1–5 end on Page 8; Limitations + Ethics + References start on Page 9)**:
  - `fig:inverse-boundary` (`fig/fig1_inverse_boundary.pdf`): 2-panel vector PDF — competence DiD vs. overconfidence $\Delta\Delta G$ across scales (a) + pure-Base 5B ScienceQA Acc/MSP/Anti-Verification across Grades 2–8 (b).
  - `fig:overview` (`fig/fig_overview.tex`): Left-to-right TikZ architecture diagram of the 4 decoupled constructs.
  - `fig:individuated-probes` (`fig/fig2_individuated_probes.pdf`): 2-panel vector PDF — discordant-pair AUROC (a) + fold-safe residualized probe & orthogonal boundary cosine (b).
  - `fig:gen-vs-verify` (`fig/fig3_gen_vs_verify.pdf`): 2×3 vector PDF — generation chasm (top) vs. style-matched vs. uncontrolled format-shortcut verification (bottom).
  - `fig:posttraining-cot` (`fig/fig4_posttraining_cot.pdf`): 2×2 vector PDF — same-backbone mirror flip (a), CoT-Verify compute-vs-knowledge split (b), cross-checkpoint subspace conservation (c), ScienceQA GRPO collapse vs. `rot1` anti-verification (d).
  - `tab:intro-comparison` + `tab:exp1`–`tab:exp5`: 6 crisp `booktabs` tables (zero vertical rules, 2-line `\makecell` headers, exact verified numbers; prose strictly qualitative with zero hardcoded table values).
- **Modular Clickable Appendix (`Appendix/Appendix_Menu.tex`, Pages 11–18)**:
  - Appendix A (`Extended_Related_Work.tex`), Appendix B (`Notation.tex`), Appendix C (`Statistical_Protocol.tex`), Appendix D (`Experimental_Details.tex` — pinned HF revisions, dataset SHA-256 manifests, prompt templates, 0.6B Base-CoT floor, 5B scope breakdown, full cross-checkpoint probe transfer, full 3-scale CoT-Verify matrix, and 24-run empirical registry).

## 4. Automated Checks & Compilation Verification

- **LaTeX Compilation (`pdflatex` + `bibtex`, official `[review]` ACL style)**:
  - Exit status: `0` (4-pass clean convergence)
  - LaTeX errors: **`0`** · BibTeX errors/warnings: **`0`** · LaTeX/hyperref/lineno warnings: **`0`** · Overfull `\hbox`: **`0`**
  - Main body length: **8.0 pages** (Sections 1–5 end cleanly at line 489 on Page 8; mandatory Limitations + Ethics Statement + References start at line 490 on Page 9; total PDF = 18 pages including 8-page single-column Appendix).
  - Visual PDF inspection via `pdftoppm` PNG rendering confirmed zero text/legend collisions across all 5 figures and all tables.
- **`bestpaper-writing` Automated Checks**:
  - `abstract.tex`: 178 words (award median 174), 8 sentences, `0` errors, `0` warnings, `0` dashes, `0` trailing participial tails, `0` hedges/boosters.
  - `introduction.tex`: 544 words, 26 sentences (exact award median), `0` prose dashes, `0` hedges/boosters; the `colon_or_dash_sentences` metric is inflated by LaTeX `\cref{sec:...}`/`\cref{tab:...}` label colons that `check_draft.py` does not strip (actual prose uses colons sparingly for the italicized research question and enumerated findings).
  - `method.tex`: `0` prose dashes; the 5 `dash` flags reported by `check_draft.py` are regex false positives on mathematical subtraction operators (`-`) inside `\begin{equation}...\end{equation}` blocks (the checker strips inline `$...$` math only).
  - `experiments.tex`, `related_work.tex`, `conclusion.tex`: `0` errors, `0` warnings.
  - `check_figures.py`: `0` errors; 1 benign placement note (`fig:individuated-probes` is `\input`ted at the end of Section 2.3 so LaTeX places it atop Page 5 directly alongside Section 3.3, avoiding two-column starred-float page deferral).
