# P-Accept Evaluation Report: Does Confidence Track Knowledge? Disentangling Generation, Verification, and Metacognition under Controlled Pretraining Exposure

> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K=10` `topic_matched` peers · `M=3` permutations · vision `ON` · bidirectional A/B+B/A pairwise `ON` · mean topic similarity `0.123` · Peer sources Official PDF 10

## Executive Verdict & Positioning

### Positioning: **Strong Accept**  |  $P(\text{Accept}) = \mathbf{93.8\%}$ *(90% CI: [80.9%, 98.5%])*  |  Single-Shot Lottery $P_{\text{1-shot}} = \mathbf{76.6\%}$

```text
[ Reject ] ── [ Borderline Reject ] ── [ Borderline Accept ] ── [ Accept ] ── [ ★ STRONG ACCEPT ★ ]
```

> **Takeaway:** Top-tier standing well above accepted peers (competitive for Oral / Spotlight / Best Paper recognition).

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **93.8%** *(90% CI: 80.9%–98.5%)* | **4.37×** the ACL base rate (21.5%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **76.6%** *(90% CI: 62.3%–86.7%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Strong Accept** (`+4.02` log-odds lift) | Cutoffs at ACL: Rej `<9.4%` · B-Rej `<23.6%` · B-Acc `<48.8%` · Acc `<68.2%` · Strong `≥68.2%` & Stage 2 `>50%` |
| **Target Venue** | **ACL** ($\pi_v = 21.5\%$) | Benchmarked against $K = 10$ prior-year accepted peers ($M = 3$ permutations) |
| **Offline Evaluator** | `host-subagent:subagent` | Host subagent isolated mode (fresh prompt-isolated subagents; no web search) |
| **Signal Breakdown** | Listwise `98.6%` · Direct Pairwise `58.4%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |
| **Peer Alignment (Sanity Check)** | **N/A** (insufficient tier contrast) | Gate `INSUFFICIENT_TIERS`: no contrasted peer tiers (unverified) |
| **Stage 2 Top-Tier Standing** | **N/A** | Too few distinct top-tier peers for Stage 2; Stage 1 result unchanged. |

---

## Dimension Standing vs. 10 Accepted ACL Peers

| Dimension | Peer Percentile | Visual Standing | Mean Rank (of 11) | Assessment |
| :--- | :---: | :--- | :---: | :--- |
| **Novelty** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Methodology** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Experiments** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Clarity** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Veto Resistance** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Overall** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `+4.498`
- **Cohort-Anchored Relative Score Z-Score:** `+3.78` (candidate `7.40` vs. ref mean `3.46`)
- **Permutation Stability ($\sigma_{perm}$):** `0.000`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)

- **Record vs. Stratified Accepted Anchors (`#2 / #5 / #8`):** **3 / 3 wins** (`100%`, mean dominance margin `+2.50` on $[-3, +3]$) · A/B+B/A swap-consistent `100%`

| Anchor Peer | Outcome | Margin | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `ACL2025_2025_acl-long_940_a5bd69a2020c` | **WIN** | `+3.0` | Paper_A stands a clear tier above Paper_B in scientific rigor, experimental controls, and depth of insight, pairing airtight statistical diagnostics, cross-family 7B external replication, and causal depth interventions with transparent scoping of its limitations. By contrast, Paper_B is an incremental O-LoRA variant whose random null-space rationale contradicts first-principles linear algebra, whose own Table 4 implicates unablated update-norm shrinkage as the primary mechanism, and whose evaluation omits the norm-matched baselines and ablations required to validate its central claim. |
| `ACL2025_2025_acl-long_361_b0ab13bd0b95` | **WIN** | `+2.0` | Paper_A clearly wins because it delivers rigorous, mathematically sound, cross-family validated mechanistic insights into LLM calibration and RLVR miscalibration while transparently bounding its confounds and negative results. In contrast, Paper_B's incremental engineering pipeline is undermined by gold-conditioned input augmentation leakage, train-set verifier evaluation, heavily confounded tool/RAG baseline comparisons, and glaring arithmetic and compute-accounting inconsistencies. |
| `ACL2025_2025_acl-long_390_b955dbd5169e` | **WIN** | `+2.5` | Paper_A is decisively stronger than Paper_B because it delivers deep, falsifiable mechanistic and causal insights backed by rigorous statistical controls, cross-family replication, and transparent scoping of its Tier 1 limitations. By contrast, Paper_B offers an incremental, theoretically ad hoc weighted-voting heuristic evaluated on heavily filtered 500-item subsets without significance testing and marred by multiple factual and numerical errors. |

---

## Peer-Comparative Diagnostics & Actionable Revisions

- **Champion Defense (`solid`):** A senior evaluation or interpretability PC member would credibly advocate for Accept based on the rigorous quasi-experimental diagnostics, cross-family 7B OLMo-2 replication, crisp pre- vs. post-generation OOF transfer mechanics, and causal late-layer merging dissection. However, moderate algorithmic novelty, the Tier 1 SFT/RL confound, and heavy appendix offloading keep this firmly below strong-champion or award caliber.
- **Veto Risk / Fatal Flaw Audit (`major`):** The primary Tier 1 controlled-exposure pairs (GRPO-MATH-EXPERT) confound pretraining exposure with differing SFT chat scopes and RL temperatures, while the sole zero-GRPO 5B Base anchor is evaluated only on tiny PILOT where the boundary competence chasm vanishes under Avg@8 (ΔΔp = +.003, p=.909). Compounding this causal gap, core quantitative evidence for headline RQ3 probing, OLMo-2 four-stage trajectories, and 1.3B merging failure is absent from the main paper, and Table 4A omits calibrated raw and grade-only baselines.

### Where Your Draft Beats Accepted Peers
- Clean 3-way same-backbone control on LittleLearner-5B (Fig. 1b) proves that both pure Base and Chatty SFT PrefillPct drift upward beyond K–5 while only GRPO flips downward, directly refuting a naive pretraining scale-transition interpretation.
- Exact 2x2 candidate-versus-rater decomposition (Table 3) robustly demonstrates that checkpoint rater bias accounts for 96.9%–122.2% of cross-model P(True) gaps across controlled pairs and replicates at 98.8% on independent non-Qwen OLMo-2-7B (DPO vs. RLVR on MATH-200), alongside decisive compute-matched Agreement@8 superiority (.671–.879 vs. .449–.500).
- Strict out-of-fold Chatty→GRPO layer-wise probing (Fig. 4a) delivers a sharp mechanistic dissociation: pre-generation residualized solvability survives post-training (~0.68–0.77 AUROC) with monotonic depth-wise cosine rotation (~0.73→0.27), whereas post-generation states collapse to chance (~0.50–0.55) under stereotyped GRPO trajectories.
- Causal depth-graded merging (Table 4B, Fig. 4b) moves beyond correlational probing, replicating late-layer logit-sharpening localization on independent 7B OLMo-2 where late25 rollback to Base cuts MMLU-570 ECE by 48% (.204→.106) with minor MATH-200 cost (44.0%→41.0%) while isolating verbal hijacking as a narrow single-domain RLVR pathology.

### Highest-Leverage Gaps & Revision Priorities
1. Tier 1 controlled-exposure causality is confounded by unmatched SFT chat scopes and RL temperatures across LittleLearner vs. Unfiltered GRPO pairs (with no Unfiltered SFT checkpoint), and the zero-GRPO 5B Base control runs only on tiny PILOT where Avg@8 competence DiD is null (ΔΔp = +.003, p=.909).
2. Severe main-body evidence deficit: zero main-body numbers or tables are shown for RQ3 linear vs. two-layer GELU MLP probes, permutation nulls, and nonlinear grade leakage, for OLMo-2's SFT/DPO intermediate stages and ScienceQA trajectory, for Qwen2.5 replication beyond one T* row, or for the 1.3B causal merging failure—all deferred across appendix Tables 8–25.
3. Unfair and incomplete comparisons in Table 4A: 5-fold CV-trained probes (Distill, DualGate) are compared on ECE against uncalibrated raw P(True) and Agreement@16, while omitting calibrated baselines, PrefillPct, a grade/boundary-only predictor, and K–5 vs. Beyond stratified metrics needed to separate grade-cliff detection from true instance-level calibration.
4. Scale non-replication and small-sample fragility in causal merging and controls: late25 localization fails at 1.3B (requiring uniform rollback), LL-5B merging drops ScienceQA accuracy to 37.3% while evaluating Math K–5 on only ~80 items without CIs in Fig. 4b (while visually spotlighting a near-chance T* flattening star at ECE≈0.04), and Grade 8 MathCAMPS covers only a single curricular standard (8.EE.C.7).

### Blind Comparative Standing Notes
1. Stands alone at the top as the cohort's sole solid accept, pairing cross-family 7B OLMo-2 replication, clean 2x2 rater-bias decomposition, OOF probing dissociation, and causal late-layer merging, though Tier 1 SFT/RL confounding and heavy appendix offloading keep it below standout tier.
2. Stands alone in the top tier as the cohort's only solid-accept paper, combining rigorous quasi-experimental controls, cross-family 7B replication, out-of-fold probing dissociation, and causal late-layer merging whose post-training readout findings remain sound despite Tier 1 SFT/RL confounds and heavy appendix offloading.
3. Sits clearly at the top as the only solid-accept paper in the cohort, delivering rigorous cross-family mechanistic findings across 34 GPU runs (same-backbone PrefillPct control, 2x2 rater-bias decomposition, OOF probing rotation, and causal late-layer merging on OLMo-2-7B) despite moderate algorithmic novelty, a Tier 1 SFT/RL confound, and heavy appendix offloading.

---

## Reference Pool & Protocol Receipt

| # | Prior-Year Accepted Peer | Tier | Blind Rank | Pages | Topic Sim | Source |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Optimizing Decomposition for Optimal Claim Verification | Main | `#10.0` | 20 | `0.087` | Official PDF |
| 2 | Knowledge Boundary of Large Language Models: A Survey | Main | `#4.3` | 27 | `0.115` | Official PDF |
| 3 | LegalReasoner: Step-wised Verification-Correction for Legal Judgment Reasoning | Main | `#7.3` | 17 | `0.058` | Official PDF |
| 4 | CER: Confidence Enhanced Reasoning in LLMs | Main | `#9.0` | 21 | `0.170` | Official PDF |
| 5 | Safe: Enhancing Mathematical Reasoning in Large Language Models via Retrospective Step-aware Formal Verification | Main | `#2.0` | 16 | `0.145` | Official PDF |
| 6 | MMBoundary: Advancing MLLM Knowledge Boundary Awareness through Reasoning Step Confidence Calibration | Main | `#3.7` | 18 | `0.180` | Official PDF |
| 7 | Length Controlled Generation for Black-box LLMs | Main | `#11.0` | 18 | `0.111` | Official PDF |
| 8 | Decoding by Contrasting Knowledge: Enhancing Large Language Model Confidence on Edited Facts | Main | `#6.3` | 11 | `0.131` | Official PDF |
| 9 | Controlled Low-Rank Adaptation with Subspace Regularization for Continued Training on Large Language Models | Main | `#4.0` | 17 | `0.095` | Official PDF |
| 10 | Improving the Calibration of Confidence Scores in Text Generation Using the Output Distribution’s Characteristics | Main | `#7.3` | 11 | `0.138` | Official PDF |

---

*Note: Reported $P(\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \tau^*$) while preserving the exact venue base rate $\mathbb{E}[P(\text{Accept})] = \pi_v$. Single-Shot Committee Lottery $P_{\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*
