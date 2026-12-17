# P-Accept Evaluation Report: Does Confidence Track Knowledge? Disentangling Generation, Verification, and Metacognition under Controlled Pretraining Exposure

> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K=10` `topic_matched` peers · `M=3` permutations · vision `ON` · bidirectional A/B+B/A pairwise `ON` · mean topic similarity `0.126` · Peer sources Official PDF 10

## Executive Verdict & Positioning

### Positioning: **Accept**  |  $P(\text{Accept}) = \mathbf{86.8\%}$ *(90% CI: [69.9%, 95.8%])*  |  Single-Shot Lottery $P_{\text{1-shot}} = \mathbf{67.9\%}$

```text
[ Reject ] ── [ Borderline Reject ] ── [ Borderline Accept ] ── [ ★ ACCEPT ★ ] ── [ Strong Accept ]
```

> **Takeaway:** Comfortably above the venue's typical acceptance bar and competitive against prior-year accepted papers. *(Probability clears a higher tier, capped at Accept because Stage A flagged a major flaw with a weak or no champion case.)*

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **86.8%** *(90% CI: 69.9%–95.8%)* | **4.04×** the ACL base rate (21.5%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **67.9%** *(90% CI: 53.8%–80.0%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Accept** (`+3.18` log-odds lift) | Cutoffs at ACL: Rej `<9.4%` · B-Rej `<23.6%` · B-Acc `<48.8%` · Acc `<68.2%` · Strong `≥68.2%` & Stage 2 `>50%` |
| **Target Venue** | **ACL** ($\pi_v = 21.5\%$) | Benchmarked against $K = 10$ prior-year accepted peers ($M = 3$ permutations) |
| **Offline Evaluator** | `host-subagent:subagent` | Host subagent isolated mode (fresh prompt-isolated subagents; no web search) |
| **Signal Breakdown** | Listwise `95.2%` · Direct Pairwise `52.0%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |
| **Peer Alignment (Sanity Check)** | **N/A** (insufficient tier contrast) | Gate `INSUFFICIENT_TIERS`: no contrasted peer tiers (unverified) |
| **Stage 2 Top-Tier Standing** | **N/A** | Too few distinct top-tier peers for Stage 2; Stage 1 result unchanged. |

---

## Dimension Standing vs. 10 Accepted ACL Peers

| Dimension | Peer Percentile | Visual Standing | Mean Rank (of 11) | Assessment |
| :--- | :---: | :--- | :---: | :--- |
| **Novelty** | **90.0%** | `███████████░` | 2.00 | Top quartile of accepted |
| **Methodology** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Experiments** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Clarity** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Veto Resistance** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Overall** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `+4.281`
- **Cohort-Anchored Relative Score Z-Score:** `+1.93` (candidate `8.17` vs. ref mean `4.91`)
- **Permutation Stability ($\sigma_{perm}$):** `0.000`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)

- **Record vs. Stratified Accepted Anchors (`#2 / #5 / #8`):** **3 / 3 wins** (`100%`, mean dominance margin `+2.00` on $[-3, +3]$) · A/B+B/A swap-consistent `100%`

| Anchor Peer | Outcome | Margin | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `ACL2025_2025_acl-long_802_e68d63f8cd82` | **WIN** | `+2.0` | Paper_A is clearly stronger because its first-principles experimental controls, verified algebraic decompositions, permutation-tested residualized probes, and causal layer-wise merging produce genuinely consequential scientific insights while candidly bounding confounds with same-backbone and pure-Base controls. By contrast, Paper_B is an incremental step-level extension of SaySelf weakened by a fundamental sign contradiction in its multimodal uncertainty aggregation, unisolated GPT-4o reasoning-chain distillation driving its task gains, and poor residual calibration error. |
| `ACL2025_2025_acl-long_361_b0ab13bd0b95` | **WIN** | `+2.0` | Paper_A is clearly stronger because it contributes novel, high-precision statistical and causal mechanistic tools that yield well-controlled scientific findings while transparently scoping its SFT-mismatch and single-family caveats. Although Paper_B contributes a useful legal corpus, its methodological novelty is incremental and its headline empirical claims are severely compromised by train-set leakage in verifier validation, hindsight GPT-4 fact augmentation, arithmetic reporting errors, and heavily lopsided supervision, retrieval, tool, and compute budgets relative to baselines. |
| `ACL2025_2025_acl-long_390_b955dbd5169e` | **WIN** | `+2.0` | Paper_A is clearly stronger because it delivers genuine scientific and mechanistic discoveries backed by pre-registered multi-angle controls, algebraic decompositions, permutation-tested residualized probes, and causal weight-merging dissections, while transparently scoping its single-family and SFT-mismatch limitations. In contrast, Paper_B offers only an incremental weighted-voting heuristic undermined by unnormalized token-length bias, missing significance testing, careless factual and arithmetic errors, and self-contradictory ablation claims. |

---

## Peer-Comparative Diagnostics & Actionable Revisions

- **Champion Defense (`weak`):** While a senior PC member will appreciate the statistical rigor and three clean diagnostic findings (compute-matched dispersion, 2x2 rater decomposition, and same-backbone GRPO readout flip), the paper relies on a single post-training-confounded checkpoint suite and offers no compelling methodological breakthrough. Given that DualGate is a negative result, PrefillPct fails externally, and several mechanistic claims overstate or contradict Tables 5-7 and Figures 1b/5b, a PC member is unlikely to actively champion acceptance without major revision and tighter scoping.
- **Veto Risk / Fatal Flaw Audit (`major`):** The primary controlled-pretraining claim is confounded across the main three-scale open-ended math audit because the paired GRPO checkpoints have mismatched preceding SFT scopes and RL temperatures (with no Unfiltered SFT control), while pure-Base models either fail at 0.6B/1.3B or yield a null Avg@8 boundary DiD at 5B. Compounding this confound, three headline mechanistic claims—near-null residualized probe cosines, the pretraining blind-spot attribution of 1x head decay, and intact-accuracy late-layer causal merging—suffer from algebraic/interpretive flaws or direct contradictions in Tables 5 and 7 and Figure 5B.

### Where Your Draft Beats Accepted Peers
- Compute-matched disjoint-half evaluation (Table 3, Figure 3A) convincingly proves that behavioral dispersion (Agreement@8 AUROC 0.671-0.836, Neg-Ent@8 0.667-0.840) and Split-Sample IV (beta_IV +0.326 to +0.391) outperform explicit confidence even when P(True) receives identical 8x rollout compute (Mean-P(True)@8 AUROC 0.449-0.481).
- Exact algebraic 2x2 rater decomposition (Equation 3, Table 4) decisively shows that cross-model P(True) log-odds gaps are 96.9%-100.6% checkpoint rater bias on both all and discordant items, while style-matched distractors and CoT-Verify (Figure 4B) cleanly expose format shortcuts and compute- vs. knowledge-bound verification.
- Three-way same-backbone controls on 5B LittleLearner (Base, Chatty SFT, GRPO in Figure 4A) convincingly isolate GRPO readout rotation as the driver of downward 5B PrefillPct shifts rather than an emergent pretraining scale transition.
- Strong statistical discipline throughout, including a frozen pre-registered MAIN-512 split, standard-stratified bootstrap 95% CIs, uniform BH-FDR control, TF/FT order swaps, ScienceQA option-rotation controls (rot1), and an unusually transparent Limitations section.

### Highest-Leverage Gaps & Revision Priorities
1. Confounded primary controlled pairs: the main three-scale math checkpoints (GRPO-Math-Expert) differ across families in preceding SFT chat scope and RL temperature with no Unfiltered SFT control, while pure-Base models sit at the chance floor at 0.6B/1.3B and yield a null Avg@8 boundary DiD (+0.003, p=0.909) at 5B (Table 2), undermining the core controlled-exposure isolation.
2. Contradicted blind-spot attribution and algebraic probe-cosine artifact: Table 7A shows pretrained Unfiltered-5B suffers an even worse 1x Beyond AUROC (0.514) than K-5-restricted LittleLearner-5B (0.608), refuting the claim that 1x head decay uniquely reflects unlearned pretraining blind spots; meanwhile, grade-residualizing H_l in d >> n mechanically suppresses |cos(w_resid_corr, w_bound)| toward zero (Table 5), and Nested-CV reduces the claimed 5B probe separation to overlapping CIs (0.539 vs. 0.586).
3. Overclaimed causal merging and cherry-picked Figure 1b ScienceQA result: late25 merging cuts MathCAMPS K-5 accuracy from ~61% to 53.8% (losing over half of GRPO's gain over Chatty SFT's 48.8%) while only reducing ECE on chance-level (37.3%) ScienceQA predictions and failing to localize ECE at 1.3B (Table 7B, Figure 5B); Figure 1b highlights 5B ScienceQA anti-verification despite virtually no MCQ competence gap (44.8% vs. 46.2%) and an opposite direction at 0.6B and 1.3B (Table 6A).
4. Missing baselines, underwhelming named methods, and narrow scope: answer sequence log-probabilities (Section 2.2) and Maj-s@8 are missing from main Tables 3 and 7A, PrefillPct fails on external Qwen2.5-1.5B-Instruct (0.400 vs. 0.748 verbal, Table 6B), DualGate fails to beat plain ridge distillation on LittleLearner-5B, and controlled pairs come from a single model family tested on a single Grade 8 math standard (8.EE.C.7).

### Blind Comparative Standing Notes
1. Top of the cohort because it combines moderate methodological novelty with the cohort's strongest statistical hygiene to decisively prove three substantive diagnostic findings (compute-matched behavioral dispersion with Split-Sample IV, exact 2x2 rater-bias decomposition, and same-backbone GRPO readout rotation), even though mismatched SFT/RL pairs confound its pretraining-isolation umbrella and three secondary mechanistic claims are overclaimed.
2. Top of the cohort because it combines moderate experimental-design novelty with by far the strongest statistical hygiene and three rigorously proved diagnostic findings, even though its controlled-pretraining isolation and three secondary mechanistic claims are confounded or overstated.
3. Leads the cohort via moderate novelty and three statistically rigorous, convincingly proven diagnostic findings on compute-matched dispersion, rater-bias decomposition, and GRPO readout rotation, though confounded pretraining pairs and secondary overclaims keep it short of standout accept caliber.

---

## Reference Pool & Protocol Receipt

| # | Prior-Year Accepted Peer | Tier | Blind Rank | Pages | Topic Sim | Source |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Optimizing Decomposition for Optimal Claim Verification | Main | `#10.0` | 20 | `0.081` | Official PDF |
| 2 | Knowledge Boundary of Large Language Models: A Survey | Main | `#4.7` | 27 | `0.178` | Official PDF |
| 3 | LegalReasoner: Step-wised Verification-Correction for Legal Judgment Reasoning | Main | `#7.3` | 17 | `0.055` | Official PDF |
| 4 | CER: Confidence Enhanced Reasoning in LLMs | Main | `#9.0` | 21 | `0.154` | Official PDF |
| 5 | Safe: Enhancing Mathematical Reasoning in Large Language Models via Retrospective Step-aware Formal Verification | Main | `#2.0` | 16 | `0.127` | Official PDF |
| 6 | MMBoundary: Advancing MLLM Knowledge Boundary Awareness through Reasoning Step Confidence Calibration | Main | `#3.3` | 18 | `0.187` | Official PDF |
| 7 | Length Controlled Generation for Black-box LLMs | Main | `#11.0` | 18 | `0.099` | Official PDF |
| 8 | Decoding by Contrasting Knowledge: Enhancing Large Language Model Confidence on Edited Facts | Main | `#7.0` | 11 | `0.134` | Official PDF |
| 9 | Controlled Low-Rank Adaptation with Subspace Regularization for Continued Training on Large Language Models | Main | `#4.0` | 17 | `0.089` | Official PDF |
| 10 | Improving the Calibration of Confidence Scores in Text Generation Using the Output Distribution’s Characteristics | Main | `#6.7` | 11 | `0.153` | Official PDF |

---

*Note: Reported $P(\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \tau^*$) while preserving the exact venue base rate $\mathbb{E}[P(\text{Accept})] = \pi_v$. Single-Shot Committee Lottery $P_{\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*
