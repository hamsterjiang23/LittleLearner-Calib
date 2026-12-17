# P-Accept Evaluation Report: Does Confidence Track Knowledge? Disentangling Generation, Verification, and Metacognition under Controlled Pretraining Exposure

> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K=10` `topic_matched` peers · `M=3` permutations · vision `ON` · bidirectional A/B+B/A pairwise `ON` · mean topic similarity `0.156` · Peer sources Official PDF 10

## Executive Verdict & Positioning

### Positioning: **Accept**  |  $P(\text{Accept}) = \mathbf{87.7\%}$ *(90% CI: [71.2%, 96.1%])*  |  Single-Shot Lottery $P_{\text{1-shot}} = \mathbf{68.8\%}$

```text
[ Reject ] ── [ Borderline Reject ] ── [ Borderline Accept ] ── [ ★ ACCEPT ★ ] ── [ Strong Accept ]
```

> **Takeaway:** Comfortably above the venue's typical acceptance bar and competitive against prior-year accepted papers. *(Probability clears a higher tier, capped at Accept because Stage A flagged a major flaw with a weak or no champion case.)*

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **87.7%** *(90% CI: 71.2%–96.1%)* | **4.08×** the ACL base rate (21.5%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **68.8%** *(90% CI: 54.7%–80.6%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Accept** (`+3.26` log-odds lift) | Cutoffs at ACL: Rej `<9.4%` · B-Rej `<23.6%` · B-Acc `<48.8%` · Acc `<68.2%` · Strong `≥68.2%` & Stage 2 `>50%` |
| **Target Venue** | **ACL** ($\pi_v = 21.5\%$) | Benchmarked against $K = 10$ prior-year accepted peers ($M = 3$ permutations) |
| **Offline Evaluator** | `host-subagent:subagent` | Host subagent isolated mode (fresh prompt-isolated subagents; no web search) |
| **Signal Breakdown** | Listwise `95.3%` · Direct Pairwise `56.3%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |
| **Peer Alignment (Sanity Check)** | **N/A** (insufficient tier contrast) | Gate `INSUFFICIENT_TIERS`: no contrasted peer tiers (unverified) |
| **Stage 2 Top-Tier Standing** | **N/A** | Too few distinct top-tier peers for Stage 2; Stage 1 result unchanged. |

---

## Dimension Standing vs. 10 Accepted ACL Peers

| Dimension | Peer Percentile | Visual Standing | Mean Rank (of 11) | Assessment |
| :--- | :---: | :--- | :---: | :--- |
| **Novelty** | **93.3%** | `███████████░` | 1.67 | Top quartile of accepted |
| **Methodology** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Experiments** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Clarity** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Veto Resistance** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Overall** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `+4.352`
- **Cohort-Anchored Relative Score Z-Score:** `+1.72` (candidate `8.07` vs. ref mean `5.12`)
- **Permutation Stability ($\sigma_{perm}$):** `0.000`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)

- **Record vs. Stratified Accepted Anchors (`#2 / #5 / #8`):** **3 / 3 wins** (`100%`, mean dominance margin `+2.33` on $[-3, +3]$) · A/B+B/A swap-consistent `100%`

| Anchor Peer | Outcome | Margin | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `ACL2025_2025_acl-long_802_e68d63f8cd82` | **WIN** | `+2.0` | Paper_A is clearly stronger in scientific rigor, methodological novelty, and lasting insight, delivering tightly controlled causal diagnostics, verified statistical and algebraic decompositions, and compelling mechanistic explanations of metacognition and post-training readout shifts. Paper_B is a largely incremental extension of SaySelf whose claimed gains are confounded by asymmetric GPT-4o chain supervision and compromised by first-principles mathematical inconsistencies in its cross-modal uncertainty formula and reported ECE metrics. |
| `ACL2025_2025_acl-long_361_b0ab13bd0b95` | **WIN** | `+2.0` | Paper_A clearly wins because its pre-registered, confound-controlled audit delivers deep, broadly generalizable mechanistic insights into LLM metacognition, verification, and RLVR calibration while transparently bounding its scope limitations (GRPO math reliance and single-family 5B scale). By contrast, Paper_B's core empirical claims and dataset value are undermined by major methodological validity defects—including ground-truth-conditioned input fact augmentation, train-set verifier evaluation, unablated retrieval/tool advantages over baselines, unexplained criminal-case binary labeling, and arithmetic errors—alongside incremental algorithmic novelty over existing PRM and self-correction pipelines. |
| `ACL2025_2025_acl-long_390_b955dbd5169e` | **WIN** | `+3.0` | Paper_A is decisively stronger because it executes a pre-registered, causally controlled, and mechanistically grounded investigation that yields genuine scientific insights into LLM metacognition, verification, and post-training calibration collapse under strict statistical and confound controls. By contrast, Paper_B offers an incremental confidence-weighted voting heuristic impaired by unnormalized probability length bias, missing token-relevance baselines, absent statistical testing or calibration audits, and basic factual and reporting errors. |

---

## Peer-Comparative Diagnostics & Actionable Revisions

- **Champion Defense (`weak`):** Although the controlled pretraining-pair framing, 2x2 rater-bias decomposition, format-matched verification control, and cross-domain GRPO collapse audit offer neat empirical diagnostics, a senior PC member would not actively champion this submission given its moderate observational delta on a single 0.6B-5B model family and the multiple forensic confounds, compute-unmatched baselines, and overclaimed probing/scaling narratives exposed in the tables and figures.
- **Veto Risk / Fatal Flaw Audit (`major`):** All paired math boundary audits are heavily confounded by GRPO RLVR distortion (100% verbal hijacking, undocumented RL data scope, no paired SFT/Base controls), while several headline claims suffer from severe overclaiming or internal contradictions—notably the non-monotonic single-checkpoint 5B PREFILLPCT scale transition (reversed by SFT on the same backbone in Figure 5a), the grade-residualization ambiguity and raw-vs.-residualized probe contradiction between Table 5 (0.534) and Figure 5c (~0.77), and scale-cherry-picked ScienceQA anti-verification.

### Where Your Draft Beats Accepted Peers
- Controlled pretraining audit framing using architecture- and scale-matched LittleLearner/Unfiltered pairs (0.6B-5B) with pre-registered MAIN-512 (K=16), full parse/hijack reporting, and BH-FDR control directly targets corpus-heterogeneity confounds in metacognition evaluation.
- Exact 2x2 log-odds decomposition (Table 4) cleanly proves that checkpoint rater bias accounts for 98.6%-100.2% of cross-model P(True) self-evaluation gaps across all three scales, while style-matched distractors (gold>neg, Figure 4) decisively expose illusory Grade-8 verification from integer-vs.-fraction format shortcuts.
- Stratified 256-token CoT-Verify (Figure 5b) produces a crisp behavioral separation at 5B between compute-bound Unfiltered (~0.82-0.88 win rate) and knowledge-bound LittleLearner (~0.55-0.58), complemented by a mathematically sound Split-IV estimator (Table 3) showing strong disjoint rollout agreement (AUROC up to .869, Split-IV slope +.274 to +.427).
- Cross-domain ScienceQA audits (Table 6A) consistently document severe collateral calibration collapse from math GRPO across all six checkpoints (MSP ECE rising from 0.092-0.272 to 0.377-0.615 with 100% verbal hijacking), contrasting sharply with dialogue SFT.

### Highest-Leverage Gaps & Revision Priorities
1. Severe post-training confounding and unsubstantiated 'scale transition': all paired MATHCAMPS audits rely solely on GRPO checkpoints with 100% hijacking and undocumented RL training-data scope (no paired Base or Unfiltered-Chatty SFT), and the headline 5B PREFILLPCT transition rests on N=1 non-monotonic checkpoint pair (+0.129 -> +0.325 -> -0.021 in Table 2/Figure 1a) that flips back to monotonic inverse calibration under Chatty SFT on the identical 5B backbone (Figure 5a).
2. Probing methodology ambiguity and raw-vs.-residualized contradiction: Equation (6) residualizes out grade and equation indicators without clarifying whether w_bound uses raw or residualized states (making near-orthogonality of |cos| in [0.095, 0.208]—already 5x-10x above ~1/sqrt(d) random orthogonality—potentially artifactual), Figure 5c reports ~0.70-0.77 LittleLearner-5B correctness transfer despite Table 5 showing chance residualized correctness (0.534), and Table 5's S=1.0 probe claims rest on n=6-19 Stable-Wrong samples with mixed layers and no CIs.
3. Selective reporting and overclaiming on ScienceQA anti-verification and verification/agreement universality: pure-Base ScienceQA anti-verification (Figure 1b) reverses at 0.6B (58.6% > 52.4%) and 1.3B (48.9% > 47.4%) with almost no 5B competence gap (44.8% vs. 46.2% MCQ accuracy, Table 6A); 5B G6-7 gold>neg is identical for LL (40.4%, raw p=.010 in a BH-q column) and Unf (40.5%, q=.151, Table 4); and 1.3B Beyond Disjoint AGREEMENT fails the permutation test (BA0=.555, p=.347, CI [.40, .86], Table 3).
4. Compute-unmatched baselines and narrow external scope: Experiment 2 pits 16-rollout full-CoT agreement against single-pass zero-CoT PREFILLPCT and single-pass P(True)/log-prob with no compute-matched baselines (e.g., multi-sample P(True), semantic entropy, or post-CoT verification), Grade 8 covers only one standard (linear equations), and external validation (Qwen2.5-1.5B, n=160, K=8, 65% G8 parse) lacks a pretraining-controlled pair and cannot verify paired boundary findings.

### Blind Comparative Standing Notes
1. Sits at the top of the cohort as one of only two papers with moderate conceptual novelty and multiple convincingly proven, pre-registered diagnostic findings (98.6%-100.2% 2x2 rater-bias decomposition, format-matched shortcut controls, Split-IV agreement, and cross-domain GRPO calibration collapse), despite GRPO confounding on paired math audits and overclaimed 5B scaling/probing narratives.
2. Leads this cohort with a genuinely novel controlled-pretraining diagnostic framing, algebraically sound 2x2 rater-bias and Split-IV analyses, and multiple convincingly proven findings (shortcut collapse, CoT-Verify separation, multi-scale GRPO calibration collapse), though GRPO confounding on paired math audits and probing/scaling overclaims keep it below standout accept territory.
3. Top-tier in this cohort because its controlled-pretraining diagnostic framing and sound Split-IV and exact 2x2 log-odds tools rigorously prove four substantive empirical findings (rater bias dominance, format shortcuts, CoT-Verify separation, and multi-scale GRPO calibration collapse), even though paired math audits are GRPO-confounded and its 5B scale-transition, probing, and pure-Base ScienceQA claims are overclaimed.

---

## Reference Pool & Protocol Receipt

| # | Prior-Year Accepted Peer | Tier | Blind Rank | Pages | Topic Sim | Source |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Optimizing Decomposition for Optimal Claim Verification | Main | `#10.0` | 20 | `0.126` | Official PDF |
| 2 | Knowledge Boundary of Large Language Models: A Survey | Main | `#4.3` | 27 | `0.184` | Official PDF |
| 3 | LegalReasoner: Step-wised Verification-Correction for Legal Judgment Reasoning | Main | `#6.7` | 17 | `0.076` | Official PDF |
| 4 | CER: Confidence Enhanced Reasoning in LLMs | Main | `#9.0` | 21 | `0.205` | Official PDF |
| 5 | Safe: Enhancing Mathematical Reasoning in Large Language Models via Retrospective Step-aware Formal Verification | Main | `#2.0` | 16 | `0.197` | Official PDF |
| 6 | MMBoundary: Advancing MLLM Knowledge Boundary Awareness through Reasoning Step Confidence Calibration | Main | `#3.0` | 18 | `0.220` | Official PDF |
| 7 | Length Controlled Generation for Black-box LLMs | Main | `#11.0` | 18 | `0.128` | Official PDF |
| 8 | Decoding by Contrasting Knowledge: Enhancing Large Language Model Confidence on Edited Facts | Main | `#7.3` | 11 | `0.167` | Official PDF |
| 9 | Controlled Low-Rank Adaptation with Subspace Regularization for Continued Training on Large Language Models | Main | `#4.7` | 17 | `0.092` | Official PDF |
| 10 | Improving the Calibration of Confidence Scores in Text Generation Using the Output Distribution’s Characteristics | Main | `#7.0` | 11 | `0.167` | Official PDF |

---

*Note: Reported $P(\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \tau^*$) while preserving the exact venue base rate $\mathbb{E}[P(\text{Accept})] = \pi_v$. Single-Shot Committee Lottery $P_{\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*
