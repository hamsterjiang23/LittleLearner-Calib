# P-Accept Evaluation Report: Does Confidence Track Knowledge? Disentangling Generation, Verification, and Metacognition under Controlled Pretraining Exposure

> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K=10` `topic_matched` peers · `M=3` permutations · vision `ON` · bidirectional A/B+B/A pairwise `ON` · mean topic similarity `0.124` · Peer sources Official PDF 10

## Executive Verdict & Positioning

### Positioning: **Strong Accept**  |  $P(\text{Accept}) = \mathbf{92.2\%}$ *(90% CI: [78.0%, 97.9%])*  |  Single-Shot Lottery $P_{\text{1-shot}} = \mathbf{74.1\%}$

```text
[ Reject ] ── [ Borderline Reject ] ── [ Borderline Accept ] ── [ Accept ] ── [ ★ STRONG ACCEPT ★ ]
```

> **Takeaway:** Top-tier standing well above accepted peers (competitive for Oral / Spotlight / Best Paper recognition).

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **92.2%** *(90% CI: 78.0%–97.9%)* | **4.29×** the ACL base rate (21.5%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **74.1%** *(90% CI: 59.9%–84.8%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Strong Accept** (`+3.76` log-odds lift) | Cutoffs at ACL: Rej `<9.4%` · B-Rej `<23.6%` · B-Acc `<48.8%` · Acc `<68.2%` · Strong `≥68.2%` & Stage 2 `>50%` |
| **Target Venue** | **ACL** ($\pi_v = 21.5\%$) | Benchmarked against $K = 10$ prior-year accepted peers ($M = 3$ permutations) |
| **Offline Evaluator** | `host-subagent:subagent` | Host subagent isolated mode (fresh prompt-isolated subagents; no web search) |
| **Signal Breakdown** | Listwise `97.5%` · Direct Pairwise `62.6%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |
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

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `+4.493`
- **Cohort-Anchored Relative Score Z-Score:** `+2.64` (candidate `7.97` vs. ref mean `4.05`)
- **Permutation Stability ($\sigma_{perm}$):** `0.000`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)

- **Record vs. Stratified Accepted Anchors (`#2 / #5 / #8`):** **3 / 3 wins** (`100%`, mean dominance margin `+2.83` on $[-3, +3]$) · A/B+B/A swap-consistent `100%`

| Anchor Peer | Outcome | Margin | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `ACL2025_2025_acl-long_940_a5bd69a2020c` | **WIN** | `+2.5` | Paper_A stands a clear tier above Paper_B in scientific significance, methodological rigor, and empirical breadth, delivering cross-family replications, clean algebraic/causal diagnostics, and transparently scoped limitations whose localized flaws (2x decode-cost accounting for Trace+1-Check and constrained LoRA mitigation budgets) do not undermine its core findings. In contrast, Paper_B offers an incremental random-subspace tweak on O-LoRA whose central mechanistic explanation is contradicted by its own parameter measurements, omits critical ablations and baseline tuning, and overlooks substantial memory overhead at large k. |
| `ACL2025_2025_acl-long_841_8d9b55bed7a7` | **WIN** | `+3.0` | Paper_A is a clear tier above Paper_B because it pairs genuine scientific depth and cross-family empirical rigor with mathematically sound causal diagnostics whose core conclusions remain intact despite localized flaws like the 2-pass cost framing and modest LoRA mitigation budgets. In contrast, Paper_B combines thin novelty over standard contrastive decoding with broken formalization in its main novel module, omits contrastive baselines and critical knowledge-editing locality checks, and sees its IKE gains largely evaporate under realistic full-batch retrieval. |
| `ACL2025_2025_acl-long_390_b955dbd5169e` | **WIN** | `+3.0` | Paper_A operates a clear tier above Paper_B in scientific depth, methodological rigor, and conceptual impact, establishing well-controlled causal and mechanistic insights into LLM knowledge boundaries alongside a compute-matched practical remedy validated with formal statistical testing and cross-family replication. By contrast, Paper_B offers a narrow, incremental voting heuristic undermined by unnormalized probability weighting, aggressive benchmark filtering without significance testing, flawed baseline definitions, contradictory ablation conclusions, and basic model-architecture errors. |

---

## Peer-Comparative Diagnostics & Actionable Revisions

- **Champion Defense (`solid`):** A senior PC member in interpretability or LLM evaluation could credibly champion acceptance for the controlled pretraining-exposure paradigm, the crisp 2x2 rater-bias decomposition (~97-122% across scales and families), and the impressive breadth of empirical and causal audits. However, incremental and overclaimed remedies, unfair compute-cost accounting, and underpowered sub-controls prevent a strong-champion or Best-Paper case without substantial tightening of claims and baselines.
- **Veto Risk / Fatal Flaw Audit (`major`):** A strict reviewer can legitimately push to reject based on the misleading 'identical 2-pass cost' equivalence between single-token P(True) prefill and full autoregressive CoT generation (coupled with missing calibrated-P(True)/1-check/log-prob baselines and worse AURC than 1x white-box heads), alongside overclaimed negative generalizations from a single SFT-confounded pretraining family, an underpowered n=16 Grade 8 CoT verification slice, and 600-item rank-16 LoRA mitigations where RLCR already reaches .656 discordant AUROC (p=.07).

### Where Your Draft Beats Accepted Peers
- Clever controlled-exposure design pairing LittleLearner and Unfiltered checkpoints (0.6B-5B) with 7B four-stage OLMo-2 and Qwen2.5-1.5B replication cleanly disentangles pretraining knowledge limits from shared problem difficulty and post-training readout distortion (Table 2, Figure 1).
- Exact algebraic 2x2 anonymous verification decomposition proves that checkpoint rater bias accounts for 96.9%-122.2% of cross-model P(True) gaps across all scales, pure Base, 7B OLMo-2, and all post-mitigation checkpoints, while compute-matched split-half Agree@8 consistently individuates competence (.671-.879 AUROC, Table 3, Figure 3a).
- Unusually comprehensive mechanistic and active-intervention audit combining confound-residualized linear/GELU MLP probes, SFT-to-GRPO transfer (Figure 4a), five active mitigation paradigms (Table 5), and mid-layer causal refusal surgery (Figure 5b) proving R-Tuning shifts a steerable refusal axis absent in frozen GRPO.

### Highest-Leverage Gaps & Revision Priorities
1. Misleading compute-cost accounting and incomplete baselines for Trace+1-Check: equating a 1-token P(True) forward prefill with a full autoregressive CoT decode pass ('identical 2-pass cost') hides major decode latency/FLOP overhead, Table 4A omits Platt-calibrated P(True), 1-Check-only, and sequence log-probability baselines, and Trace+1-Check loses to 1x Boundary-Gated white-box heads on AURC for both LL-5B (.424 vs. .409) and Unf-5B (.323 vs. .294).
2. Overclaimed negative conclusions on active mitigations and CoT verification: Stage 9 tests only rank-16 LoRA on 600 disjoint math items yet RLCR (Mix) still lifts paired discordant AUROC from .412 to .656 (p=.07, n=135, Table 5), while Grade 8 CoT verification relies on n=16 items (exact 6.25% increments) with wide overlapping Wilson CIs at 5B (56% vs. 75%) and sub-chance Unfiltered performance (44%) at 1.3B (Table 3, Figure 3b).
3. Controlled pretraining-boundary findings depend on a single model family (LittleLearner/Unfiltered) and one Grade 8 standard (8.EE.C.7), where official multi-scale GRPO pairs differ in preceding SFT chat data and RL temperatures and Chatty SFT controls are single-sided (only LittleLearner), with 5B pure Base evaluated only on a small PILOT split.
4. Overstated off-domain repair claims: Late-25% merging on LL-5B drops Math accuracy by 5.0 pp and ScienceQA MCQ by 3.8 pp while leaving ECE at .296 and hijacking at 99.2% (Table 4B), OLMo-2 Late-25% still sacrifices 3.0 pp Math, and 1-scalar T* on near-chance GRPO ScienceQA trivially flattens predictions toward uniform chance.

### Blind Comparative Standing Notes
1. Top of the cohort as the only solid-accept paper with a substantial, well-replicated diagnostic contribution (controlled exposure pairs, exact 2x2 rater-bias decomposition, and causal surgery), even though its incremental remedies, 2-pass cost framing, and underpowered secondary slices prevent a standout score.
2. Top tier (#1) as the only manuscript with a substantial, rigorously validated core diagnostic contribution (controlled pretraining-exposure pairs, exact 2x2 rater-bias decomposition, probing, and active-mitigation audits), with its flaws localized to incremental remedies, misleading 2-pass cost framing, and underpowered sub-controls.
3. Clear cohort leader due to its substantial controlled pretraining-exposure diagnostic design, airtight 2x2 rater-bias decomposition across scales and families, and comprehensive mechanistic audit, even though secondary remedy overclaims and misleading 2-pass compute accounting prevent Best-Paper territory.

---

## Reference Pool & Protocol Receipt

| # | Prior-Year Accepted Peer | Tier | Blind Rank | Pages | Topic Sim | Source |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Optimizing Decomposition for Optimal Claim Verification | Main | `#10.0` | 20 | `0.090` | Official PDF |
| 2 | Knowledge Boundary of Large Language Models: A Survey | Main | `#4.0` | 27 | `0.094` | Official PDF |
| 3 | LegalReasoner: Step-wised Verification-Correction for Legal Judgment Reasoning | Main | `#7.3` | 17 | `0.067` | Official PDF |
| 4 | CER: Confidence Enhanced Reasoning in LLMs | Main | `#9.0` | 21 | `0.175` | Official PDF |
| 5 | Safe: Enhancing Mathematical Reasoning in Large Language Models via Retrospective Step-aware Formal Verification | Main | `#2.0` | 16 | `0.145` | Official PDF |
| 6 | MMBoundary: Advancing MLLM Knowledge Boundary Awareness through Reasoning Step Confidence Calibration | Main | `#3.7` | 18 | `0.152` | Official PDF |
| 7 | Length Controlled Generation for Black-box LLMs | Main | `#11.0` | 18 | `0.155` | Official PDF |
| 8 | Decoding by Contrasting Knowledge: Enhancing Large Language Model Confidence on Edited Facts | Main | `#6.3` | 11 | `0.139` | Official PDF |
| 9 | Controlled Low-Rank Adaptation with Subspace Regularization for Continued Training on Large Language Models | Main | `#4.3` | 17 | `0.079` | Official PDF |
| 10 | Improving the Calibration of Confidence Scores in Text Generation Using the Output Distribution’s Characteristics | Main | `#7.3` | 11 | `0.141` | Official PDF |

---

*Note: Reported $P(\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \tau^*$) while preserving the exact venue base rate $\mathbb{E}[P(\text{Accept})] = \pi_v$. Single-Shot Committee Lottery $P_{\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*
