# P-Accept Evaluation Report: Does Confidence Track Knowledge? Disentangling Generation, Verification, and Metacognition under Controlled Pretraining Exposure

> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K=10` `topic_matched` peers · `M=3` permutations · vision `ON` · bidirectional A/B+B/A pairwise `ON` · mean topic similarity `0.127` · Peer sources Official PDF 10

## Executive Verdict & Positioning

### Positioning: **Accept**  |  $P(\text{Accept}) = \mathbf{86.8\%}$ *(90% CI: [70.0%, 95.8%])*  |  Single-Shot Lottery $P_{\text{1-shot}} = \mathbf{67.8\%}$

```text
[ Reject ] ── [ Borderline Reject ] ── [ Borderline Accept ] ── [ ★ ACCEPT ★ ] ── [ Strong Accept ]
```

> **Takeaway:** Comfortably above the venue's typical acceptance bar and competitive against prior-year accepted papers. *(Probability clears a higher tier, capped at Accept because Stage A flagged a major flaw with a weak or no champion case.)*

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **86.8%** *(90% CI: 70.0%–95.8%)* | **4.04×** the ACL base rate (21.5%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **67.8%** *(90% CI: 53.8%–79.9%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Accept** (`+3.18` log-odds lift) | Cutoffs at ACL: Rej `<9.4%` · B-Rej `<23.6%` · B-Acc `<48.8%` · Acc `<68.2%` · Strong `≥68.2%` & Stage 2 `>50%` |
| **Target Venue** | **ACL** ($\pi_v = 21.5\%$) | Benchmarked against $K = 10$ prior-year accepted peers ($M = 3$ permutations) |
| **Offline Evaluator** | `host-subagent:subagent` | Host subagent isolated mode (fresh prompt-isolated subagents; no web search) |
| **Signal Breakdown** | Listwise `94.6%` · Direct Pairwise `56.3%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |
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

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `+4.246`
- **Cohort-Anchored Relative Score Z-Score:** `+1.69` (candidate `7.83` vs. ref mean `4.97`)
- **Permutation Stability ($\sigma_{perm}$):** `0.000`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)

- **Record vs. Stratified Accepted Anchors (`#2 / #5 / #8`):** **3 / 3 wins** (`100%`, mean dominance margin `+2.33` on $[-3, +3]$) · A/B+B/A swap-consistent `100%`

| Anchor Peer | Outcome | Margin | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `ACL2025_2025_acl-long_802_e68d63f8cd82` | **WIN** | `+2.0` | Paper_A wins clearly because its controlled experimental design, exact algebraic/statistical decompositions, and mechanistic depth-dissection deliver genuinely original, well-triangulated scientific insights despite localized pairing and remedy caveats. In contrast, Paper_B offers an incremental GPT-4o-distilled RL adaptation of SaySelf marred by a sign inconsistency in its core uncertainty equation, paradoxical ECE figures far worse than trivial constant confidence, and ablations that contradict its central self-correction thesis. |
| `ACL2025_2025_acl-long_361_b0ab13bd0b95` | **WIN** | `+2.0` | Paper_A is clearly more accept-worthy because it delivers broadly generalizable, mechanistically coherent scientific insights backed by disciplined statistical controls, algebraic decompositions, and transparent scoping of confounds. In contrast, Paper_B's incremental domain adaptation of process verification and retrieval-augmented refinement is undermined by severe experimental validity threats—including judgment-conditioned input augmentation, stark supervision/tool/compute asymmetry against baselines, training-set verifier evaluation, and multiple quantitative reporting discrepancies. |
| `ACL2025_2025_acl-long_390_b955dbd5169e` | **WIN** | `+3.0` | Paper_A sits a clear tier above Paper_B in scientific significance, originality, and empirical rigor, resolving core confounds in LLM metacognition through controlled pretraining pairs, exact algebraic rater decomposition, fold-safe residualized probing, and causal layer-wise merging while transparently scoping its limitations. By contrast, Paper_B repackages confidence-weighted self-consistency over extracted answer tokens with unnormalized probability biases, unfair length-collapsing baselines, missing significance tests on small filtered subsets, factual errors (calling OLMo 2 7B an MoE model), and table-to-text numerical contradictions. |

---

## Peer-Comparative Diagnostics & Actionable Revisions

- **Champion Defense (`weak`):** Although the diagnostic statistical apparatus (2x2 rater decomposition, compute-matched discordant Split-IV, same-backbone GRPO readout-flip control, and layer-wise merging dissection) is thorough and well-crafted, no senior PC member would actively champion an empirical audit built on a single off-the-shelf model family whose primary matched pairs are recipe-confounded, whose pure-Base control breaks under Avg@K, and whose proposed remedies are derivative and empirically ineffective over simple baselines. Tidy execution and honest caveats make this a borderline diagnostic paper rather than a compelling accept or champion case.
- **Veto Risk / Fatal Flaw Audit (`major`):** The core controlled-pretraining audit is confounded by mismatched SFT scopes and RL temperatures in the primary multi-scale GRPO pairs while the sole pure-Base math control (5B) quietly switches from Avg@K to greedy accuracy in Table 2 to mask a near-zero (+0.3%) Avg@8 competence DiD. Compounding this, the headline 'mechanistic training-free remedy' (DUALGATE) is actually a supervised probe requiring boundary labels that underperforms a plain linear probe (Distill) on the boundary-restricted LITTLELEARNER-5B model and degrades AGREEMENT@16 selective risk.

### Where Your Draft Beats Accepted Peers
- Exact 2x2 algebraic rater-candidate decomposition (Eq. 3, Table 4) decisively isolates checkpoint rater bias as 96.9%–100.6% of cross-model P(True) log-odds gaps on both all and discordant items across all three scales, with TF/FT order-swap checks (rho=0.848–0.951).
- Compute-matched discordant-item evaluation (Table 3, Fig. 3a) cleanly demonstrates that behavioral dispersion (AGREEMENT@8, Neg-Ent@8) strongly outperforms Mean-P(True)@8 under identical K/2=8 rollouts across 0.6B/1.3B/5B, backed by within-standard permutation tests and attenuation-corrected Split-IV slopes (+0.326 to +0.391).
- Same-backbone three-way control on 5B LITTLELEARNER (Base, CHATTY SFT, GRPO; Fig. 4a) convincingly prevents a false scale-emergence claim by proving that 5B PREFILLPCT downward alignment is a GRPO readout rotation, while 5B CoT-Verify (Fig. 4b) cleanly separates compute-bound UNFILTERED from knowledge-bound LITTLELEARNER.
- Causal depth-graded weight merging between 5B GRPO and CHATTY SFT (Table 7B, Fig. 5b) cleanly dissociates late-layer logit sharpening (late25/gradual recovers 73%–78% of ScienceQA ECE gap with 99.2% hijack intact) from distributed early/mid-layer verbal hijacking (uniform rollback cuts hijack to 1.7%–11.7% at severe math cost).

### Highest-Leverage Gaps & Revision Priorities
1. Confounded primary GRPO pairs and broken 5B Pure Base Avg@K control: primary MAIN-512 LITTLELEARNER vs. UNFILTERED GRPO pairs differ in preceding SFT chat scope and RL temperature, while the only non-floor pure-Base math control (5B Pure Base, Table 2) switches ∆∆p from Avg@K to greedy accuracy (+.175), concealing that its Avg@8 competence DiD is essentially zero (+0.3%: +8.6% inside K–5 vs. +8.9% Beyond) and that pure-Base ScienceQA has no 5B competence chasm (44.8% vs. 46.2%) with a 0.6B/1.3B verification reversal.
2. Oversold, non-training-free, and empirically underperforming remedies: DUALGATE requires supervised target-benchmark rollouts, fp32 hidden states, and privileged boundary labels yet loses to vanilla single-head Distill on LITTLELEARNER-5B (Table 7A: AUROC .780 vs. .795, AURC .409 vs. .406), degrades AGREEMENT@16 AURC on both 5B models without comparing calibrated AGREEMENT@16, and exhibits lower Beyond 1-pass AUROC on full-corpus UNFILTERED-5B (.514) than LITTLELEARNER-5B (.608); meanwhile 1-scalar T* (Guo et al., 2017) merely flattens near-chance GRPO ScienceQA logits (37.7%–41.1% Acc) toward uniform chance.
3. Overclaimed 'null-orthogonal geometry' proof: Table 5 shows LITTLELEARNER-5B residualized correctness collapses to pure chance (AUROC .512 [.46, .56]), making cos_resid=+.007 vacuous noise, while the stronger UNFILTERED probes sit near the permutation null boundary (|.055–.057| vs. .068–.080 at n=512), and the gap between positive pre-generation residualized transfer (Fig. 4c) and collapsed post-generation correctness (Table 5) remains mechanistically unresolved.
4. Narrow generalization scope and elicitation confounds: all controlled pretraining evidence rests on a single model family (LITTLELEARNER/UNFILTERED) and a narrow curriculum split where Grade 8 is a single linear-equation standard; single-pass gold>neg verification fails for both families at 1.3B/5B (Table 4) while CoT-Verify is limited to a small 5B subset; and external QWEN2.5-1.5B-Instruct achieves strong verbal AUROC (.748, G8 .789) despite PREFILLPCT failure (.303–.400), implicating PREFILLPCT prompt brittleness.

### Blind Comparative Standing Notes
1. Leads this cohort with four statistically rigorous, intact mechanistic discoveries (2x2 rater-bias decomposition, compute-matched discordant Split-IV, same-backbone GRPO readout-flip control, and causal depth-graded merging), though recipe-confounded GRPO pairs, a broken 5B Pure Base Avg@K control, and an underperforming DUALGATE remedy cap it below standout territory.
2. Top tier because it delivers four genuinely intact, mathematically sound diagnostic and causal findings—exact 2x2 rater-bias decomposition, compute-matched discordant Split-IV individuation, same-backbone GRPO readout-rotation control, and causal depth-graded weight merging—despite recipe-confounded GRPO pairs, a 5B Base greedy-metric switch, and an ineffective DUALGATE remedy.
3. Top of the cohort because it pairs moderate diagnostic novelty with multiple mathematically exact, causally controlled empirical proofs (2x2 rater-bias decomposition, compute-matched discordant Split-IV, same-backbone GRPO readout-flip control, and depth-graded merging) that survive audit despite confounded GRPO pairs, a Table 2 greedy switch, and a failed DUALGATE remedy.

---

## Reference Pool & Protocol Receipt

| # | Prior-Year Accepted Peer | Tier | Blind Rank | Pages | Topic Sim | Source |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Optimizing Decomposition for Optimal Claim Verification | Main | `#10.0` | 20 | `0.089` | Official PDF |
| 2 | Knowledge Boundary of Large Language Models: A Survey | Main | `#4.7` | 27 | `0.161` | Official PDF |
| 3 | LegalReasoner: Step-wised Verification-Correction for Legal Judgment Reasoning | Main | `#7.3` | 17 | `0.060` | Official PDF |
| 4 | CER: Confidence Enhanced Reasoning in LLMs | Main | `#9.0` | 21 | `0.156` | Official PDF |
| 5 | Safe: Enhancing Mathematical Reasoning in Large Language Models via Retrospective Step-aware Formal Verification | Main | `#2.0` | 16 | `0.133` | Official PDF |
| 6 | MMBoundary: Advancing MLLM Knowledge Boundary Awareness through Reasoning Step Confidence Calibration | Main | `#3.3` | 18 | `0.189` | Official PDF |
| 7 | Length Controlled Generation for Black-box LLMs | Main | `#11.0` | 18 | `0.096` | Official PDF |
| 8 | Decoding by Contrasting Knowledge: Enhancing Large Language Model Confidence on Edited Facts | Main | `#6.7` | 11 | `0.139` | Official PDF |
| 9 | Controlled Low-Rank Adaptation with Subspace Regularization for Continued Training on Large Language Models | Main | `#4.0` | 17 | `0.098` | Official PDF |
| 10 | Improving the Calibration of Confidence Scores in Text Generation Using the Output Distribution’s Characteristics | Main | `#7.0` | 11 | `0.153` | Official PDF |

---

*Note: Reported $P(\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \tau^*$) while preserving the exact venue base rate $\mathbb{E}[P(\text{Accept})] = \pi_v$. Single-Shot Committee Lottery $P_{\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*
