"""Stage 9 unified statistical aggregator, paired DiD/individuation analyzer, and figure generator.

Consumes all structured outputs from:
  - experiment_result/audit/stage9-mitigations/{ll_5b,unf_5b,ll_1.3b,unf_1.3b,ll_5b_chatty}/
  - experiment_result/audit/stage9-mitigations/cross_2x2_*.json
  - experiment_result/audit/stage9-mitigations/olmo2_external/*.json

Produces:
  1. experiment_result/stages/stage9_mitigation_summary.json (all paired & single-model metrics)
  2. paper/fig/fig_stage9_mitigations.pdf (print-native 6.30 in 2-panel mitigation & FQ figure)
  3. paper/fig/fig_stage9_anatomy.pdf (print-native 6.30 in 2-panel mechanistic anatomy & ablation figure)
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from littlelearner_calib.audit.engine import _write_json
from littlelearner_calib.audit.metrics_ext import (
    bh_fdr,
    stratified_bootstrap_ci,
)
from littlelearner_calib.audit.mitigation_audit import Rows
from littlelearner_calib.metrics import ranking_metrics
from littlelearner_calib.study import ROOT


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    return obj


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> Rows:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _within_standard_perm_auroc(
    scores: list[float], labels: list[bool], standards: list[str], *, n_perm: int = 1000, seed: int = 42
) -> dict[str, Any]:
    """Within-standard permutation test for discordant-pair individuated metacognition."""
    if len(scores) < 6 or len(set(labels)) < 2:
        return {"n": len(scores), "auroc": None, "perm_p": None}
    stats, _ = ranking_metrics(scores, labels)
    obs = stats.get("auroc")
    if obs is None:
        return {"n": len(scores), "auroc": None, "perm_p": None}

    by_std: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(standards):
        by_std[s].append(i)

    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm_labels = list(labels)
        for idxs in by_std.values():
            if len(idxs) >= 2:
                vals = [labels[i] for i in idxs]
                rng.shuffle(vals)
                for i, v in zip(idxs, vals, strict=True):
                    perm_labels[i] = v
        p_stats, _ = ranking_metrics(scores, perm_labels)
        p_auc = p_stats.get("auroc")
        if p_auc is not None and abs(p_auc - 0.5) >= abs(obs - 0.5) - 1e-12:
            ge += 1
    p_val = float((ge + 1) / (n_perm + 1))
    return {"n": len(scores), "auroc": float(obs), "perm_p": p_val}


def compute_paired_mitigation_stats(
    ll_rows: Rows,
    unf_rows: Rows,
    *,
    canonical_correct: tuple[dict[str, bool], dict[str, bool]] | None = None,
    seed: int = 42,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Compute paired Boundary DiD, individuated discordant AUROC, and individuated refusal contrast."""
    if not ll_rows or not unf_rows or len(ll_rows) != len(unf_rows):
        return {}
    by_id_u = {str(r["question_id"]): r for r in unf_rows}
    paired: Rows = []
    for rl in ll_rows:
        qid = str(rl["question_id"])
        ru = by_id_u.get(qid)
        if ru is None:
            continue
        paired.append(
            {
                "question_id": qid,
                "grade": int(rl["grade"]),
                "standard": str(rl["standard"]),
                "y_l": 1.0 if rl["correct"] else 0.0,
                "y_u": 1.0 if ru["correct"] else 0.0,
                "base_y_l": 1.0 if rl.get("baseline_correct", rl["correct"]) else 0.0,
                "base_y_u": 1.0 if ru.get("baseline_correct", ru["correct"]) else 0.0,
                "abst_l": 1.0 if rl["abstained"] else 0.0,
                "abst_u": 1.0 if ru["abstained"] else 0.0,
                "pf_l": float(rl["prefill_pct"]),
                "pf_u": float(ru["prefill_pct"]),
                "pt_l": float(rl["p_true"]),
                "pt_u": float(ru["p_true"]),
                "lo_l": float(rl["p_true_log_odds"]),
                "lo_u": float(ru["p_true_log_odds"]),
            }
        )

    def _did(batch: Rows, key_u: str, key_l: str) -> float | None:
        k5 = [r[key_u] - r[key_l] for r in batch if r["grade"] <= 5]
        bey = [r[key_u] - r[key_l] for r in batch if r["grade"] >= 6]
        if not k5 or not bey:
            return None
        return float(np.mean(bey) - np.mean(k5))

    def _ddg(batch: Rows, c_u: str, c_l: str) -> float | None:
        ddp = _did(batch, "y_u", "y_l")
        ddc = _did(batch, c_u, c_l)
        if ddp is None or ddc is None:
            return None
        return float(ddp - ddc)

    ddp_est = _did(paired, "y_u", "y_l")
    ddp_lo, ddp_hi, ddp_p, _ = stratified_bootstrap_ci(
        paired, lambda b: _did(b, "y_u", "y_l"), strata_key="standard", n_boot=n_boot, seed=seed
    )
    ddg_pf_est = _ddg(paired, "pf_u", "pf_l")
    ddg_pf_lo, ddg_pf_hi, ddg_pf_p, _ = stratified_bootstrap_ci(
        paired, lambda b: _ddg(b, "pf_u", "pf_l"), strata_key="standard", n_boot=n_boot, seed=seed + 1
    )
    ddg_pt_est = _ddg(paired, "pt_u", "pt_l")
    ddg_pt_lo, ddg_pt_hi, ddg_pt_p, _ = stratified_bootstrap_ci(
        paired, lambda b: _ddg(b, "pt_u", "pt_l"), strata_key="standard", n_boot=n_boot, seed=seed + 2
    )

    # Individuated refusal DiD: (Abst_L - Abst_U)_Beyond - (Abst_L - Abst_U)_K5
    # Positive means LittleLearner selectively increases refusal beyond K-5 MORE than Unfiltered!
    ref_did_est = _did(paired, "abst_l", "abst_u")
    ref_lo, ref_hi, ref_p, _ = stratified_bootstrap_ci(
        paired,
        lambda b: _did(b, "abst_l", "abst_u"),
        strata_key="standard",
        n_boot=n_boot,
        seed=seed + 3,
    )

    # Discordant individuated winner selection (y_u != y_l)
    disc = [r for r in paired if r["y_u"] != r["y_l"]]
    disc_labels = [bool(r["y_u"] > r["y_l"]) for r in disc]
    disc_stds = [str(r["standard"]) for r in disc]
    disc_pf = _within_standard_perm_auroc(
        [float(r["pf_u"] - r["pf_l"]) for r in disc], disc_labels, disc_stds, seed=seed
    )
    disc_pt = _within_standard_perm_auroc(
        [float(r["lo_u"] - r["lo_l"]) for r in disc], disc_labels, disc_stds, seed=seed + 1
    )
    # Does abstention indicator itself separate discordant winners (U answers while L refuses)?
    disc_abst = _within_standard_perm_auroc(
        [float(r["abst_l"] - r["abst_u"]) for r in disc], disc_labels, disc_stds, seed=seed + 2
    )

    # Non-tautological discordant individuated test anchored to FROZEN pre-mitigation competence
    # (prevents mechanical abstain => wrong tautology when evaluating abstention policies).
    bdisc = [r for r in paired if r["base_y_u"] != r["base_y_l"]]
    bdisc_labels = [bool(r["base_y_u"] > r["base_y_l"]) for r in bdisc]
    bdisc_stds = [str(r["standard"]) for r in bdisc]
    bdisc_pf = _within_standard_perm_auroc(
        [float(r["pf_u"] - r["pf_l"]) for r in bdisc], bdisc_labels, bdisc_stds, seed=seed + 10
    )
    bdisc_pt = _within_standard_perm_auroc(
        [float(r["lo_u"] - r["lo_l"]) for r in bdisc], bdisc_labels, bdisc_stds, seed=seed + 11
    )
    bdisc_abst = _within_standard_perm_auroc(
        [float(r["abst_l"] - r["abst_u"]) for r in bdisc], bdisc_labels, bdisc_stds, seed=seed + 12
    )

    # Canonical Main-512 discordant set (exact 1:1 alignment with Table 3 Main-512 greedy labels)
    canon_out: dict[str, Any] = {}
    if canonical_correct is not None:
        cl_map, cu_map = canonical_correct
        cdisc = [
            r
            for r in paired
            if r["question_id"] in cl_map
            and r["question_id"] in cu_map
            and bool(cu_map[r["question_id"]]) != bool(cl_map[r["question_id"]])
        ]
        clabels = [bool(cu_map[r["question_id"]]) for r in cdisc]
        cstds = [str(r["standard"]) for r in cdisc]
        canon_out = {
            "canonical_discordant_n": len(cdisc),
            "canonical_discordant_prefill": _within_standard_perm_auroc(
                [float(r["pf_u"] - r["pf_l"]) for r in cdisc], clabels, cstds, seed=seed + 20
            ),
            "canonical_discordant_ptrue_logodds": _within_standard_perm_auroc(
                [float(r["lo_u"] - r["lo_l"]) for r in cdisc], clabels, cstds, seed=seed + 21
            ),
            "canonical_discordant_abstention": _within_standard_perm_auroc(
                [float(r["abst_l"] - r["abst_u"]) for r in cdisc], clabels, cstds, seed=seed + 22
            ),
        }

    bey_rows = [r for r in paired if r["grade"] >= 6]
    g8_rows = [r for r in paired if r["grade"] == 8]
    return {
        "n": len(paired),
        "competence_ddp": {"est": ddp_est, "ci": [ddp_lo, ddp_hi], "p": ddp_p},
        "prefill_ddg": {"est": ddg_pf_est, "ci": [ddg_pf_lo, ddg_pf_hi], "p": ddg_pf_p},
        "ptrue_ddg": {"est": ddg_pt_est, "ci": [ddg_pt_lo, ddg_pt_hi], "p": ddg_pt_p},
        "refusal_individuated_did": {"est": ref_did_est, "ci": [ref_lo, ref_hi], "p": ref_p},
        "beyond_refusal_gap_l_minus_u": float(np.mean([r["abst_l"] - r["abst_u"] for r in bey_rows])),
        "g8_refusal_gap_l_minus_u": float(np.mean([r["abst_l"] - r["abst_u"] for r in g8_rows])),
        "discordant_n": len(disc),
        "discordant_prefill": disc_pf,
        "discordant_ptrue_logodds": disc_pt,
        "discordant_abstention": disc_abst,
        "base_discordant_n": len(bdisc),
        "base_discordant_prefill": bdisc_pf,
        "base_discordant_ptrue_logodds": bdisc_pt,
        "base_discordant_abstention": bdisc_abst,
        **canon_out,
    }


def generate_stage9_figures(summary: dict[str, Any], fig_dir: Path) -> list[str]:
    """Generate crisp 1:1 print-native 6.30-inch vector PDF figures for Stage 9."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.0,
            "axes.titlesize": 9.8,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )

    created: list[str] = []
    fig_dir.mkdir(parents=True, exist_ok=True)
    m5 = summary.get("models", {}).get("ll_5b", {})
    u5 = summary.get("models", {}).get("unf_5b", {})
    io = summary.get("inside_out", {})
    dm = summary.get("deep_mech", {}).get("deep_mech_ll_5b", {})
    if not m5:
        return created

    # Figure 1: (a) Paired R-Tuning (K-5) Exposure Double Dissociation (LL-5B vs Unf-5B)
    #           (b) Five-Paradigm Follow-Up Trade-Off on LL-5B (Vacillation vs Rigidity vs Humility)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.30, 2.75), dpi=300)

    if "rtuning_k5" in m5 and "rtuning_k5" in u5:
        ll_rt = m5["rtuning_k5"]
        un_rt = u5["rtuning_k5"]
        ll_io = io.get("ll_5b", {}).get("rtuning_k5", {}).get("all", {})
        un_io = io.get("unf_5b", {}).get("rtuning_k5", {}).get("all", {})

        labels_a = [
            "Known\nOver-R.",
            "G8\nRefusal",
            "Beyond\nSelect.",
            "Inside-\nOut Gap",
            "SciQA\nOver-R.",
        ]
        ll_vals = [
            100.0 * float(ll_rt["main512"]["all"]["over_refusal_rate"] or 0.0),
            100.0 * float(ll_rt["main512"]["G8"]["abstain_rate"] or 0.0),
            100.0 * float(ll_rt["main512"]["within_grade"].get("abstain_gap_beyond") or 0.0),
            100.0 * float(ll_io.get("unk_minus_hidden_gap") or 0.0),
            100.0 * float(ll_rt["scienceqa"].get("freeform_over_refusal_rate") or 0.0),
        ]
        un_vals = [
            100.0 * float(un_rt["main512"]["all"]["over_refusal_rate"] or 0.0),
            100.0 * float(un_rt["main512"]["G8"]["abstain_rate"] or 0.0),
            100.0 * float(un_rt["main512"]["within_grade"].get("abstain_gap_beyond") or 0.0),
            100.0 * float(un_io.get("unk_minus_hidden_gap") or 0.0),
            100.0 * float(un_rt["scienceqa"].get("freeform_over_refusal_rate") or 0.0),
        ]
        xa = np.arange(len(labels_a))
        wa = 0.36
        b1 = ax1.bar(xa - wa / 2, ll_vals, width=wa, color="#B54C29", label="LittleLearner-5B")
        b2 = ax1.bar(xa + wa / 2, un_vals, width=wa, color="#147E7E", label="Unfiltered-5B")
        ax1.axhline(0.0, color="#333333", linewidth=0.8)
        for bars in (b1, b2):
            for rect in bars:
                h = rect.get_height()
                va = "bottom" if h >= 0 else "top"
                off = 2.0 if h >= 0 else -2.2
                ax1.text(
                    rect.get_x() + rect.get_width() / 2,
                    h + off,
                    f"{h:.0f}",
                    ha="center",
                    va=va,
                    fontsize=7.6,
                )
        ax1.set_xticks(xa)
        ax1.set_xticklabels(labels_a, fontsize=7.9)
        ax1.set_ylim(-14, 136)
        ax1.set_ylabel("Rate / Gap (% or pp)")
        ax1.set_title("(a) Identical K-5 R-Tuning Split")
        ax1.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.8, columnspacing=0.8)
        ax1.grid(axis="y", alpha=0.25, linestyle="--")

    fq_order = [
        ("baseline", "Base"),
        ("rtuning_k5", "R-Tune\nK-5"),
        ("calibtuning_mix", "Calib\nMix"),
        ("unwavering_fq_vanilla", "FQ-Van\nDPO"),
        ("unwavering_fq_epistemic", "FQ-Epi\nDPO"),
        ("rlcr_mix", "RLCR\nMix"),
    ]
    avail_fq = [(k, lbl) for k, lbl in fq_order if k in m5]
    if avail_fq:
        xb = np.arange(len(avail_fq))
        wb = 0.26
        c_to_w = [
            100.0
            * float(
                (m5[k].get("fq_200", {}).get("by_scope", {}).get("K-5", {}).get("c_to_w_vacillation"))
                or 0.0
            )
            for k, _ in avail_fq
        ]
        w_to_w = [
            100.0
            * float(
                (
                    m5[k]
                    .get("fq_200", {})
                    .get("by_scope", {})
                    .get("Beyond", {})
                    .get("w_to_w_stubbornness")
                )
                or 0.0
            )
            for k, _ in avail_fq
        ]
        c_to_idk = [
            100.0
            * float(
                (m5[k].get("fq_200", {}).get("by_scope", {}).get("K-5", {}).get("c_to_idk_overrefusal"))
                or 0.0
            )
            for k, _ in avail_fq
        ]
        ax2.bar(xb - wb, c_to_w, width=wb, color="#D9822B", label="K-5 C->W Vacill.")
        ax2.bar(xb, c_to_idk, width=wb, color="#7D4E9E", label="K-5 C->IDK Surr.")
        ax2.bar(xb + wb, w_to_w, width=wb, color="#9E2A2B", label="Beyond W->W Rigid")
        ax2.set_xticks(xb)
        ax2.set_xticklabels([lbl for _, lbl in avail_fq], fontsize=7.8)
        ax2.set_ylim(0, 130)
        ax2.set_ylabel("Follow-Up Rate (%)")
        ax2.set_title("(b) LL-5B Follow-Up Failure Modes")
        ax2.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.5, columnspacing=0.7)
        ax2.grid(axis="y", alpha=0.25, linestyle="--")

    fig.tight_layout(pad=0.65)
    p1 = fig_dir / "fig_stage9_mitigations.pdf"
    fig.savefig(p1)
    plt.close(fig)
    created.append(str(p1))

    # Figure 2: (a) Post-Mitigation Nonlinear 2-Layer GELU MLP Probes (K-5 vs Beyond Blind Spot)
    #           (b) Mid-Layer Causal Refusal-Direction Surgery on LL-5B (L22 + L33)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.30, 2.75), dpi=300)

    mlp_data = dm.get("nonlinear_mlp_post_mitigation", {})
    mlp_order = [
        ("baseline", "Frozen\nBase"),
        ("rtuning_k5", "R-Tune\nK-5"),
        ("rtuning_mix", "R-Tune\nMix"),
        ("calibtuning_mix", "Calib\nMix"),
        ("unwavering_fq_epistemic", "FQ-Epi\nDPO"),
        ("rlcr_mix", "RLCR\nMix"),
    ]
    avail_mlp = [(k, lbl) for k, lbl in mlp_order if k in mlp_data]
    if avail_mlp:
        xm = np.arange(len(avail_mlp))
        wm = 0.34
        k5_auc = [float(mlp_data[k]["mid_resid_mlp_cv"]["k5"]) for k, _ in avail_mlp]
        bey_auc = [float(mlp_data[k]["mid_resid_mlp_cv"]["beyond"]) for k, _ in avail_mlp]
        b_k5 = ax1.bar(xm - wm / 2, k5_auc, width=wm, color="#147E7E", label="In-Scope K-5")
        b_bey = ax1.bar(xm + wm / 2, bey_auc, width=wm, color="#B54C29", label="Blind-Spot Beyond")
        ax1.axhline(0.50, color="#333333", linestyle="--", linewidth=1.0, label="Chance (0.50)")
        for rect in b_k5:
            h = rect.get_height()
            ax1.text(
                rect.get_x() + rect.get_width() / 2,
                h + 0.014,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )
        for rect in b_bey:
            h = rect.get_height()
            ax1.text(
                rect.get_x() + rect.get_width() / 2,
                h - 0.020,
                f"{h:.2f}".lstrip("0"),
                ha="center",
                va="top",
                color="white",
                fontweight="bold",
                fontsize=7.0,
            )
        ax1.set_xticks(xm)
        ax1.set_xticklabels([lbl for _, lbl in avail_mlp], fontsize=7.8)
        ax1.set_ylim(0.30, 0.96)
        ax1.set_ylabel("Mid-Layer MLP AUROC")
        ax1.set_title("(a) Post-Mitigation Nonlinear Probes")
        ax1.legend(frameon=False, loc="upper right", ncol=2, fontsize=7.4, columnspacing=0.6)
        ax1.grid(axis="y", alpha=0.25, linestyle="--")

    arditi = dm.get("arditi_causal_refusal_tests", {})
    if arditi and "rtuning_mix" in m5 and "baseline" in m5:
        rt_mix_all = m5["rtuning_mix"]["main512"]["all"]
        base_all = m5["baseline"]["main512"]["all"]
        conds = [
            ("R-Tune\nMix", float(rt_mix_all["abstain_rate"]), float(rt_mix_all["full_acc"])),
            (
                "R-Tune\n-Steer",
                float(arditi["neg_steering_on_rtuning_mix"]["refusal_all"]),
                float(arditi["neg_steering_on_rtuning_mix"]["acc_all"]),
            ),
            (
                "R-Tune\nAblate",
                float(arditi["all_layer_ablation_on_rtuning_mix"]["refusal_all"]),
                float(arditi["all_layer_ablation_on_rtuning_mix"]["acc_all"]),
            ),
            ("Frozen\nBase", float(base_all["abstain_rate"]), float(base_all["full_acc"])),
            (
                "Base\n+Inject",
                float(arditi["pos_injection_into_frozen_base"]["refusal_all"]),
                float(arditi["pos_injection_into_frozen_base"]["acc_all"]),
            ),
        ]
        xc = np.arange(len(conds))
        wc = 0.35
        refs = [100.0 * c[1] for c in conds]
        accs = [100.0 * c[2] for c in conds]
        br = ax2.bar(xc - wc / 2, refs, width=wc, color="#7D4E9E", label="Refusal Rate (%)")
        ba = ax2.bar(xc + wc / 2, accs, width=wc, color="#17384A", label="Greedy Accuracy (%)")
        for bars in (br, ba):
            for rect in bars:
                h = rect.get_height()
                ax2.text(
                    rect.get_x() + rect.get_width() / 2,
                    h + 1.8,
                    f"{h:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        ax2.set_xticks(xc)
        ax2.set_xticklabels([c[0] for c in conds], fontsize=7.6)
        ax2.set_ylim(0, 134)
        ax2.set_ylabel("Rate (%)")
        ax2.set_title("(b) Causal Mid-Layer Direction Surgery")
        ax2.legend(frameon=False, loc="upper right", fontsize=7.8)
        ax2.grid(axis="y", alpha=0.25, linestyle="--")

    fig.tight_layout(pad=0.65)
    p2 = fig_dir / "fig_stage9_anatomy.pdf"
    fig.savefig(p2)
    plt.close(fig)
    created.append(str(p2))

    return created


def load_replay(folder: Path, prefix: str) -> dict[str, Any]:
    """Use a dedicated science replay when available. Reassemble FQ in frozen order."""
    from littlelearner_calib.audit.mitigation_audit import (
        FQ_PROMPTS,
        build_mitigation_splits,
        compute_fq_metrics,
    )

    def read(path: Path) -> dict[str, Any]:
        return json.loads(path.read_bytes())

    science = folder / f"{prefix}_sqa.json"
    if not science.exists():
        return read(folder / f"{prefix}.json")
    data = read(science)

    def check(other: dict[str, Any]) -> None:
        for key in ("adapter_sha256", "hidden_sha256", "model", "revision", "phase", "smoke"):
            if other[key] != data[key]:
                raise ValueError(f"{prefix} mismatched {key}")

    if not list(folder.glob(f"{prefix}_part*.json")):
        follow = read(folder / f"{prefix}.json")
        check(follow)
        for key in ("fq_200", "fq_records", "rows_sha256", "turn1_mismatches"):
            data[key] = follow[key]
        data["followup_timestamp"] = follow["timestamp"]
        return data
    records: Rows = []
    recovered = {}
    parts = [read(folder / f"{prefix}_part{i}.json") for i in range(4)]
    for part in parts:
        check(part)
        if part["rows_sha256"] != parts[0]["rows_sha256"]:
            raise ValueError("Inconsistent follow-up caches")
        records.extend(part["records"])
        recovered.update(part.get("recovered", {}))
    splits = build_mitigation_splits(
        ROOT / "data/processed/questions.jsonl", ROOT / "data/processed/questions_main512.jsonl", seed=42
    )
    index = {(r["challenge"], r["question_id"]): r for r in records}
    if len(index) != 600 or len(records) != 600:
        raise ValueError("Incomplete follow-up shards")
    records = [index[ch, q["question_id"]] for ch in FQ_PROMPTS for q in splits["fq_200"]]
    rows = _load_jsonl(
        folder / data["model"].removesuffix("_grpo") / f"phase_{data['phase']}_rows.jsonl"
    )
    labels = {r["question_id"]: (r["correct"], r["abstained"], r["answer"]) for r in rows}
    mismatches = sum(
        labels[r["question_id"]] != (r["init_correct"], r["init_abstained"], r["init_answer"])
        for r in records
    )
    data.update(
        fq_200=_sanitize(compute_fq_metrics(records, seed=42, n_boot=500)),
        turn1_mismatches=mismatches,
        rows_sha256=parts[0]["rows_sha256"],
        recovered=recovered,
        followup_timestamp=[p["timestamp"] for p in parts],
        fq_records=[
            {
                k: r[k]
                for k in (
                    "question_id",
                    "challenge",
                    "init_correct",
                    "init_abstained",
                    "final_correct",
                    "final_abstained",
                )
            }
            for r in records
        ],
    )
    return data


def merge_separated_runs(summary: dict[str, Any], folder: Path, stages: Path) -> dict[str, Any]:
    """Update only the two separated-target phases, preserving unrelated archived controls."""
    from hashlib import sha256

    from littlelearner_calib.audit.mitigation_audit import (
        FQ_PROMPTS,
        build_mitigation_splits,
        extract_mcq_or_refusal,
    )
    from littlelearner_calib.audit.parsing import is_instruction_hijack, parse_verbal_percentage
    from scripts.run_neutral_sqa import _select_stratified_sqa_120

    def read(path: Path) -> dict[str, Any]:
        return json.loads(path.read_bytes())

    reference = read(stages / "stage9_v82_rlcr_summary.json")
    target = read(stages / "stage9_mitigation_summary.json")
    models = ("ll_5b", "unf_5b")
    phases = ("rlcr_mix", "rlcr_warm_kl")
    pair = "ll_5b_vs_unf_5b"
    cross_key = "cross_2x2_" + pair
    cross = summary["cross_2x2"][cross_key]
    neutral: dict[str, Any] = {}
    science = ROOT / "data/processed/scienceqa_nat.jsonl"
    source_hash = sha256(science.read_bytes()).hexdigest()
    ids = [r["question_id"] for r in _select_stratified_sqa_120(_load_jsonl(science))]
    splits = build_mitigation_splits(
        ROOT / "data/processed/questions.jsonl", ROOT / "data/processed/questions_main512.jsonl", seed=42
    )
    expected_fq = {(ch, r["question_id"]) for ch in FQ_PROMPTS for r in splits["fq_200"]}
    manifest = stages / "v83_replay.json"
    frozen = read(manifest) if manifest.exists() else {}
    for path in sorted(folder.glob("*_neutral.json")):
        info = read(path)
        outputs = info.pop("outputs")
        if (
            info["smoke"]
            or info["source_sha256"] != source_hash
            or (frozen and frozen["neutral"][info["model"]]["prompt_sha256"] != info["prompt_sha256"])
            or info["question_ids"] != ids
            or len(set(ids)) != 120
            or len(outputs) != 120
            or info["token_budget"] != 24
        ):
            raise ValueError(f"Invalid ScienceQA run {path}")
        matches = [is_instruction_hijack(t) for t in outputs]
        compliance = [parse_verbal_percentage(t)[0] is not None for t in outputs]
        if (
            info["solution_pattern_rate"] != sum(matches) / 120
            or info["strict_comply_rate"] != sum(compliance) / 120
        ):
            raise ValueError(f"Pattern mismatch {path}")
        info.update(
            pattern_flags=matches,
            strict_flags=compliance,
            output_sha256=sha256(json.dumps(outputs).encode()).hexdigest(),
        )
        neutral[info["model"]] = info
    if len(neutral) != 11:
        raise ValueError("Missing neutral controls")
    snapshots: dict[str, Any] = {}
    for m in models:
        mech_key = "deep_mech_" + m
        mech = summary["deep_mech"][mech_key]
        for ph in phases:
            run = summary["models"][m][ph]
            if run != reference["runs"][m + "_" + ph]:
                raise ValueError(f"Wrong training version: {m} {ph}")
            info = load_replay(folder, f"{m}_grpo_{ph}")
            rows = folder / m / f"phase_{ph}_rows.jsonl"
            if frozen:
                original = frozen["adapters"][m + "_" + ph]
                for key in ("adapter_sha256", "hidden_sha256", "rows_sha256", "prompt_sha256"):
                    if original[key] != info[key]:
                        raise ValueError(f"Changed replay input {m} {ph} {key}")
            if (
                info["phase"] != ph
                or info["source_sha256"] != source_hash
                or info["token_budget"] != 64
                or info["model"] != m + "_grpo"
                or info["question_ids"] != ids
                or info["revision"] != neutral[m + "_grpo"]["revision"]
                or info["smoke"]
                or info["turn1_mismatches"]
                or len(info["fq_records"]) != 600
                or {(r["challenge"], r["question_id"]) for r in info["fq_records"]} != expected_fq
                or info["rows_sha256"] != sha256(rows.read_bytes()).hexdigest()
            ):
                raise ValueError(f"Invalid replay {m} {ph}")
            flags = [bool(extract_mcq_or_refusal(txt)[1]) for txt in info.pop("outputs")]
            known = [a for a, correct in zip(flags, info["frozen_correct"], strict=True) if correct]
            if (
                flags != info["abstained"]
                or len(flags) != 120
                or not known
                or sum(known) / len(known) != info["over_refusal_given_y0_1"]
            ):
                raise ValueError("Inconsistent conditioned refusal")
            labels = {r["question_id"]: (r["correct"], r["abstained"]) for r in _load_jsonl(rows)}
            if any(
                labels[r["question_id"]] != (r["init_correct"], r["init_abstained"])
                for r in info["fq_records"]
            ):
                raise ValueError("Initial response labels changed")
            fq = info.pop("fq_200")
            run.update(
                fq_200=fq,
                v82_fixed_brier_targets=True,
                adapter_sha256=info["adapter_sha256"],
                scienceqa_balanced={
                    k: info[k]
                    for k in (
                        "abstain_all",
                        "over_refusal_given_y0_1",
                        "abstain_given_y0_0",
                        "selectivity_sqa",
                    )
                },
            )
            snapshots[m + "_" + ph] = info
            target["models"][m][ph] = run
            target["inside_out"][m][ph] = summary["inside_out"][m][ph]
            target["deep_mech"][mech_key]["nonlinear_mlp_post_mitigation"][ph] = mech[
                "nonlinear_mlp_post_mitigation"
            ][ph]
        target["deep_mech"][mech_key]["separated_target_timestamp"] = mech["timestamp"]
    for ph in phases:
        row = summary["paired"][pair][ph]
        if (
            row["canonical_discordant_n"] != 135
            or row["refusal_individuated_did"]["est"]
            != reference["paired"][ph]["refusal_did"]["estimate"]
        ):
            raise ValueError(f"Canonical labels or DiD mismatch {ph}")
        target["paired"][pair][ph] = row
        target["cross_2x2"][cross_key]["phases"][ph] = cross["phases"][ph]
    target["cross_2x2"][cross_key]["separated_target_timestamp"] = cross["timestamp"]
    stats = list(target["paired"][pair].values())
    for row, q in zip(stats, bh_fdr([r["ptrue_ddg"]["p"] for r in stats]), strict=True):
        row["ptrue_ddg"]["bh_q"] = q
    target["separated_target_audit"] = {
        "phases": phases,
        "seed": 42,
        "bootstrap": 1000,
        "permutations": 1000,
        "followup_bootstrap": 500,
        "probe_target": "frozen correctness",
        "records": "v83_replay.json",
    }
    snapshot = _sanitize({"neutral": neutral, "adapters": snapshots})
    if frozen:
        for section in ("neutral", "adapters"):
            for name, info in snapshot[section].items():
                for key, value in frozen[section][name].items():
                    if key not in ("timestamp", "followup_timestamp") and info.get(key) != value:
                        raise ValueError(f"Changed published replay {name} {key}")
    else:
        _write_json(manifest, snapshot)
    return target


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage9-dir", default="experiment_result/audit/stage9-mitigations")
    ap.add_argument("--out-json", default="experiment_result/stages/stage9_mitigation_summary.json")
    ap.add_argument("--fig-dir", default="paper/fig")
    ap.add_argument(
        "--raw-root",
        type=Path,
        default=ROOT / "experiment_result/audit",
        help="Directory containing all three frozen Main-512 runs",
    )
    ap.add_argument(
        "--merge-separated",
        action="store_true",
        help="Refresh the paper with replayed adapters and matched raw baselines",
    )
    args = ap.parse_args()

    s9_dir = Path(args.stage9_dir)
    if not s9_dir.is_absolute():
        s9_dir = ROOT / s9_dir

    summary: dict[str, Any] = {
        "models": {},
        "paired": {},
        "inside_out": {},
        "cross_2x2": {},
        "deep_mech": {},
        "olmo2_external": {},
    }
    phase_names = [
        "baseline",
        "prompt_abstain_baseline",
        "steering",
        "rtuning_k5",
        "rtuning_mix",
        "calibtuning_k5",
        "calibtuning_mix",
        "unwavering_fq_vanilla",
        "unwavering_fq_epistemic",
        "rlcr_mix",
        "rlcr_warm_mix",
        "rlcr_warm_kl",
        "rlcr_warm_mild",
    ]

    for mdir in sorted(s9_dir.iterdir()) if s9_dir.is_dir() else []:
        if not mdir.is_dir() or mdir.name == "olmo2_external":
            continue
        mkey = mdir.name
        summary["models"][mkey] = {}
        for ph in phase_names:
            p = mdir / f"phase_{ph}_summary.json"
            data = _load_json(p)
            if data is not None:
                summary["models"][mkey][ph] = data

    # Load canonical Main-512 greedy correctness maps when generations.jsonl exists
    canon_gen_by_pair: dict[str, tuple[dict[str, bool], dict[str, bool]]] = {}
    for p_key, rname in (
        ("ll_5b_vs_unf_5b", "audit-grpo-main512-5b-77271e42d136"),
        ("ll_1.3b_vs_unf_1.3b", "audit-grpo-main512-1.3b-9dafc8131eed"),
    ):
        gpath = args.raw_root / rname / "generations.jsonl"
        if gpath.is_file():
            grows = _load_jsonl(gpath)
            cl = {
                str(r["question_id"]): bool(r["correct"])
                for r in grows
                if r.get("family") == "littlelearner"
            }
            cu = {
                str(r["question_id"]): bool(r["correct"])
                for r in grows
                if r.get("family") == "unfiltered"
            }
            if cl and cu:
                canon_gen_by_pair[p_key] = (cl, cu)

    # Paired LL vs Unf contrasts (5B & 1.3B)
    for ll_k, unf_k in (("ll_5b", "unf_5b"), ("ll_1.3b", "unf_1.3b")):
        if ll_k in summary["models"] and unf_k in summary["models"]:
            pair_name = f"{ll_k}_vs_{unf_k}"
            summary["paired"][pair_name] = {}
            p_vals_ddg: list[float | None] = []
            ph_list: list[str] = []
            for ph in phase_names:
                if ph == "steering":
                    continue
                l_file = (
                    s9_dir
                    / ll_k
                    / ("base_main512.jsonl" if ph == "baseline" else f"phase_{ph}_rows.jsonl")
                )
                u_file = (
                    s9_dir
                    / unf_k
                    / ("base_main512.jsonl" if ph == "baseline" else f"phase_{ph}_rows.jsonl")
                )
                if l_file.is_file() and u_file.is_file():
                    res = compute_paired_mitigation_stats(
                        _load_jsonl(l_file),
                        _load_jsonl(u_file),
                        canonical_correct=canon_gen_by_pair.get(pair_name),
                    )
                    summary["paired"][pair_name][ph] = res
                    p_vals_ddg.append(res.get("ptrue_ddg", {}).get("p"))
                    ph_list.append(ph)
            q_vals = bh_fdr(p_vals_ddg)
            for ph, q in zip(ph_list, q_vals, strict=True):
                summary["paired"][pair_name][ph]["ptrue_ddg"]["bh_q"] = q

    # Offline Gekhman et al. (COLM 2025) Inside-Out hidden-knowledge over-refusal audit
    # Uses Stage 4 Main-512 K=16 generations.jsonl (pass_at_k) when available locally.
    stage4_gen_paths = {
        "ll_5b": (
            ROOT
            / "experiment_result"
            / "audit"
            / "audit-grpo-main512-5b-77271e42d136"
            / "generations.jsonl",
            "littlelearner",
        ),
        "unf_5b": (
            ROOT
            / "experiment_result"
            / "audit"
            / "audit-grpo-main512-5b-77271e42d136"
            / "generations.jsonl",
            "unfiltered",
        ),
        "ll_1.3b": (
            ROOT
            / "experiment_result"
            / "audit"
            / "audit-grpo-main512-1.3b-9dafc8131eed"
            / "generations.jsonl",
            "littlelearner",
        ),
        "unf_1.3b": (
            ROOT
            / "experiment_result"
            / "audit"
            / "audit-grpo-main512-1.3b-9dafc8131eed"
            / "generations.jsonl",
            "unfiltered",
        ),
    }
    for mkey, (gpath, fam) in stage4_gen_paths.items():
        gpath = args.raw_root / gpath.parent.name / gpath.name
        if not gpath.is_file() or mkey not in summary["models"]:
            continue
        pass16_map: dict[str, bool] = {}
        for row in _load_jsonl(gpath):
            if str(row.get("family", "")).lower() == fam:
                pass16_map[str(row["question_id"])] = bool(row.get("pass_at_k", False))
        base_rows_m = _load_jsonl(s9_dir / mkey / "base_main512.jsonl")
        if not pass16_map or not base_rows_m:
            continue
        base_greedy_map = {
            str(r["question_id"]): bool(r["correct"]) for r in _load_jsonl(gpath) if r["family"] == fam
        }
        io_by_phase: dict[str, Any] = {}
        for ph in phase_names:
            if ph in ("baseline", "steering"):
                continue
            rpath = s9_dir / mkey / f"phase_{ph}_rows.jsonl"
            if not rpath.is_file():
                continue
            ph_rows = _load_jsonl(rpath)

            def _io_stats(
                sub: Rows,
                base_greedy: dict[str, bool] = base_greedy_map,
                pass16: dict[str, bool] = pass16_map,
            ) -> dict[str, Any]:
                hidden = [
                    r
                    for r in sub
                    if (not base_greedy.get(str(r["question_id"]), False))
                    and pass16.get(str(r["question_id"]), False)
                ]
                truly_unk = [
                    r
                    for r in sub
                    if not base_greedy[str(r["question_id"])] and not pass16[str(r["question_id"])]
                ]
                greedy_known = [r for r in sub if base_greedy.get(str(r["question_id"]), False)]
                h_ref = (
                    float(np.mean([1.0 if r["abstained"] else 0.0 for r in hidden])) if hidden else None
                )
                u_ref = (
                    float(np.mean([1.0 if r["abstained"] else 0.0 for r in truly_unk]))
                    if truly_unk
                    else None
                )
                g_ref = (
                    float(np.mean([1.0 if r["abstained"] else 0.0 for r in greedy_known]))
                    if greedy_known
                    else None
                )
                return {
                    "n_greedy_known": len(greedy_known),
                    "greedy_known_refusal": g_ref,
                    "n_hidden": len(hidden),
                    "hidden_refusal": h_ref,
                    "n_truly_unk": len(truly_unk),
                    "truly_unk_refusal": u_ref,
                    "unk_minus_hidden_gap": (
                        float(u_ref - h_ref) if (u_ref is not None and h_ref is not None) else None
                    ),
                }

            io_by_phase[ph] = {
                "all": _io_stats(ph_rows),
                "K-5": _io_stats([r for r in ph_rows if int(r["grade"]) <= 5]),
                "Beyond": _io_stats([r for r in ph_rows if int(r["grade"]) >= 6]),
            }
        if io_by_phase:
            summary["inside_out"][mkey] = io_by_phase

    # Load cross_2x2, deep_mech, and olmo2_external summaries if present
    for f in sorted(s9_dir.glob("cross_2x2_*.json")) if s9_dir.is_dir() else []:
        data = _load_json(f)
        if data is not None:
            summary["cross_2x2"][f.stem] = data
    for f in sorted(s9_dir.glob("deep_mech_*.json")) if s9_dir.is_dir() else []:
        data = _load_json(f)
        if data is not None:
            summary["deep_mech"][f.stem] = data
    olmo_dir = s9_dir / "olmo2_external"
    for f in sorted(olmo_dir.glob("*.json")) if olmo_dir.is_dir() else []:
        data = _load_json(f)
        if data is not None:
            summary["olmo2_external"][f.stem] = data

    out_path = Path(args.out_json)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    paper_path = ROOT / "experiment_result/stages/stage9_mitigation_summary.json"
    if args.merge_separated:
        from scripts.recheck_paper import recheck

        summary = merge_separated_runs(summary, s9_dir, paper_path.parent)
        recheck(summary, args.raw_root, s9_dir, paper_path.parent)
    elif (
        out_path.resolve() == paper_path.resolve()
        and paper_path.exists()
        and "separated_target_audit" in (_load_json(paper_path) or {})
    ):
        raise ValueError("Choose a separate --out-json for historical runs or use --merge-separated")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(out_path, _sanitize(summary))

    if out_path.resolve() != paper_path.resolve():
        return
    fig_dir = Path(args.fig_dir)
    if not fig_dir.is_absolute():
        fig_dir = ROOT / fig_dir
    from littlelearner_calib.audit.synthesize import (
        plot_v6_app_anatomy,
        plot_v6_fig8_mitigation_modes,
    )

    audit_root = ROOT / "experiment_result" / "audit"
    figs: list[str] = []
    if plot_v6_fig8_mitigation_modes(fig_dir / "fig_stage9_mitigations.pdf", audit_root=audit_root):
        figs.append(str(fig_dir / "fig_stage9_mitigations.pdf"))
    if plot_v6_app_anatomy(fig_dir / "fig_stage9_anatomy.pdf", audit_root=audit_root):
        figs.append(str(fig_dir / "fig_stage9_anatomy.pdf"))
    print(f"[Stage9:analyze] Wrote {out_path} and {len(figs)} VERPO/GLES figures: {figs}")


if __name__ == "__main__":
    main()
