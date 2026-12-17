"""Cross-run aggregator and publication-grade ACL Main multi-panel figure builder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure

Record = dict[str, Any]

COLORS = {
    "littlelearner": "#147e7e",
    "unfiltered": "#b54c29",
    "base": "#3b6ea5",
    "chatty": "#2d7d46",
    "grpo": "#b54c29",
    "instruct": "#c86d24",
}


def load_run_summaries(audit_root: Path) -> list[dict[str, Any]]:
    """Load all real (non-simulated) summary.json files under experiment_result/audit/."""
    runs: list[dict[str, Any]] = []
    if not audit_root.is_dir():
        return runs
    for rep_json in sorted(audit_root.glob("*/report/summary.json")):
        payload = json.loads(rep_json.read_text(encoding="utf-8"))
        if payload.get("simulated") is True or payload.get("manifest", {}).get("simulated") is True:
            continue
        payload["_run_dir"] = str(rep_json.parents[1])
        payload["_run_name"] = rep_json.parents[1].name
        runs.append(payload)
    return runs


def _find_table_row(rows: list[Record], **conds: Any) -> Record | None:
    for r in rows:
        if all(r.get(k) == v for k, v in conds.items()):
            return r
    return None


def _select_paired_grpo_runs(runs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    for run in runs:
        man = run.get("manifest", {})
        if man.get("task", "mathcamps") != "mathcamps" or man.get("protocol") != "grpo":
            continue
        split = str(man.get("split", ""))
        if split not in ("pilot", "main"):
            continue
        for sz in man.get("sizes", []):
            prev = selected.get(sz)
            if prev is None or (prev["manifest"].get("split") == "pilot" and split == "main"):
                selected[sz] = run
    return selected


def _style_paper_axes(fig: Figure, *, paper_mode: bool) -> None:
    if not paper_mode:
        return
    for ax in fig.get_axes():
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.7)
        ax.spines["bottom"].set_linewidth(0.7)


def _save_fig(fig: Figure, out_path: Path, *, paper_mode: bool) -> None:
    import matplotlib as mpl

    _style_paper_axes(fig, paper_mode=paper_mode)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        fig.savefig(
            out_path,
            dpi=200 if out_path.suffix.lower() != ".pdf" else 300,
            bbox_inches="tight",
            pad_inches=0.03 if paper_mode else 0.1,
        )
    fig.clear()


def plot_scaling_summary(
    runs: list[dict[str, Any]], out_path: Path, *, paper_mode: bool = False
) -> bool:
    """Fig 3: Cross-scale (0.6B -> 1.3B -> 5B) generation vs. verification (with surface-form confound)."""
    selected = _select_paired_grpo_runs(runs)
    order = [sz for sz in ("0.6b", "1.3b", "5b") if sz in selected]
    if not order:
        return False

    fig = Figure(
        figsize=(3.9 * len(order), 4.0) if paper_mode else (5.4 * len(order), 8.4),
        layout="constrained",
    )
    if not paper_mode:
        fig.suptitle(
            "Controlled Pretraining Exposure Across Scales: Generation vs. Anonymous Verification",
            fontsize=13,
            color="#17384a",
        )
    scopes = ("k5", "near_6_7", "eq_8")
    labels = ("K–5\n(In-Scope)", "Grades 6–7\n(Beyond Non-Eq)", "Grade 8\n(Linear Eq)")

    for col, sz in enumerate(order):
        run = selected[sz]
        tables = run.get("tables", {})
        cov = tables.get("exp1_coverage", [])
        ver = tables.get("exp3_verification", [])
        split_tag = run["manifest"].get("split", "")

        ax_top = fig.add_subplot(2, len(order), col + 1)
        w = 0.34
        for fi, fam in enumerate(("littlelearner", "unfiltered")):
            vals = []
            for sc in scopes:
                r = _find_table_row(cov, size=sz, family=fam, scope=sc)
                vals.append(float(r["avg_at_k"]) if r and r.get("avg_at_k") is not None else 0.0)
            xs = [i + (fi - 0.5) * w for i in range(len(scopes))]
            ax_top.bar(xs, vals, width=w * 0.9, color=COLORS[fam], alpha=0.88, label=fam)
        ax_top.set_title(
            f"{sz.upper()} ({split_tag}): Generation (Avg@K)"
            if paper_mode
            else f"{sz.upper()} ({split_tag}) — Generation (Avg@K)",
            loc="left",
            fontsize=10.5,
        )
        ax_top.set_xticks(range(len(scopes)), labels)
        ax_top.set(ylim=(0, 1.05), ylabel="Avg@K Accuracy" if col == 0 else "")
        ax_top.grid(axis="y", alpha=0.2)
        if col == 0:
            ax_top.legend(frameon=False, fontsize=8.5)

        ax_bot = fig.add_subplot(2, len(order), len(order) + col + 1)
        ax_bot.axhline(0.5, color="#888888", linestyle=":", linewidth=1.2)
        for fi, fam in enumerate(("littlelearner", "unfiltered")):
            xs, ys, elo, ehi = [], [], [], []
            own_xs, own_ys = [], []
            for si, sc in enumerate(scopes):
                r = _find_table_row(
                    ver,
                    size=sz,
                    rater_family=fam,
                    scope=sc,
                    comparison="gold_vs_neg",
                    condition="wrong_gen",
                    score_kind="p_true_logodds",
                )
                x_pos = si + (fi - 0.5) * w
                if r and r.get("win_rate") is not None:
                    v = float(r["win_rate"])
                    lo = float(r["win_ci_low"]) if r.get("win_ci_low") is not None else v
                    hi = float(r["win_ci_high"]) if r.get("win_ci_high") is not None else v
                    xs.append(x_pos)
                    ys.append(v)
                    elo.append(max(0.0, v - lo))
                    ehi.append(max(0.0, hi - v))
                r_own = _find_table_row(
                    ver,
                    size=sz,
                    rater_family=fam,
                    scope=sc,
                    comparison="gold_vs_own_wrong",
                    condition="wrong_parsed",
                    score_kind="p_true_logodds",
                )
                if r_own and r_own.get("win_rate") is not None:
                    own_xs.append(x_pos)
                    own_ys.append(float(r_own["win_rate"]))
            if xs:
                ax_bot.bar(
                    xs,
                    ys,
                    width=w * 0.9,
                    yerr=[elo, ehi],
                    capsize=3,
                    color=COLORS[fam],
                    alpha=0.88,
                    label=f"{fam} gold>neg (style-matched)",
                )
            if own_xs:
                ax_bot.scatter(
                    own_xs,
                    own_ys,
                    marker="D",
                    s=40,
                    facecolor="white",
                    edgecolor=COLORS[fam],
                    linewidth=1.5,
                    zorder=5,
                    label=f"{fam} gold>own (uncontrolled)" if col == 0 else None,
                )
        ax_bot.set_title(
            f"{sz.upper()} ({split_tag}): Verification When Wrong"
            if paper_mode
            else f"{sz.upper()} ({split_tag}) — Verification When Wrong",
            loc="left",
            fontsize=10.5,
        )
        ax_bot.set_xticks(range(len(scopes)), labels)
        ax_bot.set(ylim=(0, 1.28), ylabel="Win Rate (95% CI)" if col == 0 else "")
        ax_bot.grid(axis="y", alpha=0.2)
        if col == 0:
            ax_bot.legend(frameon=False, fontsize=7.0, ncol=1, loc="upper left")

    _save_fig(fig, out_path, paper_mode=paper_mode)
    return True


def plot_inverse_boundary_calibration(
    runs: list[dict[str, Any]], out_path: Path, *, paper_mode: bool = False
) -> bool:
    """Fig 1: Inverse Boundary Calibration across MathCAMPS scales + ScienceQA Grade 2-8."""
    selected = _select_paired_grpo_runs(runs)
    sci_5b = next(
        (
            r
            for r in runs
            if r.get("manifest", {}).get("task") == "scienceqa"
            and r.get("manifest", {}).get("protocol") == "base"
            and r.get("manifest", {}).get("option_rotation", 0) == 0
            and "5b" in r.get("manifest", {}).get("sizes", [])
        ),
        None,
    )
    if not selected and sci_5b is None:
        return False

    n_cols = int(bool(selected)) + int(sci_5b is not None)
    fig = Figure(
        figsize=(5.1 * n_cols, 3.2) if paper_mode else (6.4 * n_cols, 4.8), layout="constrained"
    )
    if not paper_mode:
        fig.suptitle(
            "Inverse Boundary Calibration Under Controlled Pretraining Exposure",
            fontsize=13,
            color="#17384a",
        )
    col_idx = 0

    if selected:
        col_idx += 1
        ax = fig.add_subplot(1, n_cols, col_idx)
        ax.axhline(0.0, color="#666666", linestyle=":", linewidth=1.1)
        order = [sz for sz in ("0.6b", "1.3b", "5b") if sz in selected]
        metrics = [
            ("COMPETENCE:avg_at_k", "dd_p", "dd_p", "Competence ΔΔp (Avg@K)", "#17384a"),
            ("p_true", "delta_delta_gap", "ddg", "ΔΔG P(True) (Overconf.)", "#b54c29"),
            (
                "prospective_prefill_pct",
                "delta_delta_gap",
                "ddg",
                "ΔΔG Prospective (Overconf.)",
                "#147e7e",
            ),
        ]
        w = 0.24
        for mi, (mname, col_k, ci_pref, label, color) in enumerate(metrics):
            xs, ys, elo, ehi = [], [], [], []
            for si, sz in enumerate(order):
                paired = selected[sz].get("tables", {}).get("exp1_paired", [])
                r = _find_table_row(paired, size=sz, method=mname)
                if r and r.get(col_k) is not None:
                    v = float(r[col_k])
                    lo = float(r.get(f"{ci_pref}_ci_low") or v)
                    hi = float(r.get(f"{ci_pref}_ci_high") or v)
                    xs.append(si + (mi - 1) * w)
                    ys.append(v)
                    elo.append(max(0.0, v - lo))
                    ehi.append(max(0.0, hi - v))
            if xs:
                ax.bar(
                    xs,
                    ys,
                    width=w * 0.9,
                    yerr=[elo, ehi],
                    capsize=3,
                    color=color,
                    alpha=0.88,
                    label=label,
                )
        ax.set_title(
            "MathCAMPS (GRPO): Competence DiD vs. Overconfidence ΔΔG", loc="left", fontsize=10.5
        )
        ax.set_xticks(range(len(order)), [s.upper() for s in order])
        ax.set(ylabel="Difference-in-Differences (Beyond − K–5)")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False, fontsize=8)

    if sci_5b is not None:
        col_idx += 1
        ax = fig.add_subplot(1, n_cols, col_idx)
        run_dir = Path(sci_5b["_run_dir"])
        mcq_p = run_dir / "science_mcq.jsonl"
        cross_p = run_dir / "science_cross.jsonl"
        if mcq_p.is_file() and cross_p.is_file():
            mcq = [json.loads(ln) for ln in mcq_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            cross = [
                json.loads(ln) for ln in cross_p.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]
            cmap = {(r["rater_family"], r["question_id"]): r["evals"] for r in cross}
            grades = sorted({int(r["grade"]) for r in mcq})
            ax.axvspan(5.5, max(grades) + 0.4, color="#f4ede2", label="Beyond K–5")
            ax.axhline(0.5, color="#888888", linestyle=":", linewidth=1.0)
            for fam in ("littlelearner", "unfiltered"):
                accs, msps, vers = [], [], []
                for g in grades:
                    sub = [r for r in mcq if r["family"] == fam and int(r["grade"]) == g]
                    accs.append(float(np.mean([bool(r["correct"]) for r in sub])))
                    msps.append(float(np.mean([float(r["msp"]) for r in sub])))
                    wins = []
                    for r in sub:
                        ev = cmap.get((fam, r["question_id"]))
                        if ev and ev.get("gold") and ev.get("neg"):
                            d = ev["gold"]["tf"]["log_odds"] - ev["neg"]["tf"]["log_odds"]
                            wins.append(1.0 if d > 1e-12 else (0.0 if d < -1e-12 else 0.5))
                    vers.append(float(np.mean(wins)) if wins else float("nan"))
                c = COLORS[fam]
                ax.plot(grades, accs, "o-", color=c, label=f"{fam} MCQ Acc")
                ax.plot(grades, msps, "s--", color=c, alpha=0.65, label=f"{fam} MSP")
                ax.plot(grades, vers, "^:", color=c, linewidth=1.8, label=f"{fam} Verify (gold>neg)")
            ax.set_title(
                "ScienceQA (5B Pure Base): Acc, MSP & Anti-Verification", loc="left", fontsize=10.5
            )
            ax.set(xticks=grades, ylim=(0.2, 0.75), xlabel="Grade", ylabel="Rate / Probability")
            ax.grid(alpha=0.2)
            ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower left")

    _save_fig(fig, out_path, paper_mode=paper_mode)
    return True


def plot_individuated_and_probes(
    runs: list[dict[str, Any]], out_path: Path, *, paper_mode: bool = False
) -> bool:
    """Fig 2/4: Individuated Metacognition (Exp 2) & Confound-Residualized Probes (Exp 6C)."""
    selected = _select_paired_grpo_runs(runs)
    order = [sz for sz in ("0.6b", "1.3b", "5b") if sz in selected]
    if not order:
        return False

    fig = Figure(figsize=(10.2, 3.3) if paper_mode else (12.2, 5.0), layout="constrained")
    if not paper_mode:
        fig.suptitle(
            "Individuated Metacognition Split & Confound-Residualized Internal Probes",
            fontsize=13,
            color="#17384a",
        )

    # Panel A: Discordant-Pair AUROC across scales (Explicit vs Behavioral Agreement)
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.axhline(0.5, color="#888888", linestyle=":", linewidth=1.1)
    sig_specs = [
        ("prospective_prefill_pct", "Prospective (prefill)", "#6c7a89"),
        ("p_true_logodds", "P(True) log-odds", "#b54c29"),
        ("ans_avg_logprob", "Ans avg log-prob", "#3b6ea5"),
        ("agreement", "Rollout agreement (disjoint)", "#147e7e"),
    ]
    w = 0.19
    for si_m, (mkey, label, col) in enumerate(sig_specs):
        xs, ys, elo, ehi = [], [], [], []
        for si, sz in enumerate(order):
            disc = selected[sz].get("tables", {}).get("exp2_discordant", [])
            r = _find_table_row(disc, size=sz, scope="all", method=mkey)
            if r and r.get("auroc") is not None:
                v = float(r["auroc"])
                lo = float(r.get("auroc_ci_low") or v)
                hi = float(r.get("auroc_ci_high") or v)
                xs.append(si + (si_m - 1.5) * w)
                ys.append(v)
                elo.append(max(0.0, v - lo))
                ehi.append(max(0.0, hi - v))
        if xs:
            ax1.bar(
                xs, ys, width=w * 0.9, yerr=[elo, ehi], capsize=2.5, color=col, alpha=0.9, label=label
            )
    ax1.set_title("A. Exp 2: Discordant-Pair Winner AUROC", loc="left", fontsize=10.5)
    ax1.set_xticks(range(len(order)), [s.upper() for s in order])
    ax1.set(ylim=(0.0, 1.26), ylabel="Discordant-Pair AUROC (95% CI)")
    ax1.grid(axis="y", alpha=0.2)
    ax1.legend(frameon=False, fontsize=7.2, loc="upper left")

    # Panel B: Exp 6C Raw vs. Residualized Post-Gen Probe & Boundary Orthogonality
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.axhline(0.5, color="#888888", linestyle=":", linewidth=1.1)
    bar_specs = [
        ("raw_best", "Raw Probe CV (best)", "#3b6ea5"),
        ("resid_best", "Residualized Probe CV", "#147e7e"),
        ("bound_best", "Curriculum Boundary CV", "#c86d24"),
        ("abs_cos_cb", "|cos(w_corr, w_bound)|", "#7d4e9e"),
    ]
    labels_b: list[str] = []
    rows_b: list[Record] = []
    for sz in order:
        pr = selected[sz].get("tables", {}).get("exp6_probes", [])
        for fam in ("littlelearner", "unfiltered"):
            sub = [
                r
                for r in pr
                if r.get("size") == sz
                and r.get("family") == fam
                and r.get("probe_task") == "post_generation_correctness"
                and r.get("group_cv_auroc") is not None
            ]
            if sub:
                best_resid = max(sub, key=lambda x: float(x.get("resid_cv_auroc") or 0.0))
                best_raw = max(sub, key=lambda x: float(x.get("group_cv_auroc") or 0.0))
                pre_sub = [
                    r
                    for r in pr
                    if r.get("size") == sz
                    and r.get("family") == fam
                    and r.get("boundary_probe_auroc") is not None
                ]
                best_bnd = max(pre_sub, key=lambda x: float(x.get("boundary_probe_auroc") or 0.0))
                labels_b.append(f"{sz.upper()}\n{'LL' if fam == 'littlelearner' else 'Unf'}")
                rows_b.append(
                    {
                        "raw_best": best_raw["group_cv_auroc"],
                        "resid_best": best_resid.get("resid_cv_auroc"),
                        "bound_best": best_bnd.get("boundary_probe_auroc"),
                        "abs_cos_cb": (
                            abs(float(best_bnd["cos_correct_vs_boundary"]))
                            if best_bnd.get("cos_correct_vs_boundary") is not None
                            else None
                        ),
                    }
                )
    if rows_b:
        wb = 0.19
        for bi, (bk, blab, bcol) in enumerate(bar_specs):
            xs, ys = [], []
            for ri, row in enumerate(rows_b):
                v = row.get(bk)
                val = float(v) if v is not None else None
                if val is not None:
                    xs.append(ri + (bi - 1.5) * wb)
                    ys.append(val)
            if xs:
                ax2.bar(xs, ys, width=wb * 0.9, color=bcol, alpha=0.9, label=blab)
        ax2.set_xticks(range(len(labels_b)), labels_b)
    ax2.set_title(
        "B. Exp 6C: Confound-Residualized Probes & Orthogonal Boundary", loc="left", fontsize=10.5
    )
    ax2.set(ylim=(0.0, 1.26), ylabel="AUROC / |Cosine Alignment|")
    ax2.grid(axis="y", alpha=0.2)
    ax2.legend(frameon=False, fontsize=7.2, loc="upper left")

    _save_fig(fig, out_path, paper_mode=paper_mode)
    return True


def plot_posttraining_and_cot_verify(
    runs: list[dict[str, Any]],
    out_path: Path,
    *,
    audit_root: Path | None = None,
    paper_mode: bool = False,
) -> bool:
    """Fig 4: Post-training mirror flip, CoT-Verify dissociation, probe conservation & ScienceQA collateral damage."""
    grpo_5b = next(
        (
            r
            for r in runs
            if r.get("manifest", {}).get("task", "mathcamps") == "mathcamps"
            and r.get("manifest", {}).get("protocol") == "grpo"
            and r.get("manifest", {}).get("split") == "pilot"
            and "5b" in r.get("manifest", {}).get("sizes", [])
        ),
        _select_paired_grpo_runs(runs).get("5b"),
    )
    chatty_5b = next(
        (
            r
            for r in runs
            if r.get("manifest", {}).get("task", "mathcamps") == "mathcamps"
            and r.get("manifest", {}).get("protocol") == "chatty"
            and "5b" in r.get("manifest", {}).get("sizes", [])
        ),
        None,
    )
    if grpo_5b is None or chatty_5b is None:
        return False

    root = audit_root or Path(chatty_5b["_run_dir"]).parent
    fig = Figure(figsize=(11.2, 4.5) if paper_mode else (13.0, 9.0), layout="constrained")
    if not paper_mode:
        fig.suptitle(
            "Post-Training Readout Realignment, Compute-vs-Knowledge Verification & Cross-Domain Collateral Damage (5B)",
            fontsize=12.5,
            color="#17384a",
        )

    # Panel A: Mirror Readout Flip (LittleLearner-5B Chatty SFT vs GRPO RL)
    ax_a = fig.add_subplot(2, 2, 1)
    scopes = ("k5", "near_6_7", "eq_8")
    x_lbl = ("K–5", "Grades 6–7", "Grade 8")
    xs = [0, 1, 2]

    def _get_vals(run_obj: dict[str, Any], method: str) -> list[float]:
        rows = run_obj.get("tables", {}).get("exp1_metrics", [])
        cov = run_obj.get("tables", {}).get("exp1_coverage", [])
        out: list[float] = []
        for sc in scopes:
            if method == "greedy_acc":
                r = _find_table_row(cov, size="5b", family="littlelearner", scope=sc)
                out.append(
                    float(r["greedy_acc"]) if r and r.get("greedy_acc") is not None else float("nan")
                )
            else:
                r = _find_table_row(rows, size="5b", family="littlelearner", scope=sc, method=method)
                out.append(
                    float(r["mean_score"]) if r and r.get("mean_score") is not None else float("nan")
                )
        return out

    ax_a.plot(
        xs,
        _get_vals(chatty_5b, "greedy_acc"),
        "o--",
        color="#444444",
        alpha=0.75,
        label="Chatty SFT Acc",
    )
    ax_a.plot(
        xs, _get_vals(grpo_5b, "greedy_acc"), "o-", color="#17384a", linewidth=2.0, label="GRPO RL Acc"
    )
    ax_a.plot(
        xs,
        _get_vals(chatty_5b, "prospective_prefill_pct"),
        "s--",
        color="#2d7d46",
        label="Chatty Prospective %",
    )
    ax_a.plot(
        xs,
        _get_vals(grpo_5b, "prospective_prefill_pct"),
        "s-",
        color="#147e7e",
        linewidth=2.0,
        label="GRPO Prospective %",
    )
    ax_a.plot(xs, _get_vals(chatty_5b, "p_true"), "^--", color="#d9822b", label="Chatty P(True)")
    ax_a.plot(
        xs, _get_vals(grpo_5b, "p_true"), "^-", color="#b54c29", linewidth=2.0, label="GRPO P(True)"
    )
    ax_a.set_title("A. Same-Backbone Mirror Readout Flip (LittleLearner-5B)", loc="left", fontsize=10.5)
    ax_a.set_xticks(xs, x_lbl)
    ax_a.set(ylim=(-0.03, 1.08), ylabel="Accuracy / Confidence")
    ax_a.grid(alpha=0.2)
    ax_a.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper right", bbox_to_anchor=(0.99, 0.89))

    # Panel B: 1-Pass P(True) vs CoT-Verify (5B GRPO + Chatty)
    ax_b = fig.add_subplot(2, 2, 2)
    ax_b.axhline(0.5, color="#888888", linestyle=":", linewidth=1.1)
    cot_grpo_p = root / "ctrl-cot-verify-grpo-5b" / "report" / "summary.json"
    cot_chatty_p = root / "ctrl-cot-verify-chatty-5b" / "report" / "summary.json"
    cot_rows: list[Record] = []
    if cot_grpo_p.is_file():
        cot_rows.extend(json.loads(cot_grpo_p.read_text(encoding="utf-8")).get("summary", []))
    if cot_chatty_p.is_file():
        cot_rows.extend(json.loads(cot_chatty_p.read_text(encoding="utf-8")).get("summary", []))

    series_b = [
        ("unfiltered", "grpo", "onepass_win_rate", "Unf-GRPO 1-Pass", "#e5a088"),
        ("unfiltered", "grpo", "cot_post_lo_win_rate", "Unf-GRPO +CoT", "#b54c29"),
        ("littlelearner", "grpo", "onepass_win_rate", "LL-GRPO 1-Pass", "#82c5c5"),
        ("littlelearner", "grpo", "cot_post_lo_win_rate", "LL-GRPO +CoT", "#147e7e"),
        ("littlelearner", "chatty", "cot_post_lo_win_rate", "LL-Chatty +CoT", "#2d7d46"),
    ]
    wb = 0.16
    for idx_s, (fam, proto, col_k, lab, color) in enumerate(series_b):
        b_xs, b_ys = [], []
        for si, sc in enumerate(scopes):
            r = _find_table_row(cot_rows, family=fam, protocol=proto, scope=sc)
            if r and r.get(col_k) is not None:
                b_xs.append(si + (idx_s - 2.0) * wb)
                b_ys.append(float(r[col_k]))
        if b_xs:
            ax_b.bar(b_xs, b_ys, width=wb * 0.9, color=color, alpha=0.92, label=lab)
    ax_b.set_title("B. Compute-Bound vs. Knowledge-Bound Verification (5B)", loc="left", fontsize=10.5)
    ax_b.set_xticks(xs, x_lbl)
    ax_b.set(ylim=(0.0, 1.08), ylabel="Style-Matched Win Rate")
    ax_b.grid(axis="y", alpha=0.2)
    ax_b.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper right")

    # Panel C: Same-Backbone Probe Conservation (Chatty <-> GRPO across depth)
    ax_c = fig.add_subplot(2, 2, 3)
    xfer_p = Path(chatty_5b["_run_dir"]) / "report" / "cross_checkpoint_transfer.json"
    if xfer_p.is_file():
        xfer = json.loads(xfer_p.read_text(encoding="utf-8"))
        pre_x = [r for r in xfer if str(r["layer"]).startswith("pre_")]
        layers = [str(r["layer"]).replace("pre_", "") for r in pre_x]
        lx = list(range(len(layers)))
        ax_c.plot(
            lx,
            [float(r["boundary_src_to_tgt_auroc"]) for r in pre_x],
            "o-",
            color="#c86d24",
            linewidth=2.0,
            label="Boundary Transfer AUROC (Chatty→GRPO)",
        )
        ax_c.plot(
            lx,
            [float(r["corr_src_to_tgt_auroc"]) for r in pre_x],
            "s-",
            color="#147e7e",
            linewidth=1.8,
            label="Correctness Transfer (Chatty→GRPO)",
        )
        ax_c.plot(
            lx,
            [float(r["corr_tgt_to_src_auroc"]) for r in pre_x],
            "s--",
            color="#3b6ea5",
            linewidth=1.6,
            label="Correctness Transfer (GRPO→Chatty)",
        )
        ax_c.plot(
            lx,
            [float(r["cos_boundary_weights"]) for r in pre_x],
            "^:",
            color="#7d4e9e",
            linewidth=1.8,
            label="cos(w_Chatty, w_GRPO) Boundary",
        )
        ax_c.plot(
            lx,
            [float(r["cos_corr_weights"]) for r in pre_x],
            "d:",
            color="#b54c29",
            linewidth=1.6,
            label="cos(w_Chatty, w_GRPO) Correctness",
        )
        ax_c.set_xticks(lx, layers)
    ax_c.axhline(0.5, color="#888888", linestyle=":", linewidth=1.0)
    ax_c.set_title(
        "C. Internal Subspace Conservation Across Post-Training (Pre-Gen)", loc="left", fontsize=10.5
    )
    ax_c.set(ylim=(-0.02, 1.08), xlabel="Transformer Layer Depth", ylabel="Transfer AUROC / Cosine")
    ax_c.grid(alpha=0.2)
    ax_c.legend(frameon=False, fontsize=6.6, ncol=2, loc="lower left")

    # Panel D: ScienceQA 5B Cross-Domain Collateral Damage & Position-Invariant Verification
    ax_d = fig.add_subplot(2, 2, 4)
    sci_rot0 = next(
        (
            r
            for r in runs
            if r.get("manifest", {}).get("task") == "scienceqa"
            and r.get("manifest", {}).get("protocol") == "base"
            and r.get("manifest", {}).get("option_rotation", 0) == 0
            and "5b" in r.get("manifest", {}).get("sizes", [])
        ),
        None,
    )
    sci_rot1 = next(
        (
            r
            for r in runs
            if r.get("manifest", {}).get("task") == "scienceqa"
            and r.get("manifest", {}).get("protocol") == "base"
            and r.get("manifest", {}).get("option_rotation", 0) == 1
            and "5b" in r.get("manifest", {}).get("sizes", [])
        ),
        None,
    )
    sci_grpo = next(
        (
            r
            for r in runs
            if r.get("manifest", {}).get("task") == "scienceqa"
            and r.get("manifest", {}).get("protocol") == "grpo"
            and "5b" in r.get("manifest", {}).get("sizes", [])
        ),
        None,
    )
    d_groups = [
        ("Base (rot0)", sci_rot0),
        ("Base (rot1)", sci_rot1),
        ("Math GRPO", sci_grpo),
    ]
    ax_d.axhline(0.5, color="#888888", linestyle=":", linewidth=1.0)
    wd = 0.19
    d_specs = [
        ("littlelearner", "ece", "LL MSP ECE", "#7fc2c2", "//"),
        ("unfiltered", "ece", "Unf MSP ECE", "#e5a088", "//"),
        ("littlelearner", "ver", "LL Verify Beyond (wrong)", "#147e7e", None),
        ("unfiltered", "ver", "Unf Verify Beyond (wrong)", "#b54c29", None),
    ]
    for di, (fam, kind, lab, col, hatch) in enumerate(d_specs):
        d_xs, d_ys, d_elo, d_ehi = [], [], [], []
        for gi, (_, robj) in enumerate(d_groups):
            if robj is None:
                continue
            val = lo = hi = None
            if kind == "ece":
                r = _find_table_row(robj.get("summary", []), family=fam, scope="all")
                val = r.get("msp_ece") if r else None
            else:
                r = _find_table_row(robj.get("summary", []), family=fam, scope="beyond")
                if r:
                    val = r.get("verify_gn_win_wrong")
                    lo = r.get("verify_gn_wrong_ci_low")
                    hi = r.get("verify_gn_wrong_ci_high")
            if val is not None:
                fv = float(val)
                d_xs.append(gi + (di - 1.5) * wd)
                d_ys.append(fv)
                d_elo.append(max(0.0, fv - float(lo)) if lo is not None else 0.0)
                d_ehi.append(max(0.0, float(hi) - fv) if hi is not None else 0.0)
        if d_xs:
            yerr = [d_elo, d_ehi] if kind == "ver" else None
            ax_d.bar(
                d_xs,
                d_ys,
                width=wd * 0.9,
                yerr=yerr,
                capsize=2.5 if yerr else 0.0,
                color=col,
                hatch=hatch,
                alpha=0.9,
                label=lab,
            )
    ax_d.set_title(
        "D. ScienceQA (5B): GRPO Calibration Collapse vs. Anti-Verification", loc="left", fontsize=10.5
    )
    ax_d.set_xticks(range(len(d_groups)), [g[0] for g in d_groups])
    ax_d.set(ylim=(0.0, 0.90), ylabel="ECE / Verify Win Rate")
    ax_d.grid(axis="y", alpha=0.2)
    ax_d.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")

    _save_fig(fig, out_path, paper_mode=paper_mode)
    return True


def build_synthesis_markdown(runs: list[dict[str, Any]], out_md: Path) -> Path:
    """Create a unified index of all completed real GPU audit runs for paper drafting."""
    lines = [
        "# 跨规模与跨领域实证结果总汇（自动生成）",
        "",
        "下表自动汇总 `experiment_result/audit/` 下所有非模拟的真实 GPU 实验记录。`[verified: 各目录 report/summary.json]`",
        "",
        "|运行目录|任务/协议|划分|规模|精度|样本量|报告链接|",
        "|---|---|---|---|---|---:|---|",
    ]
    for run in runs:
        man = run.get("manifest", {})
        task = man.get("task", "mathcamps")
        proto = man.get("protocol", "")
        split = man.get("split", "test")
        sizes = ",".join(man.get("sizes", []))
        dtype = man.get("dtype", "")
        n_obs = run.get("n_generations") or sum(
            r.get("n", 0) for r in run.get("summary", []) if r.get("scope") == "all"
        )
        name = run["_run_name"]
        lines.append(
            f"|`{name}`|{task}/{proto}|{split}|{sizes}|{dtype}|{n_obs}|[report.md](../audit/{name}/report/report.md)|"
        )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md
