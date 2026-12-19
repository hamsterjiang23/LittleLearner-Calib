"""Cross-run aggregator and publication-grade ACL Main multi-panel figure builder."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

Record = dict[str, Any]

COLORS = {
    "littlelearner": "#147e7e",
    "unfiltered": "#b54c29",
    "base": "#3b6ea5",
    "chatty": "#2d7d46",
    "grpo": "#b54c29",
    "instruct": "#c86d24",
}


def _wilson_ci(p: float, n: int, z: float = 1.95996) -> tuple[float, float]:
    """Return exact 95% Wilson score interval (lo, hi) for a proportion."""
    if n <= 0:
        return p, p
    p_c = max(0.0, min(1.0, p))
    denom = 1.0 + z * z / n
    center = (p_c + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p_c * (1.0 - p_c) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _se_ci(vals: list[float], z: float = 1.95996) -> tuple[float, float]:
    """Return 95% normal-approximation CI (lo, hi) for continuous values in [0, 1]."""
    if len(vals) < 2:
        m = float(np.mean(vals)) if vals else 0.0
        return m, m
    arr = np.asarray(vals, dtype=float)
    m = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / math.sqrt(len(arr)))
    return max(0.0, m - z * se), min(1.0, m + z * se)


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


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def plot_scaling_summary(
    runs: list[dict[str, Any]], out_path: Path, *, paper_mode: bool = False
) -> bool:
    """Fig 3: Cross-scale (0.6B -> 1.3B -> 5B) generation vs. verification (with 95% CIs)."""
    selected = _select_paired_grpo_runs(runs)
    order = [sz for sz in ("0.6b", "1.3b", "5b") if sz in selected]
    if not order:
        return False

    fig = Figure(
        figsize=(3.9 * len(order), 3.6) if paper_mode else (5.4 * len(order), 8.4),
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
        w = 0.34

        ax_top = fig.add_subplot(2, len(order), col + 1)
        for fi, fam in enumerate(("littlelearner", "unfiltered")):
            vals, elo, ehi = [], [], []
            for sc in scopes:
                r = _find_table_row(cov, size=sz, family=fam, scope=sc)
                v = float(r["avg_at_k"]) if r and r.get("avg_at_k") is not None else 0.0
                n_sc = int(r["n"]) if r and r.get("n") else 0
                lo, hi = _wilson_ci(v, n_sc)
                vals.append(v)
                elo.append(max(0.0, v - lo))
                ehi.append(max(0.0, hi - v))
            xs = [i + (fi - 0.5) * w for i in range(len(scopes))]
            ax_top.bar(
                xs,
                vals,
                width=w * 0.9,
                yerr=[elo, ehi],
                capsize=2.5,
                color=COLORS[fam],
                alpha=0.88,
                label=fam,
            )
        ax_top.set_title(
            f"{sz.upper()} ({split_tag}): Generation (Avg@K)"
            if paper_mode
            else f"{sz.upper()} ({split_tag}) — Generation (Avg@K)",
            loc="left",
            fontsize=10.3,
        )
        ax_top.set_xticks(range(len(scopes)), labels)
        ax_top.set(ylim=(0, 1.05), ylabel="Avg@K (95% CI)" if col == 0 else "")
        ax_top.grid(axis="y", alpha=0.2)
        if col == 0:
            ax_top.legend(frameon=False, fontsize=8.2)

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
    """Fig 1: Inverse Boundary Calibration across MathCAMPS scales + ScienceQA Grade 2-8 (with 95% CIs)."""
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
        figsize=(5.1 * n_cols, 2.65) if paper_mode else (6.4 * n_cols, 4.8), layout="constrained"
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
            "MathCAMPS (GRPO): Competence DiD vs. Overconfidence ΔΔG", loc="left", fontsize=10.3
        )
        ax.set_xticks(range(len(order)), [s.upper() for s in order])
        ax.set(ylim=(-0.13, 0.50), ylabel="Difference-in-Differences (95% CI)")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False, fontsize=7.6, loc="upper left")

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
            for fi, fam in enumerate(("littlelearner", "unfiltered")):
                accs, acc_lo, acc_hi = [], [], []
                msps, msp_lo, msp_hi = [], [], []
                vers, ver_lo, ver_hi = [], [], []
                dx = -0.08 if fi == 0 else 0.08
                for g in grades:
                    sub = [r for r in mcq if r["family"] == fam and int(r["grade"]) == g]
                    a_m = float(np.mean([bool(r["correct"]) for r in sub]))
                    alo, ahi = _wilson_ci(a_m, len(sub))
                    accs.append(a_m)
                    acc_lo.append(max(0.0, a_m - alo))
                    acc_hi.append(max(0.0, ahi - a_m))

                    m_vals = [float(r["msp"]) for r in sub]
                    m_m = float(np.mean(m_vals))
                    mlo, mhi = _se_ci(m_vals)
                    msps.append(m_m)
                    msp_lo.append(max(0.0, m_m - mlo))
                    msp_hi.append(max(0.0, mhi - m_m))

                    wins = []
                    for r in sub:
                        ev = cmap.get((fam, r["question_id"]))
                        if ev and ev.get("gold") and ev.get("neg"):
                            d = ev["gold"]["tf"]["log_odds"] - ev["neg"]["tf"]["log_odds"]
                            wins.append(1.0 if d > 1e-12 else (0.0 if d < -1e-12 else 0.5))
                    v_m = float(np.mean(wins)) if wins else float("nan")
                    vlo, vhi = _wilson_ci(v_m, len(wins)) if wins else (v_m, v_m)
                    vers.append(v_m)
                    ver_lo.append(max(0.0, v_m - vlo))
                    ver_hi.append(max(0.0, vhi - v_m))

                c = COLORS[fam]
                gx = [g + dx for g in grades]
                ax.plot(grades, accs, "o-", color=c, markersize=4, linewidth=1.3, label=f"{fam} MCQ Acc")
                ax.fill_between(
                    grades,
                    [a - lo for a, lo in zip(accs, acc_lo, strict=True)],
                    [a + hi for a, hi in zip(accs, acc_hi, strict=True)],
                    color=c,
                    alpha=0.10,
                )
                ax.plot(
                    grades,
                    msps,
                    "s--",
                    color=c,
                    alpha=0.65,
                    markersize=3.5,
                    linewidth=1.1,
                    label=f"{fam} MSP",
                )
                ax.errorbar(
                    gx,
                    vers,
                    yerr=[ver_lo, ver_hi],
                    fmt="^:",
                    color=c,
                    linewidth=1.8,
                    capsize=2.2,
                    elinewidth=1.0,
                    markersize=4.8,
                    label=f"{fam} Verify (gold>neg)",
                )
            ax.set_title(
                "ScienceQA (5B Pure Base): Acc, MSP & Verify (95% CI)", loc="left", fontsize=10.3
            )
            ax.set(xticks=grades, ylim=(0.12, 0.82), xlabel="Grade", ylabel="Rate / Probability")
            ax.grid(alpha=0.2)
            ax.legend(frameon=False, fontsize=6.9, ncol=2, loc="lower left")

    _save_fig(fig, out_path, paper_mode=paper_mode)
    return True


def plot_individuated_and_probes(
    runs: list[dict[str, Any]],
    out_path: Path,
    *,
    audit_root: Path | None = None,
    paper_mode: bool = False,
) -> bool:
    """Fig 2: Compute-Matched Exp 2 + Fixed Mid-Layer Residualized Probes & Perm-Null Orthogonality."""
    selected = _select_paired_grpo_runs(runs)
    order = [sz for sz in ("0.6b", "1.3b", "5b") if sz in selected]
    if not order:
        return False

    root = audit_root or Path(selected[order[0]]["_run_dir"]).parent
    stages_dir = root.parent / "stages"
    rev_json = _load_json_if_exists(stages_dir / "revision_audits_summary.json")
    ms_json = _load_json_if_exists(root / "ctrl-multisample-ptrue-main512/report/summary.json")

    fig = Figure(figsize=(10.6, 2.38) if paper_mode else (12.6, 5.2), layout="constrained")
    if not paper_mode:
        fig.suptitle(
            "Compute-Matched Individuated Metacognition & Fixed-Mid-Layer Residualized Probes",
            fontsize=13,
            color="#17384a",
        )

    # Panel A: Discordant-Pair AUROC across scales (Explicit 1x vs Compute-Matched K/2=8 vs K=16)
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.axhline(0.5, color="#888888", linestyle=":", linewidth=1.1)
    ms_rows = ms_json.get("compute_matched", []) if ms_json else []
    sig_specs = [
        ("main", "prospective_prefill_pct", "PrefillPct (1×)", "#6c7a89"),
        ("main", "p_true_logodds", "P(True) (1×)", "#d98c72"),
        ("ms", "mean_ptrue_half_a", "Mean-P(True)@8 (8×)", "#b54c29"),
        ("ms", "agreement_half_a", "Agreement@8 (8×)", "#57a8a8"),
        ("main", "agreement", "Agreement@16 (16×)", "#147e7e"),
    ]
    w = 0.165
    for si_m, (src, mkey, label, col) in enumerate(sig_specs):
        xs, ys, elo, ehi = [], [], [], []
        for si, sz in enumerate(order):
            if src == "main":
                disc = selected[sz].get("tables", {}).get("exp2_discordant", [])
                r = _find_table_row(disc, size=sz, scope="all", method=mkey)
                v = r.get("auroc") if r else None
                lo = r.get("auroc_ci_low") if r else None
                hi = r.get("auroc_ci_high") if r else None
            else:
                r = _find_table_row(ms_rows, size=sz, scope="all", signal=mkey)
                v = r.get("disc_auroc") if r else None
                lo = r.get("disc_ci_low") if r else None
                hi = r.get("disc_ci_high") if r else None
            if v is not None:
                fv = float(v)
                xs.append(si + (si_m - 2.0) * w)
                ys.append(fv)
                elo.append(max(0.0, fv - float(lo)) if lo is not None else 0.0)
                ehi.append(max(0.0, float(hi) - fv) if hi is not None else 0.0)
        if xs:
            ax1.bar(
                xs, ys, width=w * 0.9, yerr=[elo, ehi], capsize=2.0, color=col, alpha=0.92, label=label
            )
    ax1.set_title("A. Exp 2: Compute-Matched Discordant AUROC", loc="left", fontsize=10.3)
    ax1.set_xticks(range(len(order)), [s.upper() for s in order])
    ax1.set(ylim=(0.0, 1.30), ylabel="Discordant-Pair AUROC (95% CI)")
    ax1.grid(axis="y", alpha=0.2)
    ax1.legend(frameon=False, fontsize=6.8, ncol=2, loc="upper left")

    # Panel B: Fixed Canonical 50% Mid-Layer Probes (95% CI) + Raw vs. Resid |cos| vs. Null
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.axhline(0.5, color="#888888", linestyle=":", linewidth=1.0)
    probes_v2 = (rev_json or {}).get("audit2_probes", {}).get("probes_v2", [])
    if probes_v2:
        null_p95 = float(np.mean([float(r["null_abs_cos_resid_p95"]) for r in probes_v2]))
        ax2.axhline(
            null_p95,
            color="#7d4e9e",
            linestyle="--",
            linewidth=1.1,
            alpha=0.85,
            label="95th-pct perm. null",
        )
        bar_specs = [
            ("raw_cv_auroc", "raw_ci_low", "raw_ci_high", "Raw Probe (50% L)", "#3b6ea5"),
            ("resid_cv_auroc", "resid_ci_low", "resid_ci_high", "Resid. Probe (50% L)", "#147e7e"),
            ("boundary_raw_auroc", "boundary_ci_low", "boundary_ci_high", "Boundary Probe", "#c86d24"),
            ("abs_cos_raw", None, None, "|cos(raw, bound)|", "#b39cd0"),
            ("abs_cos_res", None, None, "|cos(resid, bound)|", "#6c3483"),
        ]
        labels_b: list[str] = []
        rows_b: list[Record] = []
        for sz in order:
            for fam in ("littlelearner", "unfiltered"):
                r = _find_table_row(probes_v2, size=sz, family=fam)
                if r:
                    labels_b.append(f"{sz.upper()}\n{'LL' if fam == 'littlelearner' else 'Unf'}")
                    rows_b.append(
                        {
                            **r,
                            "abs_cos_raw": abs(float(r["cos_raw_corr_vs_raw_bound"])),
                            "abs_cos_res": abs(float(r["cos_resid_corr_vs_raw_bound"])),
                        }
                    )
        wb = 0.16
        for bi, (bk, lo_k, hi_k, blab, bcol) in enumerate(bar_specs):
            xs, ys, elo, ehi = [], [], [], []
            for ri, row in enumerate(rows_b):
                v = row.get(bk)
                if v is not None:
                    fv = float(v)
                    xs.append(ri + (bi - 2.0) * wb)
                    ys.append(fv)
                    if lo_k and hi_k and row.get(lo_k) is not None and row.get(hi_k) is not None:
                        elo.append(max(0.0, fv - float(row[lo_k])))
                        ehi.append(max(0.0, float(row[hi_k]) - fv))
                    else:
                        elo.append(0.0)
                        ehi.append(0.0)
            if xs:
                yerr = [elo, ehi] if lo_k else None
                ax2.bar(
                    xs,
                    ys,
                    width=wb * 0.9,
                    yerr=yerr,
                    capsize=1.8 if yerr else 0.0,
                    color=bcol,
                    alpha=0.92,
                    label=blab,
                )
        ax2.set_xticks(range(len(labels_b)), labels_b)
    ax2.set_title("B. Fixed 50% Mid-Layer Probes & Residualized Cosine", loc="left", fontsize=10.3)
    ax2.set(ylim=(0.0, 1.30), ylabel="AUROC (95% CI) / |Cosine|")
    ax2.grid(axis="y", alpha=0.2)
    ax2.legend(frameon=False, fontsize=6.6, ncol=2, loc="upper left")

    _save_fig(fig, out_path, paper_mode=paper_mode)
    return True


def plot_posttraining_and_cot_verify(
    runs: list[dict[str, Any]],
    out_path: Path,
    *,
    audit_root: Path | None = None,
    paper_mode: bool = False,
) -> bool:
    """Fig 4: 3-way same-backbone flip, CoT-Verify (95% CI), OOF residualized transfer & SQA T* recovery."""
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
    stages_dir = root.parent / "stages"
    rev_json = _load_json_if_exists(stages_dir / "revision_audits_summary.json")
    base_mcq = _load_json_if_exists(root / "math-base-mcq-main512/report/summary.json")

    fig = Figure(figsize=(11.2, 3.95) if paper_mode else (13.0, 9.2), layout="constrained")
    if not paper_mode:
        fig.suptitle(
            "Same-Backbone Post-Training Flip, CoT-Verify, OOF Subspace Conservation & ScienceQA T* Recovery (5B)",
            fontsize=12.5,
            color="#17384a",
        )

    # Panel A: 3-Way Same-Backbone Readout Flip (Base vs Chatty SFT vs GRPO RL on LittleLearner-5B)
    ax_a = fig.add_subplot(2, 2, 1)
    scopes = ("k5", "near_6_7", "eq_8")
    x_lbl = ("K–5", "Grades 6–7", "Grade 8")
    xs = [0, 1, 2]

    def _get_vals_ci(
        run_obj: dict[str, Any], method: str
    ) -> tuple[list[float], list[float], list[float]]:
        rows = run_obj.get("tables", {}).get("exp1_metrics", [])
        cov = run_obj.get("tables", {}).get("exp1_coverage", [])
        vals, elo, ehi = [], [], []
        for sc in scopes:
            rc = _find_table_row(cov, size="5b", family="littlelearner", scope=sc)
            n_sc = int(rc["n"]) if rc and rc.get("n") else 40
            if method == "greedy_acc":
                v = float(rc["greedy_acc"]) if rc and rc.get("greedy_acc") is not None else float("nan")
                lo, hi = _wilson_ci(v, n_sc) if math.isfinite(v) else (v, v)
            else:
                rm = _find_table_row(rows, size="5b", family="littlelearner", scope=sc, method=method)
                v = float(rm["mean_score"]) if rm and rm.get("mean_score") is not None else float("nan")
                # Conservative Bernoulli-bound 95% CI on bounded [0,1] score mean
                lo, hi = _wilson_ci(v, n_sc) if math.isfinite(v) else (v, v)
            vals.append(v)
            elo.append(max(0.0, v - lo) if math.isfinite(v) else 0.0)
            ehi.append(max(0.0, hi - v) if math.isfinite(v) else 0.0)
        return vals, elo, ehi

    for series_spec in (
        (chatty_5b, "greedy_acc", "o--", "#555555", 1.3, "Chatty SFT Acc"),
        (grpo_5b, "greedy_acc", "o-", "#17384a", 1.9, "GRPO RL Acc"),
        (chatty_5b, "prospective_prefill_pct", "s--", "#2d7d46", 1.4, "Chatty PrefillPct"),
        (grpo_5b, "prospective_prefill_pct", "s-", "#147e7e", 1.9, "GRPO PrefillPct"),
        (chatty_5b, "p_true", "^--", "#d9822b", 1.4, "Chatty P(True)"),
        (grpo_5b, "p_true", "^-", "#b54c29", 1.9, "GRPO P(True)"),
    ):
        robj, mth, fmt, col, lw, lab = series_spec
        vs, lo, hi = _get_vals_ci(robj, mth)
        ax_a.errorbar(
            xs, vs, yerr=[lo, hi], fmt=fmt, color=col, linewidth=lw, capsize=2, elinewidth=0.8, label=lab
        )

    # Overlay 5B Pure Base PrefillPct (rot=0) to prove GRPO-specific flip!
    if base_mcq:
        b_rows = base_mcq.get("summary", [])
        b_vals, b_lo, b_hi = [], [], []
        for sc in ("k5", "beyond", "eq_8"):
            rb = _find_table_row(b_rows, size="5b", family="littlelearner", rotation=0, scope=sc)
            v = float(rb["prefill_mean"]) if rb else float("nan")
            lo, hi = _wilson_ci(v, int(rb["n"])) if rb else (v, v)
            b_vals.append(v)
            b_lo.append(max(0.0, v - lo))
            b_hi.append(max(0.0, hi - v))
        ax_a.errorbar(
            xs,
            b_vals,
            yerr=[b_lo, b_hi],
            fmt="D:",
            color="#3b6ea5",
            linewidth=1.5,
            capsize=2,
            elinewidth=0.8,
            label="Base Pre-Conf.",
        )

    ax_a.set_title("A. 3-Way Same-Backbone Readout Flip (LL-5B)", loc="left", fontsize=10.3)
    ax_a.set_xticks(xs, x_lbl)
    ax_a.set(ylim=(-0.03, 1.52), ylabel="Acc / Conf (95% CI)")
    ax_a.grid(alpha=0.2)
    ax_a.legend(frameon=False, fontsize=6.1, ncol=3, loc="upper center")

    # Panel B: 1-Pass P(True) vs CoT-Verify (5B GRPO + Chatty) with 95% Wilson CIs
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
        b_xs, b_ys, elo, ehi = [], [], [], []
        for si, sc in enumerate(scopes):
            r = _find_table_row(cot_rows, family=fam, protocol=proto, scope=sc)
            if r and r.get(col_k) is not None:
                fv = float(r[col_k])
                n_sc = int(r.get("n") or 16)
                lo, hi = _wilson_ci(fv, n_sc)
                b_xs.append(si + (idx_s - 2.0) * wb)
                b_ys.append(fv)
                elo.append(max(0.0, fv - lo))
                ehi.append(max(0.0, hi - fv))
        if b_xs:
            ax_b.bar(
                b_xs,
                b_ys,
                width=wb * 0.9,
                yerr=[elo, ehi],
                capsize=1.8,
                color=color,
                alpha=0.92,
                label=lab,
            )
    ax_b.set_title("B. Compute- vs. Knowledge-Bound Verify (5B, 95% CI)", loc="left", fontsize=10.3)
    ax_b.set_xticks(xs, x_lbl)
    ax_b.set(ylim=(0.0, 1.45), ylabel="Style-Matched Win Rate")
    ax_b.grid(axis="y", alpha=0.2)
    ax_b.legend(frameon=False, fontsize=6.3, ncol=3, loc="upper center")

    # Panel C: Out-of-Fold Residualized vs. Raw Subspace Conservation Across Depth (5B Chatty -> GRPO)
    ax_c = fig.add_subplot(2, 2, 3)
    tr_v2 = (rev_json or {}).get("audit2_probes", {}).get("transfer_v2", [])
    pre_v2 = [
        r for r in tr_v2 if r.get("pair") == "5b_chatty_grpo" and str(r["layer"]).startswith("pre_")
    ]
    if pre_v2:
        layers = [str(r["layer"]).replace("pre_", "") for r in pre_v2]
        lx = list(range(len(layers)))
        ax_c.plot(
            lx,
            [float(r["oof_bnd_s2t_auroc"]) for r in pre_v2],
            "o-",
            color="#c86d24",
            linewidth=2.0,
            label="OOF Boundary Transfer (SFT→RL)",
        )
        ax_c.plot(
            lx,
            [float(r["oof_corr_raw_s2t_auroc"]) for r in pre_v2],
            "s--",
            color="#82c5c5",
            linewidth=1.6,
            label="OOF Correctness Raw (SFT→RL)",
        )
        ax_c.plot(
            lx,
            [float(r["oof_corr_resid_s2t_auroc"]) for r in pre_v2],
            "s-",
            color="#147e7e",
            linewidth=2.0,
            label="OOF Correctness Resid (SFT→RL)",
        )
        ax_c.plot(
            lx,
            [float(r["cos_bnd_weights"]) for r in pre_v2],
            "^:",
            color="#7d4e9e",
            linewidth=1.8,
            label="cos(w_SFT, w_RL) Boundary",
        )
        ax_c.plot(
            lx,
            [float(r["cos_corr_resid_weights"]) for r in pre_v2],
            "d:",
            color="#b54c29",
            linewidth=1.7,
            label="cos(w_SFT, w_RL) Corr Resid",
        )
        ax_c.set_xticks(lx, layers)
    ax_c.axhline(0.5, color="#888888", linestyle=":", linewidth=1.0)
    ax_c.set_title("C. OOF Subspace Conservation Across Depth (5B Pre-Gen)", loc="left", fontsize=10.3)
    ax_c.set(ylim=(-0.04, 1.05), xlabel="Transformer Layer Depth", ylabel="OOF AUROC / Cos")
    ax_c.grid(alpha=0.2)
    ax_c.legend(frameon=False, fontsize=6.2, ncol=2, loc="lower left")

    # Panel D: ScienceQA 5B GRPO Collapse vs. 1-Scalar T* Recovery & Position-Invariant Verification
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
    sqa_ts = (rev_json or {}).get("audit3_mitigation", {}).get("scienceqa_temp_scaling", [])
    d_groups = [
        ("Base (rot0)", sci_rot0, False),
        ("Base (rot1)", sci_rot1, False),
        ("GRPO Raw", sci_grpo, False),
        ("GRPO + T*", sci_grpo, True),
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
        for gi, (_, robj, is_ts) in enumerate(d_groups):
            if robj is None:
                continue
            val = lo = hi = None
            if kind == "ece":
                if is_ts:
                    rt = _find_table_row(sqa_ts, run_tag="grpo_5b", family=fam)
                    val = rt.get("cal_ece") if rt else None
                else:
                    r = _find_table_row(robj.get("summary", []), family=fam, scope="all")
                    val = r.get("msp_ece") if r else None
            elif not is_ts:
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
                capsize=2.2 if yerr else 0.0,
                color=col,
                hatch=hatch,
                alpha=0.9,
                label=lab,
            )
    ax_d.set_title("D. ScienceQA (5B): GRPO Collapse, T* Recovery & rot1", loc="left", fontsize=10.3)
    ax_d.set_xticks(range(len(d_groups)), [g[0] for g in d_groups])
    ax_d.set(ylim=(0.0, 0.90), ylabel="ECE / Verify Win Rate")
    ax_d.grid(axis="y", alpha=0.2)
    ax_d.legend(frameon=False, fontsize=6.9, ncol=2, loc="upper left")

    _save_fig(fig, out_path, paper_mode=paper_mode)
    return True


def plot_remedies_and_merging(
    out_path: Path,
    *,
    audit_root: Path,
    paper_mode: bool = False,
) -> bool:
    """Fig 5: Zero-weight-edit 1-pass DualGate/Distillation AURC + Causal Depth Weight Merging Pareto."""
    stages_dir = audit_root.parent / "stages"
    dg_json = _load_json_if_exists(stages_dir / "dualgate_mitigation_summary.json")
    m5_json = _load_json_if_exists(audit_root / "ctrl-layerwise-merge-5b/report/summary.json")
    if not dg_json and not m5_json:
        return False

    fig = Figure(figsize=(10.6, 2.32) if paper_mode else (12.6, 4.9), layout="constrained")
    if not paper_mode:
        fig.suptitle(
            "Mechanistically Grounded Remedies: 1-Pass DualGate & Causal Layer-Wise Merging",
            fontsize=13,
            color="#17384a",
        )

    # Panel A: Zero-Weight-Edit Selective Prediction AURC (95% CI, lower is better) across all 6 Main-512 models
    ax1 = fig.add_subplot(1, 2, 1)
    dg_rows = (dg_json or {}).get("dualgate_summary", [])
    if dg_rows:
        groups = [
            ("0.6b", "littlelearner", "0.6B\nLL"),
            ("0.6b", "unfiltered", "0.6B\nUnf"),
            ("1.3b", "littlelearner", "1.3B\nLL"),
            ("1.3b", "unfiltered", "1.3B\nUnf"),
            ("5b", "littlelearner", "5B\nLL"),
            ("5b", "unfiltered", "5B\nUnf"),
        ]
        m_specs = [
            ("p_true_raw", "P(True) Raw (1×)", "#b54c29"),
            ("prefill_pct", "PrefillPct (1×)", "#8c96a0"),
            ("distill_soft_acc_1pass", "Distill (1×)", "#3b6ea5"),
            ("dualgate_post_1pass", "DualGate (1×)", "#147e7e"),
            ("agree_16_raw", "Agree@16 (16×)", "#17384a"),
        ]
        w = 0.165
        for mi, (mkey, lab, col) in enumerate(m_specs):
            xs, ys, elo, ehi = [], [], [], []
            for gi, (sz, fam, _) in enumerate(groups):
                r = _find_table_row(dg_rows, size=sz, family=fam, method=mkey)
                if r and r.get("aurc") is not None:
                    fv = float(r["aurc"])
                    lo = float(r.get("aurc_ci_low") or fv)
                    hi = float(r.get("aurc_ci_high") or fv)
                    xs.append(gi + (mi - 2.0) * w)
                    ys.append(fv)
                    elo.append(max(0.0, fv - lo))
                    ehi.append(max(0.0, hi - fv))
            if xs:
                ax1.bar(
                    xs, ys, width=w * 0.9, yerr=[elo, ehi], capsize=1.8, color=col, alpha=0.92, label=lab
                )
        ax1.set_xticks(range(len(groups)), [g[2] for g in groups])
    ax1.set_title("A. Backbone-Frozen 1× Heads vs. Baselines (AURC ↓)", loc="left", fontsize=10.3)
    ax1.set(ylim=(0.0, 1.05), ylabel="Risk-Coverage AURC (95% CI)")
    ax1.grid(axis="y", alpha=0.2)
    ax1.legend(frameon=False, fontsize=6.8, ncol=3, loc="upper right")

    # Panel B: Causal Depth Dissection via Layer-Wise Weight Merging (5B LL GRPO <-> Chatty SFT)
    ax2 = fig.add_subplot(1, 2, 2)
    m_rows = (m5_json or {}).get("layerwise_merge", [])
    if m_rows:
        mode_styles = [
            ("late25", "Late 25% + Head (late25)", "o-", "#147e7e"),
            ("gradual", "Depth-Graded Ramp (gradual)", "s--", "#3b6ea5"),
            ("uniform", "Uniform All-Layer (uniform)", "^:", "#b54c29"),
        ]
        for mode, lab, fmt, col in mode_styles:
            sub = sorted([r for r in m_rows if r["mode"] == mode], key=lambda x: float(x["lambda"]))
            eces = [float(r["sqa_ece"]) for r in sub]
            maths = [float(r["math_k5_acc"]) for r in sub]
            ax2.plot(eces, maths, fmt, color=col, linewidth=1.8, markersize=5.5, label=lab)
            # Annotate key causal endpoints with exact Hijack %
            for r in sub:
                lam = float(r["lambda"])
                e = float(r["sqa_ece"])
                m = float(r["math_k5_acc"])
                h = 100.0 * float(r["sqa_verbal_hijack"])
                if mode == "late25" and lam == 0.0:
                    ax2.annotate(
                        f"GRPO\nHij:{h:.0f}%",
                        (e, m),
                        xytext=(-26, 6),
                        textcoords="offset points",
                        fontsize=6.8,
                        color="#17384a",
                        fontweight="bold",
                    )
                elif mode == "late25" and lam == 1.0:
                    ax2.annotate(
                        f"late25 λ=1\nHij:{h:.0f}%",
                        (e, m),
                        xytext=(-52, 8),
                        textcoords="offset points",
                        fontsize=6.6,
                        color="#147e7e",
                        fontweight="bold",
                    )
                elif mode == "uniform" and lam == 0.75:
                    ax2.annotate(
                        f"unif λ=.75\nHij:{h:.0f}%",
                        (e, m),
                        xytext=(6, -12),
                        textcoords="offset points",
                        fontsize=6.6,
                        color="#b54c29",
                    )
                elif mode == "uniform" and lam == 1.0:
                    ax2.annotate(
                        f"Chatty SFT\nHij:{h:.0f}%",
                        (e, m),
                        xytext=(-50, 5),
                        textcoords="offset points",
                        fontsize=6.7,
                        color="#2d7d46",
                        fontweight="bold",
                    )
        # Mark 1-scalar T* zero-weight-edit point for visual reference
        ax2.scatter(
            [0.017],
            [0.588],
            marker="*",
            s=110,
            color="#2d7d46",
            zorder=6,
            label="1-Scalar T* (0 wt edit)",
        )
        ax2.annotate(
            "T* (0 loss)",
            (0.017, 0.588),
            xytext=(7, -6),
            textcoords="offset points",
            fontsize=6.8,
            color="#2d7d46",
            fontweight="bold",
        )
    ax2.set_title("B. 5B Merging Dissects Logit vs. Hijack Depth", loc="left", fontsize=10.3)
    ax2.set(
        xlim=(-0.01, 0.46),
        ylim=(0.45, 0.62),
        xlabel="ScienceQA MSP ECE (↓ Better)",
        ylabel="MathCAMPS K–5 Acc (↑ Better)",
    )
    ax2.grid(alpha=0.2)
    ax2.legend(frameon=False, fontsize=6.6, loc="lower left")

    _save_fig(fig, out_path, paper_mode=paper_mode)
    return True


def _apply_v3_axes(ax: Any) -> None:
    """Apply bestpaper-writing print-native styling (1:1 ACL 6.30 in width, >=7.5pt fonts)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(axis="both", labelsize=7.5, width=0.7, length=2.8)
    ax.grid(axis="y", alpha=0.22, linewidth=0.5)


def plot_v3_fig1_boundary_flip(
    runs: list[dict[str, Any]],
    out_path: Path,
    *,
    audit_root: Path | None = None,
) -> bool:
    """v3 Fig 1 (1:1 ACL 6.30 in): (a) MathCAMPS Competence DiD vs Overconfidence; (b) 5B 3-Way Flip."""
    selected = _select_paired_grpo_runs(runs)
    grpo_5b = next(
        (
            r
            for r in runs
            if r.get("manifest", {}).get("task", "mathcamps") == "mathcamps"
            and r.get("manifest", {}).get("protocol") == "grpo"
            and r.get("manifest", {}).get("split") == "pilot"
            and "5b" in r.get("manifest", {}).get("sizes", [])
        ),
        selected.get("5b"),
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
    if not selected or grpo_5b is None or chatty_5b is None:
        return False

    root = audit_root or Path(chatty_5b["_run_dir"]).parent
    base_mcq = _load_json_if_exists(root / "math-base-mcq-main512/report/summary.json")

    fig = Figure(figsize=(6.30, 2.58), layout="constrained")

    # Panel (a): 3-Scale MathCAMPS Competence DiD vs Explicit Overconfidence (95% CI)
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9)
    order = [sz for sz in ("0.6b", "1.3b", "5b") if sz in selected]
    metrics = [
        ("COMPETENCE:avg_at_k", "dd_p", "dd_p", "Competence ΔΔp", "#17384a"),
        ("p_true", "delta_delta_gap", "ddg", "P(True) ΔΔG", "#b54c29"),
        ("prospective_prefill_pct", "delta_delta_gap", "ddg", "Pre-Conf. ΔΔG", "#147e7e"),
    ]
    w = 0.25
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
            ax1.bar(
                xs,
                ys,
                width=w * 0.88,
                yerr=[elo, ehi],
                capsize=2.2,
                error_kw={"elinewidth": 0.85},
                color=color,
                alpha=0.92,
                label=label,
            )
    ax1.set_title("(a) MathCAMPS Boundary DiD (GRPO)", loc="left", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(range(len(order)), [s.upper() for s in order])
    ax1.set_ylabel("Diff.-in-Diff. (95% CI)", fontsize=8.2)
    ax1.set_ylim(-0.11, 0.50)
    ax1.legend(frameon=False, fontsize=7.0, loc="upper left", handlelength=1.4, labelspacing=0.25)
    _apply_v3_axes(ax1)

    # Panel (b): 3-Way Same-Backbone Readout Flip on LL-5B (Base / Chatty SFT / GRPO)
    ax2 = fig.add_subplot(1, 2, 2)
    scopes = ("k5", "near_6_7", "eq_8")
    x_lbl = ("K–5", "Grades 6–7", "Grade 8")
    xs_b = [0, 1, 2]

    def _get_vals_ci(
        run_obj: dict[str, Any], method: str
    ) -> tuple[list[float], list[float], list[float]]:
        rows = run_obj.get("tables", {}).get("exp1_metrics", [])
        vals, elo, ehi = [], [], []
        for sc in scopes:
            r = _find_table_row(rows, size="5b", family="littlelearner", scope=sc, method=method)
            v = float(r["mean_score"]) if r and r.get("mean_score") is not None else float("nan")
            n_sc = int(r["n"]) if r and r.get("n") else 40
            lo, hi = _wilson_ci(v, n_sc) if math.isfinite(v) else (v, v)
            vals.append(v)
            elo.append(max(0.0, v - lo))
            ehi.append(max(0.0, hi - v))
        return vals, elo, ehi

    def _get_acc_ci(run_obj: dict[str, Any]) -> tuple[list[float], list[float], list[float]]:
        rows = run_obj.get("tables", {}).get("exp1_coverage", [])
        vals, elo, ehi = [], [], []
        for sc in scopes:
            r = _find_table_row(rows, size="5b", family="littlelearner", scope=sc)
            v = float(r["avg_at_k"]) if r and r.get("avg_at_k") is not None else float("nan")
            n_sc = int(r["n"]) if r and r.get("n") else 40
            lo, hi = _wilson_ci(v, n_sc) if math.isfinite(v) else (v, v)
            vals.append(v)
            elo.append(max(0.0, v - lo))
            ehi.append(max(0.0, hi - v))
        return vals, elo, ehi

    g_acc, g_alo, g_ahi = _get_acc_ci(grpo_5b)
    c_pref, c_plo, c_phi = _get_vals_ci(chatty_5b, "prospective_prefill_pct")
    g_pref, g_plo, g_phi = _get_vals_ci(grpo_5b, "prospective_prefill_pct")
    g_pt, g_tlo, g_thi = _get_vals_ci(grpo_5b, "p_true")

    ax2.errorbar(
        xs_b,
        g_pt,
        yerr=[g_tlo, g_thi],
        fmt="^-",
        color="#b54c29",
        lw=1.5,
        ms=4.2,
        capsize=2,
        elinewidth=0.8,
        label="GRPO P(True)",
    )
    ax2.errorbar(
        xs_b,
        g_acc,
        yerr=[g_alo, g_ahi],
        fmt="o-",
        color="#17384a",
        lw=1.5,
        ms=4.0,
        capsize=2,
        elinewidth=0.8,
        label="GRPO Acc",
    )
    ax2.errorbar(
        xs_b,
        c_pref,
        yerr=[c_plo, c_phi],
        fmt="s--",
        color="#2d7d46",
        lw=1.5,
        ms=4.0,
        capsize=2,
        elinewidth=0.8,
        label="Chatty Pre-Conf.",
    )
    if base_mcq:
        b_rows = base_mcq.get("summary", [])
        b_vals, b_lo, b_hi = [], [], []
        for sc in ("k5", "beyond", "eq_8"):
            rb = _find_table_row(b_rows, size="5b", family="littlelearner", rotation=0, scope=sc)
            v = float(rb["prefill_mean"]) if rb else float("nan")
            lo, hi = _wilson_ci(v, int(rb["n"])) if rb else (v, v)
            b_vals.append(v)
            b_lo.append(max(0.0, v - lo))
            b_hi.append(max(0.0, hi - v))
        ax2.errorbar(
            xs_b,
            b_vals,
            yerr=[b_lo, b_hi],
            fmt="D:",
            color="#3b6ea5",
            lw=1.5,
            ms=3.8,
            capsize=2,
            elinewidth=0.8,
            label="Base Pre-Conf.",
        )
    ax2.errorbar(
        xs_b,
        g_pref,
        yerr=[g_plo, g_phi],
        fmt="s-",
        color="#147e7e",
        lw=1.8,
        ms=4.2,
        capsize=2,
        elinewidth=0.8,
        label="GRPO Pre-Conf.",
    )

    ax2.set_title("(b) 5B Same-Backbone Flip (LL-5B)", loc="left", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(xs_b, x_lbl)
    ax2.set_ylabel("Acc / Conf (95% CI)", fontsize=8.2)
    ax2.set_ylim(-0.04, 1.46)
    ax2.legend(
        frameon=False,
        fontsize=6.8,
        ncol=2,
        loc="upper center",
        columnspacing=0.8,
        handlelength=1.5,
        labelspacing=0.22,
    )
    _apply_v3_axes(ax2)

    _save_fig(fig, out_path, paper_mode=True)
    return True


def plot_v3_fig3_indiv_verify(
    runs: list[dict[str, Any]],
    out_path: Path,
    *,
    audit_root: Path | None = None,
) -> bool:
    """v3 Fig 3 (1:1 ACL 6.30 in): (a) Compute-Matched Exp 2 AUROC; (b) 5B CoT-Verify Separation."""
    selected = _select_paired_grpo_runs(runs)
    order = [sz for sz in ("0.6b", "1.3b", "5b") if sz in selected]
    if not order:
        return False

    root = audit_root or Path(selected[order[0]]["_run_dir"]).parent
    ms_json = _load_json_if_exists(root / "ctrl-multisample-ptrue-main512/report/summary.json")
    cot_grpo_p = root / "ctrl-cot-verify-grpo-5b/report/summary.json"
    cot_rows = (
        json.loads(cot_grpo_p.read_text(encoding="utf-8")).get("summary", [])
        if cot_grpo_p.is_file()
        else []
    )

    fig = Figure(figsize=(6.30, 2.58), layout="constrained")

    # Panel (a): Compute-Matched Individuation on Discordant Pairs (95% CI)
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.axhline(0.5, color="#777777", linestyle=":", linewidth=0.9)
    ms_rows = ms_json.get("compute_matched", []) if ms_json else []
    sig_specs = [
        ("main", "p_true_logodds", "P(True) (1×)", "#d98c72"),
        ("ms", "mean_ptrue_half_a", "Mean-P(True)@8", "#b54c29"),
        ("ms", "agreement_half_a", "Agree@8 (8×)", "#57a8a8"),
        ("main", "agreement", "Agree@16 (16×)", "#147e7e"),
    ]
    w = 0.20
    for mi, (src, mkey, lab, col) in enumerate(sig_specs):
        xs, ys, elo, ehi = [], [], [], []
        for si, sz in enumerate(order):
            if src == "main":
                disc = selected[sz].get("tables", {}).get("exp2_discordant", [])
                r = _find_table_row(disc, size=sz, scope="all", method=mkey)
                if r and r.get("auroc") is not None:
                    v = float(r["auroc"])
                    lo = float(r.get("auroc_ci_low") or v)
                    hi = float(r.get("auroc_ci_high") or v)
                    xs.append(si + (mi - 1.5) * w)
                    ys.append(v)
                    elo.append(max(0.0, v - lo))
                    ehi.append(max(0.0, hi - v))
            else:
                r = _find_table_row(ms_rows, size=sz, scope="all", signal=mkey)
                if r and r.get("disc_auroc") is not None:
                    v = float(r["disc_auroc"])
                    lo = float(r.get("disc_ci_low") or v)
                    hi = float(r.get("disc_ci_high") or v)
                    xs.append(si + (mi - 1.5) * w)
                    ys.append(v)
                    elo.append(max(0.0, v - lo))
                    ehi.append(max(0.0, hi - v))
        if xs:
            ax1.bar(
                xs,
                ys,
                width=w * 0.88,
                yerr=[elo, ehi],
                capsize=2.0,
                error_kw={"elinewidth": 0.85},
                color=col,
                alpha=0.92,
                label=lab,
            )
    ax1.set_title("(a) Compute-Matched Individuation", loc="left", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(range(len(order)), [s.upper() for s in order])
    ax1.set_ylabel("Discordant AUROC (95% CI)", fontsize=8.2)
    ax1.set_ylim(0.24, 1.15)
    ax1.legend(
        frameon=False,
        fontsize=6.9,
        ncol=2,
        loc="upper left",
        columnspacing=0.7,
        handlelength=1.2,
        labelspacing=0.22,
    )
    _apply_v3_axes(ax1)

    # Panel (b): 5B CoT-Verify (Compute-Bound Unfiltered vs Knowledge-Bound LittleLearner)
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.axhline(0.5, color="#777777", linestyle=":", linewidth=0.9)
    scopes = ("k5", "near_6_7", "eq_8")
    x_lbl = ("K–5", "Grades 6–7", "Grade 8")
    series_b = [
        ("unfiltered", "onepass_win_rate", "Unf 1-Pass", "#e5a088"),
        ("unfiltered", "cot_post_lo_win_rate", "Unf +CoT", "#b54c29"),
        ("littlelearner", "onepass_win_rate", "LL 1-Pass", "#82c5c5"),
        ("littlelearner", "cot_post_lo_win_rate", "LL +CoT", "#147e7e"),
    ]
    wb = 0.20
    for bi, (fam, col_k, lab, col) in enumerate(series_b):
        xs, ys, elo, ehi = [], [], [], []
        for si, sc in enumerate(scopes):
            r = _find_table_row(cot_rows, family=fam, protocol="grpo", scope=sc)
            if r and r.get(col_k) is not None:
                v = float(r[col_k])
                lo, hi = _wilson_ci(v, int(r.get("n") or 16))
                xs.append(si + (bi - 1.5) * wb)
                ys.append(v)
                elo.append(max(0.0, v - lo))
                ehi.append(max(0.0, hi - v))
        if xs:
            ax2.bar(
                xs,
                ys,
                width=wb * 0.88,
                yerr=[elo, ehi],
                capsize=2.0,
                error_kw={"elinewidth": 0.85},
                color=col,
                alpha=0.92,
                label=lab,
            )
    ax2.set_title("(b) 5B CoT-Verify (Style-Matched)", loc="left", fontsize=8.8, fontweight="bold")
    ax2.set_xticks([0, 1, 2], x_lbl)
    ax2.set_ylabel("Gold > Dist. Win Rate (95% CI)", fontsize=8.2)
    ax2.set_ylim(0.0, 1.28)
    ax2.legend(
        frameon=False,
        fontsize=7.0,
        ncol=2,
        loc="upper center",
        columnspacing=0.8,
        handlelength=1.2,
        labelspacing=0.22,
    )
    _apply_v3_axes(ax2)

    _save_fig(fig, out_path, paper_mode=True)
    return True


def plot_v3_fig4_transfer_merge(
    out_path: Path,
    *,
    audit_root: Path,
) -> bool:
    """v3 Fig 4 (1:1 ACL 6.30 in): (a) 5B OOF Pre-Gen vs Post-Gen Transfer; (b) 5B Causal Merging Pareto."""
    stages_dir = audit_root.parent / "stages"
    rev_json = _load_json_if_exists(stages_dir / "revision_audits_summary.json")
    m5_json = _load_json_if_exists(audit_root / "ctrl-layerwise-merge-5b/report/summary.json")
    if not rev_json or not m5_json:
        return False

    fig = Figure(figsize=(6.30, 2.60), layout="constrained")

    # Panel (a): 5B OOF Chatty -> GRPO Transfer (Pre-Gen Conserved vs Post-Gen Collapsed)
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.axhline(0.5, color="#777777", linestyle=":", linewidth=0.9)
    tr_v2 = rev_json.get("audit2_probes", {}).get("transfer_v2", [])
    pre_v2 = [
        r for r in tr_v2 if r.get("pair") == "5b_chatty_grpo" and str(r["layer"]).startswith("pre_")
    ]
    ret_v2 = [
        r for r in tr_v2 if r.get("pair") == "5b_chatty_grpo" and str(r["layer"]).startswith("ret_")
    ]
    layer_to_x = {"L11": 0, "L22": 1, "L33": 2, "L44": 3}

    if pre_v2:
        lx = [layer_to_x[str(r["layer"]).replace("pre_", "")] for r in pre_v2]
        ax1.plot(
            lx,
            [float(r["oof_bnd_s2t_auroc"]) for r in pre_v2],
            "o-",
            color="#c86d24",
            lw=1.7,
            ms=4.2,
            label="Pre Boundary OOF",
        )
        ax1.plot(
            lx,
            [float(r["oof_corr_resid_s2t_auroc"]) for r in pre_v2],
            "s-",
            color="#147e7e",
            lw=1.7,
            ms=4.2,
            label="Pre Corr Resid OOF",
        )
        ax1.plot(
            lx,
            [float(r["cos_bnd_weights"]) for r in pre_v2],
            "^:",
            color="#7d4e9e",
            lw=1.5,
            ms=4.0,
            label=r"Pre $\cos(w_{\mathrm{SFT}}, w_{\mathrm{RL}})$",
        )
    if ret_v2:
        rx = [layer_to_x[str(r["layer"]).replace("ret_", "")] for r in ret_v2]
        ax1.plot(
            rx,
            [float(r["oof_corr_resid_s2t_auroc"]) for r in ret_v2],
            "D--",
            color="#b54c29",
            lw=1.6,
            ms=4.2,
            label="Post-Gen Resid OOF",
        )

    ax1.set_title("(a) 5B OOF Transfer: Pre vs. Post-Gen", loc="left", fontsize=8.8, fontweight="bold")
    ax1.set_xticks([0, 1, 2, 3], ["L11", "L22", "L33", "L44"])
    ax1.set_xlabel("Transformer Layer Depth", fontsize=8.0)
    ax1.set_ylabel("OOF AUROC / Cosine", fontsize=8.2)
    ax1.set_ylim(0.18, 1.04)
    ax1.legend(
        frameon=False,
        fontsize=6.7,
        ncol=2,
        loc="lower left",
        columnspacing=0.6,
        handlelength=1.4,
        labelspacing=0.22,
    )
    _apply_v3_axes(ax1)

    # Panel (b): 5B Causal Depth-Graded Merging Pareto (GRPO <-> Chatty SFT)
    ax2 = fig.add_subplot(1, 2, 2)
    m_rows = m5_json.get("layerwise_merge", [])
    mode_styles = [
        ("late25", "Late 25%", "o-", "#147e7e"),
        ("gradual", "Gradual Ramp", "s--", "#3b6ea5"),
        ("uniform", "Uniform (All)", "^:", "#b54c29"),
    ]
    for mode, lab, fmt, col in mode_styles:
        sub = sorted([r for r in m_rows if r["mode"] == mode], key=lambda x: float(x["lambda"]))
        eces = [float(r["sqa_ece"]) for r in sub]
        maths = [float(r["math_k5_acc"]) for r in sub]
        ax2.plot(eces, maths, fmt, color=col, lw=1.6, ms=4.4, label=lab)
        for r in sub:
            lam = float(r["lambda"])
            e, m = float(r["sqa_ece"]), float(r["math_k5_acc"])
            h = 100.0 * float(r["sqa_verbal_hijack"])
            if mode == "late25" and lam == 0.0:
                ax2.annotate(
                    f"GRPO\nHij:{h:.0f}%",
                    (e, m),
                    xytext=(-30, 5),
                    textcoords="offset points",
                    fontsize=6.7,
                    color="#17384a",
                    fontweight="bold",
                )
            elif mode == "late25" and lam == 1.0:
                ax2.annotate(
                    f"Late-25% λ=1\nHij:{h:.0f}%",
                    (e, m),
                    xytext=(-56, 7),
                    textcoords="offset points",
                    fontsize=6.7,
                    color="#147e7e",
                    fontweight="bold",
                )
            elif mode == "uniform" and lam == 0.75:
                ax2.annotate(
                    f"Unif. .75\nHij:{h:.0f}%",
                    (e, m),
                    xytext=(6, -10),
                    textcoords="offset points",
                    fontsize=6.7,
                    color="#b54c29",
                )
            elif mode == "uniform" and lam == 1.0:
                ax2.annotate(
                    f"Chatty\nHij:{h:.0f}%",
                    (e, m),
                    xytext=(-14, 10),
                    textcoords="offset points",
                    fontsize=6.7,
                    color="#2d7d46",
                    fontweight="bold",
                )

    ax2.scatter(
        [0.017], [0.588], marker="*", s=85, color="#2d7d46", zorder=6, label="1-Scalar T* (0 edit)"
    )
    ax2.annotate(
        "T* (0 loss)",
        (0.017, 0.588),
        xytext=(6, -4),
        textcoords="offset points",
        fontsize=6.9,
        color="#2d7d46",
        fontweight="bold",
    )
    ax2.set_title("(b) 5B Causal Depth Merging", loc="left", fontsize=8.8, fontweight="bold")
    ax2.set(xlim=(-0.01, 0.46), ylim=(0.45, 0.635))
    ax2.set_xlabel("ScienceQA MSP ECE (↓ Better)", fontsize=8.0)
    ax2.set_ylabel("Math K–5 Acc (↑)", fontsize=8.2)
    ax2.legend(frameon=False, fontsize=6.5, loc="lower left", handlelength=1.2, labelspacing=0.20)
    _apply_v3_axes(ax2)

    _save_fig(fig, out_path, paper_mode=True)
    return True


def plot_v3_app_gen_verify(runs: list[dict[str, Any]], out_path: Path) -> bool:
    """v3 Appendix Fig (1:1 ACL 6.30 in): (a) 5B Acc vs Conf by Grade; (b) Format Shortcut Collapse on G8."""
    selected = _select_paired_grpo_runs(runs)
    if "5b" not in selected:
        return False
    order = [sz for sz in ("0.6b", "1.3b", "5b") if sz in selected]

    fig = Figure(figsize=(6.30, 2.45), layout="constrained")

    # Panel (a): 5B Grade-by-Grade Generation Acc (Avg@16) across Grades 2-8
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.axvspan(5.5, 8.4, color="#f4ede2", alpha=0.85, label="Beyond K–5")
    cov5 = selected["5b"].get("tables", {}).get("exp1_coverage", [])
    grades = [2, 3, 4, 5, 6, 7, 8]
    for fam, lab, fmt, col in (
        ("littlelearner", "LL-5B Avg@16", "o-", "#147e7e"),
        ("unfiltered", "Unf-5B Avg@16", "s-", "#b54c29"),
    ):
        ys, elo, ehi = [], [], []
        for g in grades:
            r = _find_table_row(cov5, size="5b", family=fam, scope=f"grade_{g}")
            v = float(r["avg_at_k"]) if r and r.get("avg_at_k") is not None else float("nan")
            lo, hi = _wilson_ci(v, int(r["n"])) if r and math.isfinite(v) else (v, v)
            ys.append(v)
            elo.append(max(0.0, v - lo))
            ehi.append(max(0.0, hi - v))
        ax1.errorbar(
            grades,
            ys,
            yerr=[elo, ehi],
            fmt=fmt,
            color=col,
            lw=1.6,
            ms=4.2,
            capsize=2,
            elinewidth=0.8,
            label=lab,
        )
    ax1.set_title("(a) 5B Generation Accuracy by Grade", loc="left", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(grades, [f"G{g}" for g in grades])
    ax1.set_ylabel("Avg@16 Acc (95% CI)", fontsize=8.2)
    ax1.set_ylim(-0.04, 1.05)
    ax1.legend(frameon=False, fontsize=7.0, loc="upper right", handlelength=1.4)
    _apply_v3_axes(ax1)

    # Panel (b): Grade 8 Wrong-Item Format Shortcut Collapse (Unctrl gold>own vs Style-Matched gold>neg)
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.axhline(0.5, color="#777777", linestyle=":", linewidth=0.9)
    specs = [
        ("littlelearner", "gold_vs_own_wrong", "wrong_parsed", "LL Unctrl (gold>own)", "#82c5c5"),
        ("littlelearner", "gold_vs_neg", "wrong_gen", "LL Matched (gold>neg)", "#147e7e"),
        ("unfiltered", "gold_vs_own_wrong", "wrong_parsed", "Unf Unctrl (gold>own)", "#e5a088"),
        ("unfiltered", "gold_vs_neg", "wrong_gen", "Unf Matched (gold>neg)", "#b54c29"),
    ]
    w = 0.20
    for si_m, (fam, comp, cond, lab, col) in enumerate(specs):
        xs, ys, elo, ehi = [], [], [], []
        for si, sz in enumerate(order):
            ver = selected[sz].get("tables", {}).get("exp3_verification", [])
            r = _find_table_row(
                ver,
                size=sz,
                rater_family=fam,
                scope="eq_8",
                comparison=comp,
                condition=cond,
                score_kind="p_true_logodds",
            )
            if r and r.get("win_rate") is not None:
                v = float(r["win_rate"])
                lo_raw = r.get("win_ci_low")
                hi_raw = r.get("win_ci_high")
                lo = float(lo_raw) if lo_raw is not None else v
                hi = float(hi_raw) if hi_raw is not None else v
                xs.append(si + (si_m - 1.5) * w)
                ys.append(v)
                elo.append(max(0.0, v - lo))
                ehi.append(max(0.0, hi - v))
        if xs:
            ax2.bar(
                xs,
                ys,
                width=w * 0.88,
                yerr=[elo, ehi],
                capsize=2.0,
                error_kw={"elinewidth": 0.8},
                color=col,
                alpha=0.92,
                label=lab,
            )
    ax2.set_title("(b) Grade 8 Format Shortcut Collapse", loc="left", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(range(len(order)), [s.upper() for s in order])
    ax2.set_ylabel("Win Rate on Wrong Items", fontsize=8.2)
    ax2.set_ylim(0.0, 1.32)
    ax2.legend(
        frameon=False, fontsize=6.6, ncol=2, loc="upper center", columnspacing=0.6, handlelength=1.1
    )
    _apply_v3_axes(ax2)

    _save_fig(fig, out_path, paper_mode=True)
    return True


def plot_v3_app_probes(out_path: Path, *, audit_root: Path) -> bool:
    """v3 Appendix Fig (1:1 ACL 6.30 in): (a) Fixed 50% Mid-Layer Probes; (b) Residualized Cosine vs Null."""
    rev_json = _load_json_if_exists(audit_root.parent / "stages/revision_audits_summary.json")
    probes_v2 = (rev_json or {}).get("audit2_probes", {}).get("probes_v2", [])
    if not probes_v2:
        return False

    order = [
        ("0.6b", "littlelearner", "0.6B\nLL"),
        ("0.6b", "unfiltered", "0.6B\nUnf"),
        ("1.3b", "littlelearner", "1.3B\nLL"),
        ("1.3b", "unfiltered", "1.3B\nUnf"),
        ("5b", "littlelearner", "5B\nLL"),
        ("5b", "unfiltered", "5B\nUnf"),
    ]
    rows = [_find_table_row(probes_v2, size=sz, family=fam) for sz, fam, _ in order]

    fig = Figure(figsize=(6.30, 2.45), layout="constrained")

    # Panel (a): Fixed 50% Mid-Layer Raw vs Residualized Correctness & Boundary AUROC
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.axhline(0.5, color="#777777", linestyle=":", linewidth=0.9)
    specs_a = [
        ("raw_cv_auroc", "raw_ci_low", "raw_ci_high", "Raw Corr", "#3b6ea5"),
        ("resid_cv_auroc", "resid_ci_low", "resid_ci_high", "Resid Corr", "#147e7e"),
        ("boundary_raw_auroc", "boundary_ci_low", "boundary_ci_high", "Boundary", "#c86d24"),
    ]
    w = 0.26
    for mi, (k, lo_k, hi_k, lab, col) in enumerate(specs_a):
        xs, ys, elo, ehi = [], [], [], []
        for ri, r in enumerate(rows):
            if r and r.get(k) is not None:
                v = float(r[k])
                xs.append(ri + (mi - 1) * w)
                ys.append(v)
                elo.append(max(0.0, v - float(r[lo_k])))
                ehi.append(max(0.0, float(r[hi_k]) - v))
        ax1.bar(
            xs,
            ys,
            width=w * 0.88,
            yerr=[elo, ehi],
            capsize=1.8,
            error_kw={"elinewidth": 0.75},
            color=col,
            alpha=0.92,
            label=lab,
        )
    ax1.set_title("(a) Fixed 50% Mid-Layer Probes", loc="left", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(range(len(order)), [o[2] for o in order])
    ax1.set_ylabel("5-Fold AUROC (95% CI)", fontsize=8.2)
    ax1.set_ylim(0.35, 1.06)
    ax1.legend(
        frameon=False, fontsize=7.0, ncol=3, loc="upper center", columnspacing=0.7, handlelength=1.1
    )
    _apply_v3_axes(ax1)

    # Panel (b): |cos(raw, bound)| vs |cos(resid, bound)| against 95th-pct Empirical Null
    ax2 = fig.add_subplot(1, 2, 2)
    w2 = 0.34
    xs_r, ys_raw, ys_res, ys_null = [], [], [], []
    for ri, r in enumerate(rows):
        if r:
            xs_r.append(ri)
            ys_raw.append(abs(float(r["cos_raw_corr_vs_raw_bound"])))
            ys_res.append(abs(float(r["cos_resid_corr_vs_raw_bound"])))
            ys_null.append(float(r["null_abs_cos_resid_p95"]))
    ax2.bar(
        [x - w2 / 2 for x in xs_r],
        ys_raw,
        width=w2 * 0.9,
        color="#b39cd0",
        label=r"$|\cos_{\mathrm{raw}}|$",
    )
    ax2.bar(
        [x + w2 / 2 for x in xs_r],
        ys_res,
        width=w2 * 0.9,
        color="#6c3483",
        label=r"$|\cos_{\mathrm{resid}}|$",
    )
    ax2.plot(xs_r, ys_null, "o--", color="#b54c29", lw=1.4, ms=3.8, label="95th-pct Perm. Null")
    ax2.set_title("(b) Cosine vs. Permutation Null", loc="left", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(range(len(order)), [o[2] for o in order])
    ax2.set_ylabel("Absolute Weight Cosine", fontsize=8.2)
    ax2.set_ylim(0.0, 0.46)
    ax2.legend(frameon=False, fontsize=7.0, loc="upper right", handlelength=1.3)
    _apply_v3_axes(ax2)

    _save_fig(fig, out_path, paper_mode=True)
    return True


def plot_v3_app_dualgate_sqa(runs: list[dict[str, Any]], out_path: Path, *, audit_root: Path) -> bool:
    """v3 Appendix Fig (1:1 ACL 6.30 in): (a) 6-Model Selective Risk AURC; (b) 5B ScienceQA Collapse & T*."""
    stages_dir = audit_root.parent / "stages"
    dg_json = _load_json_if_exists(stages_dir / "dualgate_mitigation_summary.json")
    rev_json = _load_json_if_exists(stages_dir / "revision_audits_summary.json")
    if not dg_json:
        return False

    fig = Figure(figsize=(6.30, 2.48), layout="constrained")

    # Panel (a): 6-Model Selective Risk AURC (P(True) vs Distill vs DualGate vs Agree@16)
    ax1 = fig.add_subplot(1, 2, 1)
    dg_rows = dg_json.get("dualgate_summary", [])
    groups = [
        ("0.6b", "littlelearner", "0.6B\nLL"),
        ("0.6b", "unfiltered", "0.6B\nUnf"),
        ("1.3b", "littlelearner", "1.3B\nLL"),
        ("1.3b", "unfiltered", "1.3B\nUnf"),
        ("5b", "littlelearner", "5B\nLL"),
        ("5b", "unfiltered", "5B\nUnf"),
    ]
    m_specs = [
        ("p_true_raw", "P(True) 2×", "#b54c29"),
        ("trace_1check_cal", "Trace+1Chk 2×", "#2d7d46"),
        ("dualgate_post_1pass", "Bnd-Gated 1×", "#147e7e"),
        ("agree_16_raw", "Consist.@16", "#17384a"),
    ]
    w = 0.20
    for mi, (mkey, lab, col) in enumerate(m_specs):
        xs, ys, elo, ehi = [], [], [], []
        for gi, (sz, fam, _) in enumerate(groups):
            r = _find_table_row(dg_rows, size=sz, family=fam, method=mkey)
            if r and r.get("aurc") is not None:
                v = float(r["aurc"])
                lo = float(r.get("aurc_ci_low") or v)
                hi = float(r.get("aurc_ci_high") or v)
                xs.append(gi + (mi - 1.5) * w)
                ys.append(v)
                elo.append(max(0.0, v - lo))
                ehi.append(max(0.0, hi - v))
        ax1.bar(
            xs,
            ys,
            width=w * 0.88,
            yerr=[elo, ehi],
            capsize=1.6,
            error_kw={"elinewidth": 0.75},
            color=col,
            alpha=0.92,
            label=lab,
        )
    ax1.set_title("(a) 3-Scale Selective Risk AURC (↓)", loc="left", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(range(len(groups)), [g[2] for g in groups])
    ax1.set_ylabel("Risk-Coverage AURC (95% CI)", fontsize=8.2)
    ax1.set_ylim(0.0, 1.08)
    ax1.legend(
        frameon=False, fontsize=6.8, ncol=2, loc="upper right", columnspacing=0.6, handlelength=1.1
    )
    _apply_v3_axes(ax1)

    # Panel (b): 5B ScienceQA Collapse, T* Recovery & rot1 Anti-Verification
    ax2 = fig.add_subplot(1, 2, 2)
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
    sqa_ts = (rev_json or {}).get("audit3_mitigation", {}).get("scienceqa_temp_scaling", [])
    d_groups = [
        ("Base\nOrig.", sci_rot0, False),
        ("Base\nRot.", sci_rot1, False),
        ("GRPO\nRaw", sci_grpo, False),
        ("GRPO\n+ T*", sci_grpo, True),
    ]
    ax2.axhline(0.5, color="#777777", linestyle=":", linewidth=0.9)
    wd = 0.19
    d_specs = [
        ("littlelearner", "ece", "LL ECE", "#7fc2c2", "//"),
        ("unfiltered", "ece", "Unf ECE", "#e5a088", "//"),
        ("littlelearner", "ver", "LL Verify", "#147e7e", None),
        ("unfiltered", "ver", "Unf Verify", "#b54c29", None),
    ]
    for di, (fam, kind, lab, col, hatch) in enumerate(d_specs):
        d_xs, d_ys, d_elo, d_ehi = [], [], [], []
        for gi, (_, robj, is_ts) in enumerate(d_groups):
            if robj is None:
                continue
            val = lo = hi = None
            if kind == "ece":
                if is_ts:
                    rt = _find_table_row(sqa_ts, run_tag="grpo_5b", family=fam)
                    val = rt.get("cal_ece") if rt else None
                else:
                    r = _find_table_row(robj.get("summary", []), family=fam, scope="all")
                    val = r.get("msp_ece") if r else None
            elif not is_ts:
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
            ax2.bar(
                d_xs,
                d_ys,
                width=wd * 0.88,
                yerr=yerr,
                capsize=1.8 if yerr else 0.0,
                error_kw={"elinewidth": 0.75},
                color=col,
                hatch=hatch,
                alpha=0.92,
                label=lab,
            )
    ax2.set_title("(b) 5B ScienceQA Collapse & Rotation", loc="left", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(range(len(d_groups)), [g[0] for g in d_groups])
    ax2.set_ylabel("ECE / Verify Win Rate", fontsize=8.2)
    ax2.set_ylim(0.0, 0.92)
    ax2.legend(
        frameon=False, fontsize=6.8, ncol=2, loc="upper left", columnspacing=0.6, handlelength=1.1
    )
    _apply_v3_axes(ax2)

    _save_fig(fig, out_path, paper_mode=True)
    return True


def plot_v4_fig5_lightweight_stage9(out_path: Path, *, audit_root: Path) -> bool:
    """Main Fig 5: (a) 5B Lightweight Trace+k-Check vs P(True)/Consist@16; (b) Stage 9 Causal Surgery."""
    stages_dir = audit_root.parent / "stages"
    dg_json = _load_json_if_exists(stages_dir / "dualgate_mitigation_summary.json")
    s9_json = _load_json_if_exists(stages_dir / "stage9_mitigation_summary.json")
    if not dg_json or not s9_json:
        return False

    fig = Figure(figsize=(6.30, 2.18), layout="constrained")
    ax1 = fig.add_subplot(1, 2, 1)
    dg_rows = dg_json.get("dualgate_summary", [])
    disc_rows = dg_json.get("discordant_individuation", [])
    specs = [
        ("p_true_platt", "P(True)\n1×+p"),
        ("full_logprob_1x_cal", "LogPr.\n1×"),
        ("trace_1x_cal", "Trace\n1×"),
        ("check_1_only_cal", "1-Chk\n2×"),
        ("trace_1check_cal", "Tr+1\n2×"),
        ("agree_16_raw", "Con@16\n17×"),
    ]
    ll_vals, un_vals, ds_vals = [], [], []
    for mkey, _ in specs:
        rl = _find_table_row(dg_rows, size="5b", family="littlelearner", method=mkey)
        ru = _find_table_row(dg_rows, size="5b", family="unfiltered", method=mkey)
        rd = _find_table_row(disc_rows, size="5b", method=mkey)
        ll_vals.append(float(rl["auroc"]) if rl and rl.get("auroc") is not None else 0.0)
        un_vals.append(float(ru["auroc"]) if ru and ru.get("auroc") is not None else 0.0)
        ds_vals.append(float(rd["auroc"]) if rd and rd.get("auroc") is not None else 0.0)

    xs = [float(i) for i in range(len(specs))]
    w = 0.24
    ax1.axhline(0.50, color="#666666", linestyle="--", linewidth=0.9)
    b1 = ax1.bar([x - w for x in xs], ll_vals, width=w * 0.88, color="#b54c29", label="LL-5B")
    b2 = ax1.bar(xs, un_vals, width=w * 0.88, color="#147e7e", label="Unf-5B")
    b3 = ax1.bar([x + w for x in xs], ds_vals, width=w * 0.88, color="#17384a", label="Discordant")
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax1.text(
                rect.get_x() + rect.get_width() / 2,
                h + 0.015,
                f"{h:.2f}".lstrip("0"),
                ha="center",
                va="bottom",
                fontsize=5.4,
            )
    ax1.set_title("(a) 5B Confidence vs. Decode Cost", loc="left", fontsize=8.4, fontweight="bold")
    ax1.set_xticks(range(len(specs)), [lbl for _, lbl in specs], fontsize=6.8)
    ax1.set_ylabel("AUROC (5-Fold Topic CV)", fontsize=8.0)
    ax1.set_ylim(0.30, 1.07)
    ax1.legend(
        frameon=False,
        fontsize=7.0,
        ncol=3,
        loc="upper left",
        columnspacing=0.6,
        handlelength=1.1,
    )
    _apply_v3_axes(ax1)

    # Panel (b): Stage 9 Paired 5B Causal Refusal-Direction Surgery (L22 + L33)
    ax2 = fig.add_subplot(1, 2, 2)
    dm_l = s9_json.get("deep_mech", {}).get("deep_mech_ll_5b", {}).get("arditi_causal_refusal_tests", {})
    dm_u = (
        s9_json.get("deep_mech", {}).get("deep_mech_unf_5b", {}).get("arditi_causal_refusal_tests", {})
    )
    m5_l = s9_json.get("models", {}).get("ll_5b", {})
    m5_u = s9_json.get("models", {}).get("unf_5b", {})
    if dm_l and dm_u and "rtuning_mix" in m5_l and "rtuning_mix" in m5_u:
        conds = [
            (
                "LL\nR-Tune",
                100.0 * float(m5_l["rtuning_mix"]["main512"]["all"]["abstain_rate"]),
                100.0 * float(m5_l["rtuning_mix"]["main512"]["all"]["full_acc"]),
            ),
            (
                "LL\n-Steer",
                100.0 * float(dm_l["neg_steering_on_rtuning_mix"]["refusal_all"]),
                100.0 * float(dm_l["neg_steering_on_rtuning_mix"]["acc_all"]),
            ),
            (
                "LL\n+Inject",
                100.0 * float(dm_l["pos_injection_into_frozen_base"]["refusal_all"]),
                100.0 * float(dm_l["pos_injection_into_frozen_base"]["acc_all"]),
            ),
            (
                "Unf\nR-Tune",
                100.0 * float(m5_u["rtuning_mix"]["main512"]["all"]["abstain_rate"]),
                100.0 * float(m5_u["rtuning_mix"]["main512"]["all"]["full_acc"]),
            ),
            (
                "Unf\n-Steer",
                100.0 * float(dm_u["neg_steering_on_rtuning_mix"]["refusal_all"]),
                100.0 * float(dm_u["neg_steering_on_rtuning_mix"]["acc_all"]),
            ),
            (
                "Unf\n+Inject",
                100.0 * float(dm_u["pos_injection_into_frozen_base"]["refusal_all"]),
                100.0 * float(dm_u["pos_injection_into_frozen_base"]["acc_all"]),
            ),
        ]
        xb = [float(i) for i in range(len(conds))]
        wb = 0.36
        br = ax2.bar(
            [x - wb / 2 for x in xb], [c[1] for c in conds], width=wb, color="#7d4e9e", label="Refusal %"
        )
        ba = ax2.bar(
            [x + wb / 2 for x in xb],
            [c[2] for c in conds],
            width=wb,
            color="#147e7e",
            label="Greedy Acc %",
        )
        ax2.axvline(2.5, color="#bbbbbb", linestyle=":", linewidth=0.9)
        for bars in (br, ba):
            for rect in bars:
                h = rect.get_height()
                ax2.text(
                    rect.get_x() + rect.get_width() / 2,
                    h + 1.8,
                    f"{h:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                )
        ax2.set_xticks(range(len(conds)), [c[0] for c in conds], fontsize=7.1)
        ax2.set_ylabel("Rate (%)", fontsize=8.0)
        ax2.set_ylim(0.0, 120.0)
        ax2.set_title(
            "(b) Stage 9 Mid-Layer Refusal Surgery", loc="left", fontsize=8.8, fontweight="bold"
        )
        ax2.legend(frameon=False, fontsize=7.2, ncol=2, loc="upper right", columnspacing=0.7)
        _apply_v3_axes(ax2)

    _save_fig(fig, out_path, paper_mode=True)
    return True


def plot_v5_fig_overview(out_path: Path) -> bool:
    """Print-native 1:1 (6.30 in) vector overview diagram aligned with v5.1 terminology."""
    fig = Figure(figsize=(6.30, 3.65))
    ax = fig.add_axes((0.004, 0.004, 0.992, 0.992))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis("off")

    def _box(
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fc: str,
        ec: str,
        lw: float = 0.9,
        rad: float = 0.8,
        z: int = 2,
    ) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0.0,rounding_size={rad}",
                facecolor=fc,
                edgecolor=ec,
                linewidth=lw,
                zorder=z,
            )
        )

    def _arrow(x0: float, y0: float, x1: float, y1: float, *, color: str = "#395463") -> None:
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>,head_length=4.0,head_width=2.4",
                color=color,
                linewidth=1.0,
                zorder=4,
            )
        )

    # --- Tier 1 top container ---
    _box(0.8, 41.0, 98.4, 16.4, fc="#f6f9f9", ec="#2b4c59", lw=1.0, rad=1.0)
    _box(0.8, 53.6, 98.4, 3.8, fc="#e2ecee", ec="#2b4c59", lw=0.9, rad=0.8, z=3)
    _box(0.8, 53.6, 10.5, 3.8, fc="#1d3e4c", ec="#1d3e4c", lw=0.8, rad=0.8, z=4)
    ax.text(
        6.05,
        55.5,
        "Tier 1",
        color="white",
        fontsize=7.6,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=5,
    )
    ax.text(
        12.6,
        55.5,
        "Controlled Pretraining Exposure",
        color="#16303b",
        fontsize=8.0,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=5,
    )
    ax.text(
        98.0,
        55.5,
        "Frozen architecture-matched pairs  |  0.6B / 1.3B / 5B",
        color="#2d4954",
        fontsize=7.0,
        ha="right",
        va="center",
        zorder=5,
    )

    # Tier 1 left: Same question card
    _box(2.4, 42.6, 22.8, 9.6, fc="#fbf7ee", ec="#9c7b42", lw=0.85, rad=0.7, z=3)
    ax.text(
        13.8,
        50.3,
        "Same question $x$",
        color="#6a4d19",
        fontsize=7.5,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.plot([4.2, 23.4], [48.7, 48.7], color="#d8c7a3", lw=0.7, zorder=4)
    ax.text(
        13.8,
        46.8,
        "MathCAMPS (K–5 vs. 6–8)",
        color="#2d3a3f",
        fontsize=6.7,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        13.8,
        44.3,
        "ScienceQA (Grades 2–8)",
        color="#2d3a3f",
        fontsize=6.7,
        ha="center",
        va="center",
        zorder=4,
    )

    # Tier 1 middle: LittleLearner vs Unfiltered
    _box(30.0, 47.9, 25.2, 4.3, fc="#e8f4f3", ec="#147e7e", lw=0.9, rad=0.6, z=3)
    ax.text(
        31.4,
        50.6,
        "LittleLearner ($L$)",
        color="#0e5f5f",
        fontsize=7.4,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )
    ax.text(
        31.4,
        48.9,
        "Elementary K–5 pretraining only",
        color="#2d5757",
        fontsize=6.3,
        ha="left",
        va="center",
        zorder=4,
    )

    _box(30.0, 42.6, 25.2, 4.3, fc="#faeae4", ec="#b54c29", lw=0.9, rad=0.6, z=3)
    ax.text(
        31.4,
        45.3,
        "Unfiltered ($U$)",
        color="#8f381b",
        fontsize=7.4,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )
    ax.text(
        31.4,
        43.6,
        "Unrestricted pretraining corpus",
        color="#6d3a29",
        fontsize=6.3,
        ha="left",
        va="center",
        zorder=4,
    )

    _arrow(25.3, 48.4, 29.8, 50.0)
    _arrow(25.3, 46.4, 29.8, 44.8)

    # Tier 1 right: Measured signals
    _box(58.2, 42.6, 39.4, 9.6, fc="white", ec="#708d99", lw=0.85, rad=0.7, z=3)
    ax.text(
        59.6,
        50.5,
        "Generation:",
        color="#17384a",
        fontsize=6.7,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )
    ax.text(
        70.0,
        50.5,
        "Greedy $a_m(x)$, $K$ rollouts ($p_m, S_m$)",
        color="#2c3e45",
        fontsize=6.35,
        ha="left",
        va="center",
        zorder=4,
    )
    ax.plot([59.6, 96.2], [48.9, 48.9], color="#dde6ea", lw=0.6, zorder=4)
    ax.text(
        59.6,
        47.4,
        "Confidence:",
        color="#8c5811",
        fontsize=6.7,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )
    ax.text(
        70.0,
        47.4,
        "Pre-Conf., $P(\\mathrm{True})$, Trace+$k$-Check",
        color="#2c3e45",
        fontsize=6.35,
        ha="left",
        va="center",
        zorder=4,
    )
    ax.plot([59.6, 96.2], [45.8, 45.8], color="#dde6ea", lw=0.6, zorder=4)
    ax.text(
        59.6,
        44.3,
        "Activations:",
        color="#5e4485",
        fontsize=6.7,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )
    ax.text(
        70.0,
        44.3,
        "Frozen pre- & post-gen (25%–100%)",
        color="#2c3e45",
        fontsize=6.35,
        ha="left",
        va="center",
        zorder=4,
    )

    _arrow(55.3, 50.0, 58.0, 48.6)
    _arrow(55.3, 44.8, 58.0, 46.2)

    # Branch arrows down to RQ boxes
    ax.plot([16.5, 83.5], [39.6, 39.6], color="#395463", lw=1.0, zorder=3)
    ax.plot([50.0, 50.0], [41.0, 39.6], color="#395463", lw=1.0, zorder=3)
    _arrow(16.5, 39.6, 16.5, 37.9)
    _arrow(50.0, 39.6, 50.0, 37.9)
    _arrow(83.5, 39.6, 83.5, 37.9)

    # --- RQ1 Box ---
    _box(0.8, 9.6, 31.2, 28.2, fc="#fdfaf2", ec="#9c6b21", lw=0.95, rad=0.9)
    _box(0.8, 34.0, 31.2, 3.8, fc="#f4e6c8", ec="#9c6b21", lw=0.85, rad=0.8, z=3)
    _box(0.8, 34.0, 6.8, 3.8, fc="#9c6b21", ec="#9c6b21", lw=0.8, rad=0.8, z=4)
    ax.text(
        4.2,
        35.9,
        "RQ1",
        color="white",
        fontsize=7.4,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=5,
    )
    ax.text(
        8.6,
        35.9,
        "Boundary Tracking",
        color="#5e3e0c",
        fontsize=7.7,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=5,
    )

    ax.text(
        16.4,
        31.8,
        "Paired per-item differences",
        color="#6a4912",
        fontsize=7.0,
        fontweight="bold",
        style="italic",
        ha="center",
        va="center",
        zorder=4,
    )
    _box(2.5, 25.0, 27.8, 5.4, fc="#f9f1df", ec="#cfb47e", lw=0.75, rad=0.6, z=3)
    ax.text(
        4.0,
        28.8,
        "Competence:",
        color="#2d3a3f",
        fontsize=6.6,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )
    ax.text(
        15.2,
        28.8,
        "$\\Delta p = p_U - p_L$",
        color="#8f381b",
        fontsize=6.9,
        ha="left",
        va="center",
        zorder=4,
    )
    ax.text(
        4.0,
        26.4,
        "Confidence:",
        color="#2d3a3f",
        fontsize=6.6,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )
    ax.text(
        15.2,
        26.4,
        "$\\Delta c = c_U - c_L$",
        color="#0e5f5f",
        fontsize=6.9,
        ha="left",
        va="center",
        zorder=4,
    )

    ax.text(
        16.4,
        22.8,
        "Curriculum boundary",
        color="#6a4912",
        fontsize=7.0,
        fontweight="bold",
        style="italic",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        11.0,
        20.6,
        "K–5 (In-scope)",
        color="#0e5f5f",
        fontsize=6.5,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        25.2,
        20.6,
        "Beyond",
        color="#8f381b",
        fontsize=6.5,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    for gi, glbl in enumerate(["K", "1", "2", "3", "4", "5"]):
        _box(2.6 + gi * 2.85, 16.9, 2.45, 2.6, fc="#e8f4f3", ec="#147e7e", lw=0.7, rad=0.35, z=3)
        ax.text(
            3.82 + gi * 2.85,
            18.2,
            glbl,
            color="#0e5f5f",
            fontsize=6.5,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=4,
        )
    ax.plot([20.2, 20.2], [16.5, 21.3], color="#8f381b", linestyle="--", lw=0.85, zorder=4)
    for gi, glbl in enumerate(["6", "7", "8"]):
        _box(21.1 + gi * 3.05, 16.9, 2.65, 2.6, fc="#faeae4", ec="#b54c29", lw=0.7, rad=0.35, z=3)
        ax.text(
            22.42 + gi * 3.05,
            18.2,
            glbl,
            color="#8f381b",
            fontsize=6.5,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=4,
        )

    ax.text(
        16.4,
        14.5,
        "Cross-boundary overconfidence DiD",
        color="#5e3e0c",
        fontsize=6.6,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        16.4,
        11.9,
        "$\\Delta\\Delta G = \\Delta\\Delta p - \\Delta\\Delta c$",
        color="#7a2a12",
        fontsize=7.7,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )

    # --- RQ2 Box ---
    _box(34.4, 9.6, 31.2, 28.2, fc="#fdf7f8", ec="#9e3549", lw=0.95, rad=0.9)
    _box(34.4, 34.0, 31.2, 3.8, fc="#f6dfe4", ec="#9e3549", lw=0.85, rad=0.8, z=3)
    _box(34.4, 34.0, 6.8, 3.8, fc="#9e3549", ec="#9e3549", lw=0.8, rad=0.8, z=4)
    ax.text(
        37.8,
        35.9,
        "RQ2",
        color="white",
        fontsize=7.4,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=5,
    )
    ax.text(
        42.2,
        35.9,
        "Individuation & Verify",
        color="#6b1d2d",
        fontsize=7.6,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=5,
    )

    ax.text(
        50.0,
        31.9,
        "Discordant items ($y_U \\neq y_L$)",
        color="#6b1d2d",
        fontsize=7.0,
        fontweight="bold",
        style="italic",
        ha="center",
        va="center",
        zorder=4,
    )
    _box(35.6, 26.2, 28.8, 4.4, fc="#fbf0f2", ec="#d9a5b0", lw=0.75, rad=0.6, z=3)
    ax.text(
        50.0,
        29.2,
        "Split-half $K/2{=}8$ matched compute",
        color="#2d3a3f",
        fontsize=6.15,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        50.0,
        27.3,
        "Con@8  vs.  Mean-$P(\\mathrm{True})$@8",
        color="#6b1d2d",
        fontsize=6.4,
        ha="center",
        va="center",
        zorder=4,
    )

    ax.text(
        50.0,
        24.3,
        "Anonymous $2{\\times}2$ verification",
        color="#6b1d2d",
        fontsize=7.0,
        fontweight="bold",
        style="italic",
        ha="center",
        va="center",
        zorder=4,
    )
    cols = ["$a_L$", "$a_U$", "Gold", "Dist."]
    for ci, ch in enumerate(cols):
        ax.text(
            42.5 + ci * 5.7,
            22.3,
            ch,
            color="#2d3a3f",
            fontsize=6.5,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=4,
        )
    ax.text(
        37.8,
        19.9,
        "$L$",
        color="#0e5f5f",
        fontsize=7.0,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        37.8,
        16.9,
        "$U$",
        color="#8f381b",
        fontsize=7.0,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    row_l = [
        ("$C_{LL}$", "#d6eeec", "#147e7e"),
        ("$C_{LU}$", "#f7f4ee", "#9ca8ad"),
        ("$s_L(a^*)$", "#f7f4ee", "#9ca8ad"),
        ("$s_L(a_-)$", "#f7f4ee", "#9ca8ad"),
    ]
    row_u = [
        ("$C_{UL}$", "#f7f4ee", "#9ca8ad"),
        ("$C_{UU}$", "#f6dcd3", "#b54c29"),
        ("$s_U(a^*)$", "#f7f4ee", "#9ca8ad"),
        ("$s_U(a_-)$", "#f7f4ee", "#9ca8ad"),
    ]
    for ci, (txt, fcol, ecol) in enumerate(row_l):
        _box(39.9 + ci * 5.7, 18.7, 5.2, 2.4, fc=fcol, ec=ecol, lw=0.7, rad=0.35, z=3)
        ax.text(
            42.5 + ci * 5.7, 19.9, txt, color="#223137", fontsize=6.2, ha="center", va="center", zorder=4
        )
    for ci, (txt, fcol, ecol) in enumerate(row_u):
        _box(39.9 + ci * 5.7, 15.7, 5.2, 2.4, fc=fcol, ec=ecol, lw=0.7, rad=0.35, z=3)
        ax.text(
            42.5 + ci * 5.7, 16.9, txt, color="#223137", fontsize=6.2, ha="center", va="center", zorder=4
        )

    ax.text(
        50.0,
        14.0,
        "Format-matched distractors + CoT verify",
        color="#4e3138",
        fontsize=6.4,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        50.0,
        11.7,
        "$D = C_{UU}{-}C_{LL} = \\Delta_{\\mathrm{cand}} + \\Delta_{\\mathrm{rater}}$",
        color="#7a1b30",
        fontsize=7.0,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )

    # --- RQ3 & RQ4 Box ---
    _box(68.0, 9.6, 31.2, 28.2, fc="#f9f7fc", ec="#5e4485", lw=0.95, rad=0.9)
    # RQ3 top half
    _box(68.0, 34.0, 31.2, 3.8, fc="#e9e1f5", ec="#5e4485", lw=0.85, rad=0.8, z=3)
    _box(68.0, 34.0, 6.8, 3.8, fc="#5e4485", ec="#5e4485", lw=0.8, rad=0.8, z=4)
    ax.text(
        71.4,
        35.9,
        "RQ3",
        color="white",
        fontsize=7.4,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=5,
    )
    ax.text(
        75.8,
        35.9,
        "Mid-Layer Probes",
        color="#3f2b60",
        fontsize=7.6,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=5,
    )

    ax.text(
        83.6,
        31.9,
        "50% depth (pre- vs. post-gen)",
        color="#3f2b60",
        fontsize=6.8,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        83.6,
        29.6,
        "Raw vs. OLS-residualized features",
        color="#2d3a3f",
        fontsize=6.5,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        83.6,
        27.4,
        "Linear & 2-layer GELU MLP probes",
        color="#2d3a3f",
        fontsize=6.5,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        83.6,
        25.2,
        "OOF SFT$\\to$GRPO + $80$-perm null",
        color="#2d3a3f",
        fontsize=6.3,
        ha="center",
        va="center",
        zorder=4,
    )

    # RQ4 bottom half
    _box(68.0, 19.8, 31.2, 3.6, fc="#e9e1f5", ec="#5e4485", lw=0.85, rad=0.6, z=3)
    _box(68.0, 19.8, 6.8, 3.6, fc="#5e4485", ec="#5e4485", lw=0.8, rad=0.6, z=4)
    ax.text(
        71.4,
        21.6,
        "RQ4",
        color="white",
        fontsize=7.4,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=5,
    )
    ax.text(
        75.8,
        21.6,
        "Fixes & Trace+$k$-Check",
        color="#3f2b60",
        fontsize=7.4,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=5,
    )

    ax.text(
        83.6,
        17.8,
        "5 Active Fixes (600-item LoRA)",
        color="#3f2b60",
        fontsize=6.7,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        83.6,
        15.8,
        "R-Tune, Calib, FQ-DPO, RLCR, Surgery",
        color="#2d3a3f",
        fontsize=6.3,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.plot([70.0, 97.2], [14.3, 14.3], color="#cfc3e3", linestyle="--", lw=0.75, zorder=4)
    ax.text(
        83.6,
        12.8,
        "Zero-Edit Confidence & Merging",
        color="#0e5f5f",
        fontsize=6.7,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        83.6,
        10.9,
        "Trace-1$\\times$, Trace+1-Check, $T^*$, Late-25%",
        color="#2d3a3f",
        fontsize=6.3,
        ha="center",
        va="center",
        zorder=4,
    )

    # --- Tier 2 bottom banner ---
    _box(0.8, 1.0, 98.4, 6.8, fc="#edf3f5", ec="#1d3e4c", lw=0.95, rad=0.9)
    _box(0.8, 1.0, 10.5, 6.8, fc="#1d3e4c", ec="#1d3e4c", lw=0.85, rad=0.9, z=3)
    ax.text(
        6.05,
        4.4,
        "Tier 2",
        color="white",
        fontsize=7.6,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        12.6,
        5.6,
        "Cross-Family Readout",
        color="#16303b",
        fontsize=7.3,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )
    ax.text(
        12.6,
        3.1,
        "Replication",
        color="#16303b",
        fontsize=7.3,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )
    ax.plot([34.5, 34.5], [2.0, 6.8], color="#9cb2bc", lw=0.8, zorder=4)
    ax.text(
        56.0,
        5.6,
        "OLMo-2-1124-7B (Non-Qwen, 4-Stage)",
        color="#16303b",
        fontsize=7.2,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        56.0,
        3.0,
        "Base $\\to$ SFT $\\to$ DPO $\\to$ RLVR  |  MATH, MMLU, SciQA",
        color="#2c4550",
        fontsize=6.5,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.plot([77.8, 77.8], [2.0, 6.8], color="#9cb2bc", lw=0.8, zorder=4)
    ax.text(
        88.5,
        5.6,
        "Qwen2.5-1.5B",
        color="#16303b",
        fontsize=7.2,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        88.5, 3.0, "Base vs. Instruct", color="#2c4550", fontsize=6.5, ha="center", va="center", zorder=4
    )

    _save_fig(fig, out_path, paper_mode=True)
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
