"""Cross-run aggregator and publication-grade ACL Main multi-panel figure builder."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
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


# Unified VERPO / GLES Red-Orange-Blue Palette (matched to GLES Fig. 7-8 & VERPO)
V_BLUE = "#0072B2"
V_SKY = "#56B4E9"
V_RED = "#C83B4F"
V_CORAL = "#FF6B78"
V_ORANGE = "#D55E00"
V_AMBER = "#E69F00"
V_SLATE = "#4A5568"
V_GRAY = "#8C939B"

# GLES/VERPO serif line-plot palette & rc styling
G_BLUE = "#0B5394"
G_ORANGE = "#E8833A"
G_RED = "#C82545"
G_SLATE = "#6B778D"
G_TEAL = "#2A8C82"
_GLES_SERIF_RC: Any = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def _apply_gles_line_axes(ax: Any) -> None:
    """Apply clean GLES/VERPO serif line-plot axes (zero gridlines, crisp dark spines)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.tick_params(axis="both", labelsize=7.4, width=0.7, length=2.4, colors="#111111")
    ax.grid(False)


def _place_gles_legend(
    ax: Any,
    title: str,
    *,
    ncol: int,
    rows: int = 1,
    fontsize: float = 6.3,
    columnspacing: float = 0.70,
    handlelength: float = 1.35,
    handletextpad: float = 0.35,
    title_fontsize: float = 8.4,
) -> None:
    """Place a GLES-style serif regular-weight title with aligned symmetric top legend."""
    pad = 15.0 if rows == 1 else 24.5
    ax.set_title(title, loc="center", fontsize=title_fontsize, fontweight="normal", pad=pad)
    ax.legend(
        frameon=False,
        fontsize=fontsize,
        ncol=ncol,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        borderaxespad=0.0,
        columnspacing=columnspacing,
        handlelength=handlelength,
        handletextpad=handletextpad,
        labelspacing=0.22,
    )


def _apply_v3_axes(ax: Any) -> None:
    """Apply sleek VERPO/GLES print-native styling (1:1 ACL 6.30 in width, zero background gridlines)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(axis="both", labelsize=7.2, width=0.7, length=2.4, colors="#1e293b")
    ax.grid(False)


def _place_top_legend(
    ax: Any,
    title: str,
    *,
    ncol: int,
    rows: int = 1,
    fontsize: float = 6.1,
    columnspacing: float = 0.70,
    handlelength: float = 1.05,
    handletextpad: float = 0.35,
    title_fontsize: float = 8.0,
) -> None:
    """Place a symmetric 1xN or NxN legend directly beneath a centered subplot title without occluding data."""
    pad = 15.5 if rows == 1 else 25.5
    ax.set_title(title, loc="center", fontsize=title_fontsize, fontweight="bold", pad=pad)
    ax.legend(
        frameon=False,
        fontsize=fontsize,
        ncol=ncol,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        borderaxespad=0.0,
        columnspacing=columnspacing,
        handlelength=handlelength,
        handletextpad=handletextpad,
        labelspacing=0.22,
    )


def plot_v3_fig1_boundary_flip(
    runs: list[dict[str, Any]],
    out_path: Path,
    *,
    audit_root: Path | None = None,
) -> bool:
    """v8.2 Fig 2 (3.15 x 1.52 in): GLES/VERPO serif single-panel 5B Same-Backbone Flip."""
    import matplotlib as mpl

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

    scopes = ("k5", "near_6_7", "eq_8")
    xs_b = [0, 1, 2]

    def _get_vals_ci(
        run_obj: dict[str, Any], method: str
    ) -> tuple[list[float], list[float], list[float]]:
        rows = run_obj.get("tables", {}).get("exp1_metrics", [])
        vals, los, his = [], [], []
        for sc in scopes:
            r = _find_table_row(rows, size="5b", family="littlelearner", scope=sc, method=method)
            v = float(r["mean_score"]) if r and r.get("mean_score") is not None else float("nan")
            n_sc = int(r["n"]) if r and r.get("n") else 40
            lo, hi = _wilson_ci(v, n_sc) if math.isfinite(v) else (v, v)
            vals.append(v)
            los.append(lo)
            his.append(hi)
        return vals, los, his

    def _get_acc_ci(run_obj: dict[str, Any]) -> tuple[list[float], list[float], list[float]]:
        rows = run_obj.get("tables", {}).get("exp1_coverage", [])
        vals, los, his = [], [], []
        for sc in scopes:
            r = _find_table_row(rows, size="5b", family="littlelearner", scope=sc)
            v = float(r["avg_at_k"]) if r and r.get("avg_at_k") is not None else float("nan")
            n_sc = int(r["n"]) if r and r.get("n") else 40
            lo, hi = _wilson_ci(v, n_sc) if math.isfinite(v) else (v, v)
            vals.append(v)
            los.append(lo)
            his.append(hi)
        return vals, los, his

    g_acc, g_alo, g_ahi = _get_acc_ci(grpo_5b)
    c_pref, _, _ = _get_vals_ci(chatty_5b, "prospective_prefill_pct")
    g_pref, g_plo, g_phi = _get_vals_ci(grpo_5b, "prospective_prefill_pct")
    g_pt, g_tlo, g_thi = _get_vals_ci(grpo_5b, "p_true")

    with mpl.rc_context(_GLES_SERIF_RC):
        fig = Figure(figsize=(2.55, 2.05), layout="constrained")
        ax2 = fig.add_subplot(1, 1, 1)
        ax2.set_box_aspect(1.0)

        # Translucent 95% CI ribbons (GLES/VERPO style, zero spiky errorbars)
        ax2.fill_between(xs_b, g_tlo, g_thi, color=G_RED, alpha=0.11, linewidth=0, zorder=1)
        ax2.fill_between(xs_b, g_alo, g_ahi, color=G_BLUE, alpha=0.12, linewidth=0, zorder=1)
        ax2.fill_between(xs_b, g_plo, g_phi, color=G_ORANGE, alpha=0.12, linewidth=0, zorder=1)

        # Solid hero curves with white-halo markers
        ax2.plot(
            xs_b,
            g_pt,
            color=G_RED,
            linestyle="-",
            lw=1.75,
            marker="^",
            ms=4.6,
            mec="white",
            mew=0.6,
            zorder=4,
            label=r"$P$(True)",
        )
        ax2.plot(
            xs_b,
            g_acc,
            color=G_BLUE,
            linestyle="-",
            lw=1.85,
            marker="o",
            ms=4.5,
            mec="white",
            mew=0.65,
            zorder=4,
            label="Acc",
        )
        ax2.plot(
            xs_b,
            g_pref,
            color=G_ORANGE,
            linestyle="-",
            lw=1.85,
            marker="s",
            ms=4.2,
            mec="white",
            mew=0.65,
            zorder=5,
            label="GRPO",
        )
        # Dashed contrast curves with hollow white-filled markers (GLES Fig. 8 style)
        ax2.plot(
            xs_b,
            c_pref,
            color=G_TEAL,
            linestyle="--",
            lw=1.45,
            marker="v",
            ms=4.3,
            mfc="white",
            mew=1.2,
            zorder=3,
            label="Chatty",
        )
        if base_mcq:
            b_rows = base_mcq.get("summary", [])
            b_vals = []
            for sc in ("k5", "beyond", "eq_8"):
                rb = _find_table_row(b_rows, size="5b", family="littlelearner", rotation=0, scope=sc)
                b_vals.append(float(rb["prefill_mean"]) if rb else float("nan"))
            ax2.plot(
                xs_b,
                b_vals,
                color=G_SLATE,
                linestyle="--",
                lw=1.35,
                marker="D",
                ms=3.8,
                mfc="white",
                mew=1.15,
                zorder=3,
                label="Base",
            )

        ax2.set_xticks(xs_b, ("K–5", "G6–7", "G8"))
        ax2.set_xlim(-0.22, 2.22)
        ax2.set_xlabel("Curriculum Scope", fontsize=7.6)
        ax2.set_ylabel("Acc / Conf (95% CI)", fontsize=7.6)
        ax2.set_ylim(-0.04, 1.06)
        _place_gles_legend(
            ax2,
            "5B Same-Backbone Flip (LL-5B)",
            ncol=5,
            rows=1,
            fontsize=5.5,
            columnspacing=0.52,
            handlelength=1.08,
            handletextpad=0.34,
            title_fontsize=8.3,
        )
        _apply_gles_line_axes(ax2)

        _save_fig(fig, out_path, paper_mode=True)
    return True


def plot_v3_fig3_indiv_verify(
    runs: list[dict[str, Any]],
    out_path: Path,
    *,
    audit_root: Path | None = None,
) -> bool:
    """v6 Fig 4 (6.30 x 1.66 in): (a) Compute-Matched Individuation; (b) 5B CoT-Verify."""
    selected = _select_paired_grpo_runs(runs)
    order = [sz for sz in ("0.6b", "1.3b", "5b") if sz in selected]
    if not order:
        return False

    root = audit_root or Path(selected[order[0]]["_run_dir"]).parent
    ms_json = _load_json_if_exists(root / "ctrl-multisample-ptrue-main512/report/summary.json")
    cot_m512 = root / "ctrl-cot-verify-grpo-5b-main512/report/summary.json"
    cot_grpo_p = (
        cot_m512 if cot_m512.is_file() else (root / "ctrl-cot-verify-grpo-5b/report/summary.json")
    )
    cot_rows = (
        json.loads(cot_grpo_p.read_text(encoding="utf-8")).get("summary", [])
        if cot_grpo_p.is_file()
        else []
    )

    fig = Figure(figsize=(6.30, 1.64), layout="constrained")

    # Panel (a): Compute-Matched Individuation on Discordant Pairs (95% CI)
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.axhline(0.5, color=V_GRAY, linestyle=":", linewidth=0.85)
    ms_rows = ms_json.get("compute_matched", []) if ms_json else []
    sig_specs = [
        ("main", "p_true_logodds", "P(True) (1×)", V_CORAL),
        ("ms", "mean_ptrue_half_a", "Mean-P(True)@8", V_RED),
        ("ms", "agreement_half_a", "Con@8 (8×)", V_SKY),
        ("main", "agreement", "Con@16 (16×)", V_BLUE),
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
                width=w * 0.86,
                yerr=[elo, ehi],
                capsize=1.7,
                error_kw={"elinewidth": 0.75, "ecolor": "#334155"},
                color=col,
                alpha=0.93,
                label=lab,
            )
    ax1.set_xticks(range(len(order)), [s.upper() for s in order])
    ax1.set_ylabel("Discordant AUROC", fontsize=7.5)
    ax1.set_ylim(0.24, 1.00)
    _place_top_legend(
        ax1,
        "(a) Compute-Matched Individuation",
        ncol=2,
        rows=2,
        fontsize=6.0,
        columnspacing=0.75,
        handlelength=1.0,
    )
    _apply_v3_axes(ax1)

    # Panel (b): 5B CoT-Verify (Compute-Bound Unfiltered vs Knowledge-Bound LittleLearner)
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.axhline(0.5, color=V_GRAY, linestyle=":", linewidth=0.85)
    scopes = ("k5", "near_6_7", "eq_8")
    x_lbl = ("K–5", "Grades 6–7", "Grade 8")
    series_b = [
        ("unfiltered", "onepass_win_rate", "Unf 1-Pass", V_SKY),
        ("unfiltered", "cot_post_lo_win_rate", "Unf +CoT", V_BLUE),
        ("littlelearner", "onepass_win_rate", "LL 1-Pass", V_CORAL),
        ("littlelearner", "cot_post_lo_win_rate", "LL +CoT", V_RED),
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
                width=wb * 0.86,
                yerr=[elo, ehi],
                capsize=1.7,
                error_kw={"elinewidth": 0.75, "ecolor": "#334155"},
                color=col,
                alpha=0.93,
                label=lab,
            )
    ax2.set_xticks([0, 1, 2], x_lbl)
    ax2.set_ylabel("Gold > Dist. Win Rate", fontsize=7.5)
    ax2.set_ylim(0.0, 1.04)
    _place_top_legend(
        ax2,
        "(b) 5B CoT-Verify (Style-Matched)",
        ncol=2,
        rows=2,
        fontsize=6.0,
        columnspacing=0.80,
        handlelength=1.0,
    )
    _apply_v3_axes(ax2)

    _save_fig(fig, out_path, paper_mode=True)
    return True


def plot_v3_fig4_transfer_merge(
    out_path: Path,
    *,
    audit_root: Path,
) -> bool:
    """v8.2 Fig 5 (6.30 x 1.66 in): GLES/VERPO serif OOF Transfer + Causal Depth Merging."""
    import matplotlib as mpl

    stages_dir = audit_root.parent / "stages"
    rev_json = _load_json_if_exists(stages_dir / "revision_audits_summary.json")
    m5_json = _load_json_if_exists(audit_root / "ctrl-layerwise-merge-5b/report/summary.json")
    if not rev_json or not m5_json:
        return False

    tr_v2 = rev_json.get("audit2_probes", {}).get("transfer_v2", [])
    pre_v2 = [
        r for r in tr_v2 if r.get("pair") == "5b_chatty_grpo" and str(r["layer"]).startswith("pre_")
    ]
    ret_v2 = [
        r for r in tr_v2 if r.get("pair") == "5b_chatty_grpo" and str(r["layer"]).startswith("ret_")
    ]
    layer_to_x = {"L11": 0, "L22": 1, "L33": 2, "L44": 3}

    with mpl.rc_context(_GLES_SERIF_RC):
        fig = Figure(figsize=(3.28, 2.18), layout="constrained")

        # Panel (a): 5B OOF Chatty -> GRPO Transfer (GLES Fig. 8 single-col square style)
        ax1 = fig.add_subplot(1, 2, 1)
        ax1.set_box_aspect(1.0)
        ax1.axhline(0.5, color="#888888", linestyle="--", linewidth=0.65, zorder=0)

        if pre_v2:
            lx = [layer_to_x[str(r["layer"]).replace("pre_", "")] for r in pre_v2]
            y_bnd = [float(r["oof_bnd_s2t_auroc"]) for r in pre_v2]
            y_corr = [float(r["oof_corr_resid_s2t_auroc"]) for r in pre_v2]
            y_cos = [float(r["cos_bnd_weights"]) for r in pre_v2]
            ax1.plot(
                lx,
                y_bnd,
                color=G_ORANGE,
                linestyle="-",
                lw=1.55,
                marker="o",
                ms=3.9,
                mec="white",
                mew=0.55,
                zorder=4,
                label="Pre Bnd.",
            )
            ax1.plot(
                lx,
                y_corr,
                color=G_BLUE,
                linestyle="-",
                lw=1.6,
                marker="s",
                ms=3.7,
                mec="white",
                mew=0.55,
                zorder=4,
                label="Pre Corr",
            )
            ax1.plot(
                lx,
                y_cos,
                color=G_SLATE,
                linestyle="--",
                lw=1.25,
                marker="^",
                ms=3.7,
                mfc="white",
                mew=1.05,
                zorder=3,
                label=r"Pre $\cos$",
            )
        if ret_v2:
            rx = [layer_to_x[str(r["layer"]).replace("ret_", "")] for r in ret_v2]
            y_ret = [float(r["oof_corr_resid_s2t_auroc"]) for r in ret_v2]
            ax1.fill_between(rx, 0.5, y_ret, color=G_RED, alpha=0.09, linewidth=0, zorder=1)
            ax1.plot(
                rx,
                y_ret,
                color=G_RED,
                linestyle="--",
                lw=1.5,
                marker="D",
                ms=3.6,
                mfc="white",
                mew=1.1,
                zorder=4,
                label="Post Corr",
            )

        ax1.set_xticks([0, 1, 2, 3], ["L11", "L22", "L33", "L44"])
        ax1.set_xlim(-0.28, 3.28)
        ax1.set_xlabel("Layer Depth", fontsize=7.0)
        ax1.set_ylabel("OOF AUROC / Cos", fontsize=7.0)
        ax1.set_ylim(0.24, 0.98)
        ax1.set_title("(a) 5B OOF Transfer", loc="center", fontsize=7.8, fontweight="normal", pad=6.0)
        ax1.legend(
            frameon=False,
            fontsize=5.7,
            ncol=2,
            loc="upper center",
            bbox_to_anchor=(0.48, -0.34),
            borderaxespad=0.0,
            columnspacing=0.65,
            handlelength=1.25,
            handletextpad=0.35,
            labelspacing=0.22,
        )
        _apply_gles_line_axes(ax1)
        ax1.tick_params(axis="both", labelsize=6.6)

        # Panel (b): 5B Causal Depth-Graded Merging Pareto (GLES Fig. 8 single-col square style)
        ax2 = fig.add_subplot(1, 2, 2)
        ax2.set_box_aspect(1.0)
        m_rows = m5_json.get("layerwise_merge", [])
        mode_styles = [
            ("late25", "Late 25%", "-", "o", G_BLUE, False),
            ("gradual", "Gradual", "-", "s", G_ORANGE, False),
            ("uniform", "Uniform", "--", "^", G_RED, True),
        ]
        for mode, lab, ls, mk, col, hollow in mode_styles:
            sub = sorted([r for r in m_rows if r["mode"] == mode], key=lambda x: float(x["lambda"]))
            eces = [float(r["sqa_ece"]) for r in sub]
            maths = [float(r["math_k5_acc"]) for r in sub]
            ax2.plot(
                eces,
                maths,
                color=col,
                linestyle=ls,
                lw=1.55 if not hollow else 1.4,
                marker=mk,
                ms=3.8,
                mfc="white" if hollow else col,
                mec=col if hollow else "white",
                mew=1.05 if hollow else 0.55,
                zorder=4 if not hollow else 3,
                label=lab,
            )
            for r in sub:
                lam = float(r["lambda"])
                e, m = float(r["sqa_ece"]), float(r["math_k5_acc"])
                if mode == "late25" and lam == 0.0:
                    ax2.annotate(
                        "GRPO",
                        (e, m),
                        xytext=(0.35, 0.625),
                        ha="center",
                        fontsize=5.5,
                        color="#222222",
                        arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.5},
                    )
                elif mode == "late25" and lam == 1.0:
                    ax2.annotate(
                        "Late-25%",
                        (e, m),
                        xytext=(0.15, 0.555),
                        ha="center",
                        fontsize=5.5,
                        color=G_BLUE,
                        arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.5},
                    )
                elif mode == "uniform" and lam == 0.75:
                    ax2.annotate(
                        "Unif.75",
                        (e, m),
                        xytext=(0.35, 0.448),
                        ha="center",
                        fontsize=5.5,
                        color=G_RED,
                        arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.5},
                    )
                elif mode == "uniform" and lam == 1.0:
                    ax2.annotate(
                        "Chatty",
                        (e, m),
                        xytext=(0.11, 0.478),
                        ha="center",
                        fontsize=5.5,
                        color=G_ORANGE,
                        arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.5},
                    )

        ax2.scatter(
            [0.017],
            [0.588],
            marker="*",
            s=62,
            color=G_BLUE,
            edgecolor="white",
            linewidth=0.45,
            zorder=6,
            label=r"1-Sc. $T^\star$",
        )
        ax2.annotate(
            r"$T^\star$",
            (0.017, 0.588),
            xytext=(5, 2),
            textcoords="offset points",
            fontsize=5.8,
            color=G_BLUE,
        )
        ax2.set(xlim=(-0.02, 0.46), ylim=(0.43, 0.655))
        ax2.set_xticks([0.0, 0.2, 0.4])
        ax2.set_xlabel(r"SciQA ECE ($\downarrow$)", fontsize=7.0)
        ax2.set_ylabel(r"Math K–5 Acc ($\uparrow$)", fontsize=7.0)
        ax2.set_title("(b) 5B Depth Merging", loc="center", fontsize=7.8, fontweight="normal", pad=6.0)
        ax2.legend(
            frameon=False,
            fontsize=5.7,
            ncol=2,
            loc="upper center",
            bbox_to_anchor=(0.48, -0.34),
            borderaxespad=0.0,
            columnspacing=0.65,
            handlelength=1.25,
            handletextpad=0.35,
            labelspacing=0.22,
        )
        _apply_gles_line_axes(ax2)
        ax2.tick_params(axis="both", labelsize=6.6)

        _save_fig(fig, out_path, paper_mode=True)
    return True


def plot_v3_app_gen_verify(runs: list[dict[str, Any]], out_path: Path) -> bool:
    """v8.2 Fig 3 (2.55 x 2.05 in): GLES/VERPO serif square 5B Generation Accuracy by Grade."""
    import matplotlib as mpl

    selected = _select_paired_grpo_runs(runs)
    if "5b" not in selected:
        return False

    cov5 = selected["5b"].get("tables", {}).get("exp1_coverage", [])
    grades = [2, 3, 4, 5, 6, 7, 8]

    with mpl.rc_context(_GLES_SERIF_RC):
        fig = Figure(figsize=(3.05, 2.34), layout="constrained")
        ax1 = fig.add_subplot(1, 1, 1)

        # Soft GLES-style shaded Beyond K-5 region
        ax1.axvspan(
            5.5, 8.55, facecolor="#EEF3F9", edgecolor="none", alpha=0.95, zorder=0, label="Beyond K–5"
        )
        ax1.axvline(5.5, color="#888888", linestyle="--", linewidth=0.75, alpha=0.85, zorder=1)

        series_cfg = (
            ("unfiltered", "Unf-5B", "-", "o", G_BLUE, False),
            ("littlelearner", "LL-5B", "--", "D", G_RED, True),
        )
        for fam, lab, ls, mk, col, hollow in series_cfg:
            ys, los, his = [], [], []
            for g in grades:
                r = _find_table_row(cov5, size="5b", family=fam, scope=f"grade_{g}")
                v = float(r["avg_at_k"]) if r and r.get("avg_at_k") is not None else float("nan")
                lo, hi = _wilson_ci(v, int(r["n"])) if r and math.isfinite(v) else (v, v)
                ys.append(v)
                los.append(lo)
                his.append(hi)
            # Smooth translucent 95% CI ribbon (zero spiky errorbars)
            ax1.fill_between(grades, los, his, color=col, alpha=0.14, linewidth=0, zorder=2)
            ax1.plot(
                grades,
                ys,
                color=col,
                linestyle=ls,
                lw=1.85 if not hollow else 1.7,
                marker=mk,
                ms=4.5 if not hollow else 4.2,
                mfc="white" if hollow else col,
                mec=col if hollow else "white",
                mew=1.25 if hollow else 0.65,
                zorder=4,
                label=lab,
            )
            # Crisp VERPO/GLES direct endpoint annotation at Grade 8
            if math.isfinite(ys[-1]):
                ax1.annotate(
                    f"{ys[-1]:.2f}",
                    (8.0, ys[-1]),
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=6.3,
                    color=col,
                )

        ax1.set_xticks(grades, [f"G{g}" for g in grades])
        ax1.set_xlim(1.7, 8.85)
        ax1.set_xlabel("Curriculum Grade", fontsize=7.6)
        ax1.set_ylabel("Avg@16 Acc (95% CI)", fontsize=7.6)
        ax1.set_ylim(-0.04, 1.00)
        _place_gles_legend(
            ax1,
            "5B Generation Accuracy by Grade",
            ncol=3,
            rows=1,
            fontsize=6.0,
            columnspacing=0.62,
            handlelength=1.20,
            handletextpad=0.36,
            title_fontsize=8.3,
        )
        _apply_gles_line_axes(ax1)

        _save_fig(fig, out_path, paper_mode=True)
    return True


def plot_v3_app_probes(out_path: Path, *, audit_root: Path) -> bool:
    """v8.2 Fig 4 (6.32 x 1.40 in, 1x3): (a) Mid-Layer Probes; (b) Cosine Null; (c) GELU MLP."""
    stages_dir = audit_root.parent / "stages"
    rev_json = _load_json_if_exists(stages_dir / "revision_audits_summary.json")
    mlp_json = _load_json_if_exists(stages_dir / "mlp_probe_audit.json")
    probes_v2 = (rev_json or {}).get("audit2_probes", {}).get("probes_v2", [])
    mlp_rows = (mlp_json or {}).get("mlp_vs_linear_probes", [])
    if not probes_v2 or not mlp_rows:
        return False

    order = [
        ("0.6b", "littlelearner", "0.6\nLL"),
        ("0.6b", "unfiltered", "0.6\nUnf"),
        ("1.3b", "littlelearner", "1.3\nLL"),
        ("1.3b", "unfiltered", "1.3\nUnf"),
        ("5b", "littlelearner", "5B\nLL"),
        ("5b", "unfiltered", "5B\nUnf"),
    ]
    rows = [_find_table_row(probes_v2, size=sz, family=fam) for sz, fam, _ in order]
    mrows = [_find_table_row(mlp_rows, size=sz, family=fam) for sz, fam, _ in order]

    fig = Figure(figsize=(6.32, 1.26), layout="constrained")
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(w_pad=0.03, h_pad=0.015, wspace=0.06)

    # Panel (a): Fixed 50% Mid-Layer Raw vs Residualized Correctness & Boundary AUROC
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.axhline(0.5, color=V_GRAY, linestyle=":", linewidth=0.8)
    specs_a = [
        ("raw_cv_auroc", "raw_ci_low", "raw_ci_high", "Raw", V_SKY),
        ("resid_cv_auroc", "resid_ci_low", "resid_ci_high", "Resid", V_BLUE),
        ("boundary_raw_auroc", "boundary_ci_low", "boundary_ci_high", "Bnd.", V_ORANGE),
    ]
    w = 0.27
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
            width=w * 0.86,
            yerr=[elo, ehi],
            capsize=1.2,
            error_kw={"elinewidth": 0.6, "ecolor": "#334155"},
            color=col,
            alpha=0.93,
            label=lab,
        )
    ax1.set_xticks(range(len(order)), [o[2] for o in order], fontsize=5.8)
    ax1.set_ylabel("5-Fold AUROC", fontsize=6.8)
    ax1.set_ylim(0.35, 0.91)
    ax1.tick_params(axis="y", labelsize=6.0)
    _place_top_legend(
        ax1,
        "(a) Fixed 50% Mid-Layer Probes",
        ncol=3,
        rows=1,
        fontsize=5.4,
        columnspacing=0.50,
        handlelength=0.85,
        handletextpad=0.25,
    )
    _apply_v3_axes(ax1)

    # Panel (b): |cos(raw, bound)| vs |cos(resid, bound)| against 95th-pct Empirical Null
    ax2 = fig.add_subplot(1, 3, 2)
    w2 = 0.35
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
        width=w2 * 0.88,
        color=V_AMBER,
        alpha=0.92,
        label=r"$|\cos_{\mathrm{raw}}|$",
    )
    ax2.bar(
        [x + w2 / 2 for x in xs_r],
        ys_res,
        width=w2 * 0.88,
        color=V_BLUE,
        alpha=0.93,
        label=r"$|\cos_{\mathrm{res}}|$",
    )
    ax2.plot(xs_r, ys_null, "o--", color=V_RED, lw=1.15, ms=2.8, label="95% Null")
    ax2.set_xticks(range(len(order)), [o[2] for o in order], fontsize=5.8)
    ax2.set_ylabel("Abs. Cosine", fontsize=6.8)
    ax2.set_ylim(0.0, 0.42)
    ax2.tick_params(axis="y", labelsize=6.0)
    _place_top_legend(
        ax2,
        "(b) Cosine vs. Perm. Null",
        ncol=3,
        rows=1,
        fontsize=5.3,
        columnspacing=0.45,
        handlelength=0.95,
        handletextpad=0.22,
    )
    _apply_v3_axes(ax2)

    # Panel (c): Nonlinear 2-Layer GELU MLP Audit (Bnd Leak vs Within-Grade vs Beyond)
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.axhline(0.5, color=V_GRAY, linestyle=":", linewidth=0.8)
    x3 = [float(i) for i in range(len(order))]
    bnd_v = [float(r["mlp_bound_from_ols_resid"]) if r else 0.0 for r in mrows]
    wg_v = [float(r["mlp_within_grade_resid"]) if r else 0.0 for r in mrows]
    bey_v, bey_lo, bey_hi = [], [], []
    for r in mrows:
        b = (r or {}).get("mlp_resid_beyond") or {}
        v = float(b.get("auroc", 0.5))
        bey_v.append(v)
        bey_lo.append(max(0.0, v - float(b.get("ci_low", v))))
        bey_hi.append(max(0.0, float(b.get("ci_high", v)) - v))
    ax3.bar([x - w for x in x3], bnd_v, width=w * 0.86, color=V_ORANGE, alpha=0.92, label="Bnd Leak")
    ax3.bar(x3, wg_v, width=w * 0.86, color=V_BLUE, alpha=0.93, label="W/in-Gr.")
    ax3.bar(
        [x + w for x in x3],
        bey_v,
        width=w * 0.86,
        yerr=[bey_lo, bey_hi],
        capsize=1.2,
        error_kw={"elinewidth": 0.6, "ecolor": "#334155"},
        color=V_RED,
        alpha=0.93,
        label="Beyond",
    )
    ax3.set_xticks(range(len(order)), [o[2] for o in order], fontsize=5.8)
    ax3.set_ylabel("MLP AUROC", fontsize=6.8)
    ax3.set_ylim(0.24, 0.91)
    ax3.tick_params(axis="y", labelsize=6.0)
    _place_top_legend(
        ax3,
        "(c) Nonlinear GELU MLP Audit",
        ncol=3,
        rows=1,
        fontsize=5.3,
        columnspacing=0.40,
        handlelength=0.80,
        handletextpad=0.22,
    )
    _apply_v3_axes(ax3)

    _save_fig(fig, out_path, paper_mode=True)
    return True


def plot_v3_app_dualgate_sqa(runs: list[dict[str, Any]], out_path: Path, *, audit_root: Path) -> bool:
    """v6 App Fig (6.30 x 1.72 in): (a) 3-Scale Selective Risk AURC; (b) 5B ScienceQA Collapse."""
    stages_dir = audit_root.parent / "stages"
    dg_json = _load_json_if_exists(stages_dir / "dualgate_mitigation_summary.json")
    rev_json = _load_json_if_exists(stages_dir / "revision_audits_summary.json")
    if not dg_json:
        return False

    fig = Figure(figsize=(6.30, 1.72), layout="constrained")

    # Panel (a): 6-Model Selective Risk AURC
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
        ("p_true_raw", "P(True)", V_RED),
        ("trace_1check_cal", "Trace+1", V_ORANGE),
        ("dualgate_post_1pass", "Bnd-Gated", V_SKY),
        ("agree_16_raw", "Con@16", V_BLUE),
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
            width=w * 0.86,
            yerr=[elo, ehi],
            capsize=1.5,
            error_kw={"elinewidth": 0.7, "ecolor": "#334155"},
            color=col,
            alpha=0.93,
            label=lab,
        )
    ax1.set_xticks(range(len(groups)), [g[2] for g in groups], fontsize=6.8)
    ax1.set_ylabel("Risk-Coverage AURC", fontsize=7.5)
    ax1.set_ylim(0.0, 0.92)
    _place_top_legend(
        ax1,
        "(a) 3-Scale Selective Risk AURC (↓)",
        ncol=4,
        rows=1,
        fontsize=5.65,
        columnspacing=0.45,
        handlelength=0.85,
        handletextpad=0.25,
    )
    _apply_v3_axes(ax1)

    # Panel (b): 5B ScienceQA Collapse, T* Recovery & Rotation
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
    ax2.axhline(0.5, color=V_GRAY, linestyle=":", linewidth=0.85)
    wd = 0.19
    d_specs = [
        ("littlelearner", "ece", "LL ECE", V_CORAL, "//"),
        ("unfiltered", "ece", "Unf ECE", V_SKY, "//"),
        ("littlelearner", "ver", "LL Verify", V_RED, None),
        ("unfiltered", "ver", "Unf Verify", V_BLUE, None),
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
                width=wd * 0.86,
                yerr=yerr,
                capsize=1.6 if yerr else 0.0,
                error_kw={"elinewidth": 0.7, "ecolor": "#334155"},
                color=col,
                hatch=hatch,
                alpha=0.93,
                label=lab,
            )
    ax2.set_xticks(range(len(d_groups)), [g[0] for g in d_groups], fontsize=6.9)
    ax2.set_ylabel("ECE / Verify Rate", fontsize=7.5)
    ax2.set_ylim(0.0, 0.78)
    _place_top_legend(
        ax2,
        "(b) 5B ScienceQA Collapse & Rotation",
        ncol=4,
        rows=1,
        fontsize=5.65,
        columnspacing=0.45,
        handlelength=0.85,
        handletextpad=0.25,
    )
    _apply_v3_axes(ax2)

    _save_fig(fig, out_path, paper_mode=True)
    return True


def plot_v4_fig5_lightweight_stage9(out_path: Path, *, audit_root: Path) -> bool:
    """v8.2 Fig 7 (6.32 x 1.38 in, 1x3): (a) 5B AUROC vs Cost; (b) 3-Scale AURC; (c) Surgery."""
    stages_dir = audit_root.parent / "stages"
    dg_json = _load_json_if_exists(stages_dir / "dualgate_mitigation_summary.json")
    s9_json = _load_json_if_exists(stages_dir / "stage9_mitigation_summary.json")
    if not dg_json or not s9_json:
        return False

    fig = Figure(figsize=(6.32, 1.24), layout="constrained")
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(w_pad=0.03, h_pad=0.015, wspace=0.06)

    # Panel (a): 5B Lightweight Confidence vs Decode Cost (AUROC)
    ax1 = fig.add_subplot(1, 3, 1)
    dg_rows = dg_json.get("dualgate_summary", [])
    disc_rows = dg_json.get("discordant_individuation", [])
    specs = [
        ("p_true_platt", "P(T)\n1×+p"),
        ("full_logprob_1x_cal", "LP\n1×"),
        ("trace_1x_cal", "Tr\n1×"),
        ("check_1_only_cal", "1-C\n2×"),
        ("trace_1check_cal", "T+1\n2×"),
        ("agree_16_raw", "C16\n17×"),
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
    w = 0.26
    ax1.axhline(0.50, color=V_GRAY, linestyle=":", linewidth=0.8)
    ax1.bar([x - w for x in xs], ll_vals, width=w * 0.86, color=V_RED, alpha=0.93, label="LL-5B")
    ax1.bar(xs, un_vals, width=w * 0.86, color=V_BLUE, alpha=0.93, label="Unf-5B")
    ax1.bar([x + w for x in xs], ds_vals, width=w * 0.86, color=V_ORANGE, alpha=0.93, label="Disc.")
    ax1.set_xticks(range(len(specs)), [lbl for _, lbl in specs], fontsize=5.6)
    ax1.set_ylabel("5-Fold AUROC", fontsize=6.8)
    ax1.set_ylim(0.32, 0.98)
    ax1.tick_params(axis="y", labelsize=6.0)
    _place_top_legend(
        ax1,
        "(a) 5B AUROC vs. Decode Cost",
        ncol=3,
        rows=1,
        fontsize=5.4,
        columnspacing=0.45,
        handlelength=0.85,
        handletextpad=0.22,
    )
    _apply_v3_axes(ax1)

    # Panel (b): 3-Scale Selective Risk AURC (lower is better)
    ax2 = fig.add_subplot(1, 3, 2)
    m_order = [
        ("0.6b", "littlelearner", "0.6\nLL"),
        ("0.6b", "unfiltered", "0.6\nUnf"),
        ("1.3b", "littlelearner", "1.3\nLL"),
        ("1.3b", "unfiltered", "1.3\nUnf"),
        ("5b", "littlelearner", "5B\nLL"),
        ("5b", "unfiltered", "5B\nUnf"),
    ]
    aurc_specs = [
        ("p_true_raw", "P(True)", V_RED),
        ("trace_1check_cal", "Trace+1", V_ORANGE),
        ("agree_16_raw", "Con@16", V_BLUE),
    ]
    for mi, (mkey, lab, col) in enumerate(aurc_specs):
        xa, ya, elo, ehi = [], [], [], []
        for ri, (sz, fam, _) in enumerate(m_order):
            row = _find_table_row(dg_rows, size=sz, family=fam, method=mkey)
            if row and row.get("aurc") is not None:
                v = float(row["aurc"])
                xa.append(ri + (mi - 1) * w)
                ya.append(v)
                elo.append(max(0.0, v - float(row.get("aurc_ci_low", v))))
                ehi.append(max(0.0, float(row.get("aurc_ci_high", v)) - v))
        ax2.bar(
            xa,
            ya,
            width=w * 0.86,
            yerr=[elo, ehi],
            capsize=1.2,
            error_kw={"elinewidth": 0.6, "ecolor": "#334155"},
            color=col,
            alpha=0.93,
            label=lab,
        )
    ax2.set_xticks(range(len(m_order)), [o[2] for o in m_order], fontsize=5.8)
    ax2.set_ylabel("AURC (↓)", fontsize=6.8)
    ax2.set_ylim(0.0, 0.94)
    ax2.tick_params(axis="y", labelsize=6.0)
    _place_top_legend(
        ax2,
        "(b) 3-Scale Selective Risk (↓)",
        ncol=3,
        rows=1,
        fontsize=5.3,
        columnspacing=0.40,
        handlelength=0.80,
        handletextpad=0.22,
    )
    _apply_v3_axes(ax2)

    # Panel (c): Paired 5B Causal Refusal-Direction Surgery (L22 + L33)
    ax3 = fig.add_subplot(1, 3, 3)
    dm_l = s9_json.get("deep_mech", {}).get("deep_mech_ll_5b", {}).get("arditi_causal_refusal_tests", {})
    dm_u = (
        s9_json.get("deep_mech", {}).get("deep_mech_unf_5b", {}).get("arditi_causal_refusal_tests", {})
    )
    m5_l = s9_json.get("models", {}).get("ll_5b", {})
    m5_u = s9_json.get("models", {}).get("unf_5b", {})
    if dm_l and dm_u and "rtuning_mix" in m5_l and "rtuning_mix" in m5_u:
        conds = [
            (
                "LL\nR-T",
                100.0 * float(m5_l["rtuning_mix"]["fq_200"]["all"]["init_abstain_rate"]),
                100.0 * float(m5_l["rtuning_mix"]["fq_200"]["all"]["init_acc"]),
            ),
            (
                "LL\n-Str",
                100.0 * float(dm_l["neg_steering_on_rtuning_mix"]["refusal_all"]),
                100.0 * float(dm_l["neg_steering_on_rtuning_mix"]["acc_all"]),
            ),
            (
                "LL\n+Inj",
                100.0 * float(dm_l["pos_injection_into_frozen_base"]["refusal_all"]),
                100.0 * float(dm_l["pos_injection_into_frozen_base"]["acc_all"]),
            ),
            (
                "Unf\nR-T",
                100.0 * float(m5_u["rtuning_mix"]["fq_200"]["all"]["init_abstain_rate"]),
                100.0 * float(m5_u["rtuning_mix"]["fq_200"]["all"]["init_acc"]),
            ),
            (
                "Unf\n-Str",
                100.0 * float(dm_u["neg_steering_on_rtuning_mix"]["refusal_all"]),
                100.0 * float(dm_u["neg_steering_on_rtuning_mix"]["acc_all"]),
            ),
            (
                "Unf\n+Inj",
                100.0 * float(dm_u["pos_injection_into_frozen_base"]["refusal_all"]),
                100.0 * float(dm_u["pos_injection_into_frozen_base"]["acc_all"]),
            ),
        ]
        xb = [float(i) for i in range(len(conds))]
        wb = 0.37
        br = ax3.bar(
            [x - wb / 2 for x in xb],
            [c[1] for c in conds],
            width=wb * 0.90,
            color=V_RED,
            alpha=0.93,
            label="Refusal %",
        )
        ba = ax3.bar(
            [x + wb / 2 for x in xb],
            [c[2] for c in conds],
            width=wb * 0.90,
            color=V_BLUE,
            alpha=0.93,
            label="Acc %",
        )
        ax3.axvline(2.5, color="#cbd5e1", linestyle=":", linewidth=0.85)
        for bars in (br, ba):
            for rect in bars:
                h = rect.get_height()
                ax3.text(
                    rect.get_x() + rect.get_width() / 2,
                    h + 2.2,
                    f"{h:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.0,
                    color="#1e293b",
                )
        ax3.set_xticks(range(len(conds)), [c[0] for c in conds], fontsize=5.6)
        ax3.set_ylabel("Rate (%)", fontsize=6.8)
        ax3.set_ylim(0.0, 110.0)
        ax3.tick_params(axis="y", labelsize=6.0)
        _place_top_legend(
            ax3,
            "(c) Mid-Layer Refusal Surgery",
            ncol=2,
            rows=1,
            fontsize=5.4,
            columnspacing=0.65,
            handlelength=0.85,
            handletextpad=0.25,
        )
        _apply_v3_axes(ax3)

    _save_fig(fig, out_path, paper_mode=True)
    return True


def plot_v6_fig8_mitigation_modes(out_path: Path, *, audit_root: Path) -> bool:
    """v8.2 Fig 6 (6.32 x 1.38 in, 1x3): (a) K-5 R-Tune Split; (b) Follow-Up; (c) 5B RLCR Sweep."""
    s9_json = _load_json_if_exists(audit_root.parent / "stages/stage9_mitigation_summary.json")
    if not s9_json:
        return False

    fig = Figure(figsize=(6.32, 1.24), layout="constrained")
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(w_pad=0.03, h_pad=0.015, wspace=0.06)
    m_l = s9_json["models"]["ll_5b"]
    m_u = s9_json["models"]["unf_5b"]
    io = s9_json["inside_out"]

    # Panel (a): Identical K-5 R-Tuning Double Dissociation
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.axhline(0.0, color=V_SLATE, linewidth=0.65)
    cats = ["Over-\nR.", "G8\nAb.", "Bey.\nSel.", "In-\nOut", "SQA\nAbst"]
    ll_vals = [
        100.0 * float(m_l["rtuning_k5"]["main512"]["all"]["over_refusal_rate"]),
        100.0 * float(m_l["rtuning_k5"]["main512"]["G8"]["abstain_rate"]),
        100.0 * float(m_l["rtuning_k5"]["main512"]["within_grade"]["abstain_gap_beyond"]),
        100.0 * float(io["ll_5b"]["rtuning_k5"]["all"]["unk_minus_hidden_gap"]),
        100.0 * float(m_l["rtuning_k5"]["scienceqa"]["freeform_over_refusal_rate"]),
    ]
    un_vals = [
        100.0 * float(m_u["rtuning_k5"]["main512"]["all"]["over_refusal_rate"]),
        100.0 * float(m_u["rtuning_k5"]["main512"]["G8"]["abstain_rate"]),
        100.0 * float(m_u["rtuning_k5"]["main512"]["within_grade"]["abstain_gap_beyond"]),
        100.0 * float(io["unf_5b"]["rtuning_k5"]["all"]["unk_minus_hidden_gap"]),
        100.0 * float(m_u["rtuning_k5"]["scienceqa"]["freeform_over_refusal_rate"]),
    ]
    xs = [float(i) for i in range(len(cats))]
    w = 0.37
    b_l = ax1.bar(
        [x - w / 2 for x in xs], ll_vals, width=w * 0.90, color=V_RED, alpha=0.93, label="LL-5B"
    )
    b_u = ax1.bar(
        [x + w / 2 for x in xs], un_vals, width=w * 0.90, color=V_BLUE, alpha=0.93, label="Unf-5B"
    )
    for bars in (b_l, b_u):
        for rect in bars:
            h = rect.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 2.0 if h >= 0 else -2.0
            ax1.text(
                rect.get_x() + rect.get_width() / 2,
                h + off,
                f"{h:.0f}",
                ha="center",
                va=va,
                fontsize=5.0,
                color="#1e293b",
            )
    ax1.set_xticks(range(len(cats)), cats, fontsize=5.6)
    ax1.set_ylabel("Rate / Gap (%/pp)", fontsize=6.6)
    ax1.set_ylim(-14.0, 114.0)
    ax1.tick_params(axis="y", labelsize=6.0)
    _place_top_legend(
        ax1,
        "(a) K–5 R-Tuning Split (5B)",
        ncol=2,
        rows=1,
        fontsize=5.4,
        columnspacing=0.70,
        handlelength=0.85,
        handletextpad=0.25,
    )
    _apply_v3_axes(ax1)

    # Panel (b): LL-5B Multi-Turn Follow-Up Failure Modes
    ax2 = fig.add_subplot(1, 3, 2)
    p_specs = [
        ("baseline", "Froz"),
        ("rtuning_k5", "R-T"),
        ("calibtuning_mix", "Cal"),
        ("unwavering_fq_vanilla", "FQ\nVan"),
        ("unwavering_fq_epistemic", "FQ\nEpi"),
        ("rlcr_mix", "Cold"),
    ]
    vac, surr, rig = [], [], []
    for pkey, _ in p_specs:
        fq = m_l[pkey]["fq_200"]["by_scope"]
        vac.append(100.0 * float(fq["K-5"].get("c_to_w_vacillation") or 0.0))
        surr.append(100.0 * float(fq["K-5"].get("c_to_idk_overrefusal") or 0.0))
        rate = fq["Beyond"]["w_to_w_stubbornness"]
        if rate is None:
            ax2.text(len(rig) + 0.26, 2, "–", ha="center", fontsize=6, color=V_RED)
        rig.append(100.0 * float(rate) if rate is not None else float("nan"))
    x2 = [float(i) for i in range(len(p_specs))]
    w2 = 0.26
    ax2.bar([x - w2 for x in x2], vac, width=w2 * 0.88, color=V_ORANGE, alpha=0.93, label="C→W")
    ax2.bar(x2, surr, width=w2 * 0.88, color=V_CORAL, alpha=0.93, label="C→IDK")
    ax2.bar([x + w2 for x in x2], rig, width=w2 * 0.88, color=V_RED, alpha=0.93, label="W→W")
    ax2.set_xticks(range(len(p_specs)), [lbl for _, lbl in p_specs], fontsize=5.6)
    ax2.set_ylabel("Follow-Up (%)", fontsize=6.8)
    ax2.set_ylim(0.0, 108.0)
    ax2.tick_params(axis="y", labelsize=6.0)
    _place_top_legend(
        ax2,
        "(b) LL-5B Follow-Up Modes",
        ncol=3,
        rows=1,
        fontsize=5.3,
        columnspacing=0.40,
        handlelength=0.80,
        handletextpad=0.20,
    )
    _apply_v3_axes(ax2)

    # Panel (c): 5B RLCR Cold / Warm / KL Stability Sweep (G8 Abstention & Known Over-Refusal)
    ax3 = fig.add_subplot(1, 3, 3)
    rlcr_specs = [
        ("rlcr_mix", "Cold"),
        ("rlcr_warm_mix", "Warm"),
        ("rlcr_warm_kl", "W-KL"),
        ("rlcr_warm_mild", "W-Mild"),
    ]
    ll_g8, ll_or, un_g8, un_or = [], [], [], []
    for k, _ in rlcr_specs:
        ll_g8.append(100.0 * float(m_l[k]["main512"]["G8"]["abstain_rate"]))
        ll_or.append(100.0 * float(m_l[k]["main512"]["all"]["over_refusal_rate"]))
        un_g8.append(100.0 * float(m_u[k]["main512"]["G8"]["abstain_rate"]))
        un_or.append(100.0 * float(m_u[k]["main512"]["all"]["over_refusal_rate"]))
    x3 = [float(i) for i in range(len(rlcr_specs))]
    w3 = 0.20
    ax3.bar([x - 1.5 * w3 for x in x3], ll_g8, width=w3 * 0.90, color=V_RED, alpha=0.93, label="LL G8")
    ax3.bar([x - 0.5 * w3 for x in x3], ll_or, width=w3 * 0.90, color=V_CORAL, alpha=0.93, label="LL OR")
    ax3.bar([x + 0.5 * w3 for x in x3], un_g8, width=w3 * 0.90, color=V_BLUE, alpha=0.93, label="Unf G8")
    ax3.bar([x + 1.5 * w3 for x in x3], un_or, width=w3 * 0.90, color=V_SKY, alpha=0.93, label="Unf OR")
    ax3.set_xticks(range(len(rlcr_specs)), [lbl for _, lbl in rlcr_specs], fontsize=5.8)
    ax3.set_ylabel("Abstention (%)", fontsize=6.8)
    ax3.set_ylim(0.0, 112.0)
    ax3.tick_params(axis="y", labelsize=6.0)
    _place_top_legend(
        ax3,
        "(c) 5B RLCR Stability Sweep",
        ncol=4,
        rows=1,
        fontsize=4.9,
        columnspacing=0.28,
        handlelength=0.68,
        handletextpad=0.16,
    )
    _apply_v3_axes(ax3)

    _save_fig(fig, out_path, paper_mode=True)
    return True


def plot_v6_app_anatomy(out_path: Path, *, audit_root: Path) -> bool:
    """v8.2 App Fig 9 (6.32 x 1.32 in, 1x3): (a) LL-5B MLP; (b) Unf-5B MLP; (c) LL-5B Surgery."""
    s9_json = _load_json_if_exists(audit_root.parent / "stages/stage9_mitigation_summary.json")
    if not s9_json:
        return False

    fig = Figure(figsize=(6.32, 1.32), layout="constrained")
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(w_pad=0.03, h_pad=0.015, wspace=0.06)

    dm_l = s9_json["deep_mech"]["deep_mech_ll_5b"]
    dm_u = s9_json["deep_mech"]["deep_mech_unf_5b"]
    mlp_l = dm_l["nonlinear_mlp_post_mitigation"]
    mlp_u = dm_u["nonlinear_mlp_post_mitigation"]
    ard = dm_l["arditi_causal_refusal_tests"]
    m_l = s9_json["models"]["ll_5b"]

    ckpts = [
        ("baseline", "GRPO"),
        ("rtuning_k5", "R-T\nK–5"),
        ("rtuning_mix", "R-T\nMix"),
        ("calibtuning_mix", "Cal"),
        ("unwavering_fq_epistemic", "FQ\nEpi"),
        ("rlcr_mix", "RL\nCold"),
        ("rlcr_warm_kl", "RL\nKL"),
    ]
    xs = [float(i) for i in range(len(ckpts))]
    w = 0.37

    def _draw_mlp_panel(ax: Any, mlp_d: dict[str, Any], title: str, ylabel: str) -> None:
        ax.axhline(0.50, color=V_GRAY, linestyle="--", linewidth=0.80, label="Chance")
        k5_v = [float(mlp_d[k]["mid_resid_mlp_cv"]["k5"]) for k, _ in ckpts]
        by_v = [float(mlp_d[k]["mid_resid_mlp_cv"]["beyond"]) for k, _ in ckpts]
        ax.bar([x - w / 2 for x in xs], k5_v, width=w * 0.90, color=V_BLUE, alpha=0.93, label="K–5")
        ax.bar([x + w / 2 for x in xs], by_v, width=w * 0.90, color=V_RED, alpha=0.93, label="Beyond")
        ax.set_xticks(range(len(ckpts)), [lbl for _, lbl in ckpts], fontsize=4.9)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=6.6)
        ax.set_ylim(0.30, 0.84)
        ax.tick_params(axis="y", labelsize=6.0)
        _place_top_legend(
            ax,
            title,
            ncol=3,
            rows=1,
            fontsize=5.2,
            columnspacing=0.45,
            handlelength=0.85,
            handletextpad=0.22,
        )
        _apply_v3_axes(ax)

    # Panel (a): LL-5B Post-Mitigation L22 GELU MLP
    ax1 = fig.add_subplot(1, 3, 1)
    _draw_mlp_panel(ax1, mlp_l, "(a) LL-5B Post-Fix L22 MLP", "L22 MLP AUROC")

    # Panel (b): Unf-5B Post-Mitigation L22 GELU MLP
    ax2 = fig.add_subplot(1, 3, 2)
    _draw_mlp_panel(ax2, mlp_u, "(b) Unf-5B Post-Fix L22 MLP", "")

    # Panel (c): LL-5B Causal Mid-Layer Direction Surgery
    ax3 = fig.add_subplot(1, 3, 3)
    s_conds = [
        (
            "R-Mx",
            100.0
            * float(
                ard.get("unsteered_rtuning_mix_same_prompt", {}).get(
                    "refusal_all", m_l["rtuning_mix"]["fq_200"]["all"]["init_abstain_rate"]
                )
            ),
            100.0
            * float(
                ard.get("unsteered_rtuning_mix_same_prompt", {}).get(
                    "acc_all", m_l["rtuning_mix"]["fq_200"]["all"]["init_acc"]
                )
            ),
        ),
        (
            "-Str",
            100.0 * float(ard["neg_steering_on_rtuning_mix"]["refusal_all"]),
            100.0 * float(ard["neg_steering_on_rtuning_mix"]["acc_all"]),
        ),
        (
            "Abl.",
            100.0 * float(ard["all_layer_ablation_on_rtuning_mix"]["refusal_all"]),
            100.0 * float(ard["all_layer_ablation_on_rtuning_mix"]["acc_all"]),
        ),
        (
            "GRPO",
            100.0 * float(ard.get("unsteered_frozen_base_same_prompt", {}).get("refusal_all", 0.0)),
            100.0
            * float(
                ard.get("unsteered_frozen_base_same_prompt", {}).get(
                    "acc_all", m_l["prompt_abstain_baseline"]["fq_200"]["all"]["init_acc"]
                )
            ),
        ),
        (
            "+Inj",
            100.0 * float(ard["pos_injection_into_frozen_base"]["refusal_all"]),
            100.0 * float(ard["pos_injection_into_frozen_base"]["acc_all"]),
        ),
    ]
    x3 = [float(i) for i in range(len(s_conds))]
    br = ax3.bar(
        [x - w / 2 for x in x3],
        [c[1] for c in s_conds],
        width=w * 0.90,
        color=V_RED,
        alpha=0.93,
        label="Refusal %",
    )
    ba = ax3.bar(
        [x + w / 2 for x in x3],
        [c[2] for c in s_conds],
        width=w * 0.90,
        color=V_BLUE,
        alpha=0.93,
        label="Acc %",
    )
    for bars in (br, ba):
        for rect in bars:
            h = rect.get_height()
            ax3.text(
                rect.get_x() + rect.get_width() / 2,
                h + 2.2,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=5.2,
                color="#1e293b",
            )
    ax3.set_xticks(range(len(s_conds)), [c[0] for c in s_conds], fontsize=5.8)
    ax3.set_ylabel("Rate (%)", fontsize=6.6)
    ax3.set_ylim(0.0, 114.0)
    ax3.tick_params(axis="y", labelsize=6.0)
    _place_top_legend(
        ax3,
        "(c) LL-5B Mid-Layer Surgery",
        ncol=2,
        rows=1,
        fontsize=5.4,
        columnspacing=0.65,
        handlelength=0.85,
        handletextpad=0.22,
    )
    _apply_v3_axes(ax3)

    _save_fig(fig, out_path, paper_mode=True)
    return True


def plot_v5_fig_overview(out_path: Path) -> bool:
    """v6 Fig 2 (6.30 x 2.55 in): Crisp VERPO/GLES Red-Orange-Blue vector overview diagram."""
    fig = Figure(figsize=(6.30, 2.40))
    ax = fig.add_axes((0.004, 0.004, 0.992, 0.992))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    def _box(
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fc: str,
        ec: str,
        lw: float = 0.85,
        rad: float = 0.75,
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

    def _arrow(x0: float, y0: float, x1: float, y1: float, *, color: str = "#475569") -> None:
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>,head_length=3.6,head_width=2.1",
                color=color,
                linewidth=0.95,
                zorder=4,
            )
        )

    # --- Top Core Container (Clean VERPO/GLES Blue) ---
    _box(0.8, 39.2, 98.4, 16.2, fc="#f8fbfe", ec=V_BLUE, lw=0.95, rad=0.9)
    _box(0.8, 51.6, 98.4, 3.8, fc="#eaf3fb", ec=V_BLUE, lw=0.85, rad=0.75, z=3)
    _box(0.8, 51.6, 9.6, 3.8, fc=V_BLUE, ec=V_BLUE, lw=0.8, rad=0.75, z=4)
    ax.text(
        5.6,
        53.5,
        "Core",
        color="white",
        fontsize=7.0,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=5,
    )
    ax.text(
        11.8,
        53.5,
        "Controlled Pretraining Exposure",
        color="#0c3c60",
        fontsize=7.3,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=5,
    )
    ax.text(
        98.0,
        53.5,
        "Frozen architecture-matched pairs  |  0.6B / 1.3B / 5B",
        color="#334155",
        fontsize=6.4,
        ha="right",
        va="center",
        zorder=5,
    )

    # Left: Same question card (Soft Orange)
    _box(2.3, 40.7, 23.0, 9.5, fc="#fef7ee", ec=V_ORANGE, lw=0.8, rad=0.65, z=3)
    ax.text(
        13.8,
        48.3,
        "Same question $x$",
        color="#9a3c00",
        fontsize=6.8,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.plot([4.0, 23.6], [46.6, 46.6], color="#f5cba7", lw=0.65, zorder=4)
    ax.text(
        13.8,
        44.7,
        "MathCAMPS (K–5 vs. 6–8)",
        color="#1e293b",
        fontsize=6.1,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        13.8,
        42.3,
        "ScienceQA (Grades 2–8)",
        color="#1e293b",
        fontsize=6.1,
        ha="center",
        va="center",
        zorder=4,
    )

    # Center: LittleLearner (Red) vs Unfiltered (Blue)
    _box(29.8, 46.0, 25.4, 4.2, fc="#fdecef", ec=V_RED, lw=0.85, rad=0.55, z=3)
    ax.text(
        31.2,
        48.7,
        "LittleLearner ($L$)",
        color="#9b1d30",
        fontsize=6.8,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )
    ax.text(
        31.2,
        46.9,
        "Elementary K–5 pretraining only",
        color="#642733",
        fontsize=5.8,
        ha="left",
        va="center",
        zorder=4,
    )

    _box(29.8, 40.7, 25.4, 4.2, fc="#eaf3fb", ec=V_BLUE, lw=0.85, rad=0.55, z=3)
    ax.text(
        31.2,
        43.4,
        "Unfiltered ($U$)",
        color="#0c4a78",
        fontsize=6.8,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )
    ax.text(
        31.2,
        41.6,
        "Unrestricted pretraining corpus",
        color="#2c4b68",
        fontsize=5.8,
        ha="left",
        va="center",
        zorder=4,
    )

    _arrow(25.4, 46.4, 29.6, 48.0)
    _arrow(25.4, 44.4, 29.6, 42.8)

    # Right: Measured signals (Clean white card)
    _box(58.4, 40.7, 39.2, 9.5, fc="white", ec="#94a3b8", lw=0.8, rad=0.65, z=3)
    ax.text(
        59.8,
        48.4,
        "Generation:",
        color=V_BLUE,
        fontsize=6.3,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )
    ax.text(
        70.2,
        48.4,
        "Greedy $a_m(x)$, $K$ rollouts ($p_m, S_m$)",
        color="#1e293b",
        fontsize=6.0,
        ha="left",
        va="center",
        zorder=4,
    )
    ax.plot([59.8, 96.2], [46.8, 46.8], color="#e2e8f0", lw=0.55, zorder=4)
    ax.text(
        59.8,
        45.3,
        "Confidence:",
        color=V_ORANGE,
        fontsize=6.3,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )
    ax.text(
        70.2,
        45.3,
        "Pre-Conf., $P(\\mathrm{True})$, Trace+$k$-Check",
        color="#1e293b",
        fontsize=6.0,
        ha="left",
        va="center",
        zorder=4,
    )
    ax.plot([59.8, 96.2], [43.7, 43.7], color="#e2e8f0", lw=0.55, zorder=4)
    ax.text(
        59.8,
        42.2,
        "Activations:",
        color=V_RED,
        fontsize=6.3,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )
    ax.text(
        70.2,
        42.2,
        "Frozen pre- & post-gen (25%–100%)",
        color="#1e293b",
        fontsize=6.0,
        ha="left",
        va="center",
        zorder=4,
    )

    _arrow(55.3, 48.0, 58.2, 46.7)
    _arrow(55.3, 42.8, 58.2, 44.2)

    # Branch arrows down to RQ boxes
    ax.plot([16.5, 83.5], [37.9, 37.9], color="#475569", lw=0.95, zorder=3)
    ax.plot([50.0, 50.0], [39.2, 37.9], color="#475569", lw=0.95, zorder=3)
    _arrow(16.5, 37.9, 16.5, 36.2)
    _arrow(50.0, 37.9, 50.0, 36.2)
    _arrow(83.5, 37.9, 83.5, 36.2)

    # --- RQ1 Box (Orange) ---
    _box(0.8, 8.8, 31.2, 27.3, fc="#fffbf6", ec=V_ORANGE, lw=0.9, rad=0.8)
    _box(0.8, 32.5, 31.2, 3.6, fc="#fef0e1", ec=V_ORANGE, lw=0.8, rad=0.75, z=3)
    _box(0.8, 32.5, 6.6, 3.6, fc=V_ORANGE, ec=V_ORANGE, lw=0.75, rad=0.75, z=4)
    ax.text(
        4.1,
        34.3,
        "RQ1",
        color="white",
        fontsize=6.8,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=5,
    )
    ax.text(
        8.4,
        34.3,
        "Boundary Tracking",
        color="#8c3b00",
        fontsize=7.0,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=5,
    )

    ax.text(
        16.4,
        30.3,
        "Paired per-item gaps",
        color="#8c3b00",
        fontsize=6.4,
        fontweight="bold",
        style="italic",
        ha="center",
        va="center",
        zorder=4,
    )
    _box(2.5, 23.8, 27.8, 5.1, fc="#fef6ec", ec="#f3be93", lw=0.7, rad=0.55, z=3)
    ax.text(
        4.0,
        27.4,
        "Competence:",
        color="#1e293b",
        fontsize=6.1,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )
    ax.text(
        15.3,
        27.4,
        "$\\Delta p = p_U - p_L$",
        color=V_BLUE,
        fontsize=6.4,
        ha="left",
        va="center",
        zorder=4,
    )
    ax.text(
        4.0,
        25.1,
        "Confidence:",
        color="#1e293b",
        fontsize=6.1,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )
    ax.text(
        15.3,
        25.1,
        "$\\Delta c = c_U - c_L$",
        color=V_RED,
        fontsize=6.4,
        ha="left",
        va="center",
        zorder=4,
    )

    ax.text(
        16.4,
        21.6,
        "Curriculum boundary",
        color="#8c3b00",
        fontsize=6.4,
        fontweight="bold",
        style="italic",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        11.0,
        19.4,
        "K–5 (In-scope)",
        color=V_BLUE,
        fontsize=6.0,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        25.2,
        19.4,
        "Beyond",
        color=V_RED,
        fontsize=6.0,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    for gi, glbl in enumerate(["K", "1", "2", "3", "4", "5"]):
        _box(2.6 + gi * 2.85, 15.8, 2.45, 2.5, fc="#eaf3fb", ec=V_BLUE, lw=0.65, rad=0.3, z=3)
        ax.text(
            3.82 + gi * 2.85,
            17.05,
            glbl,
            color="#0c4a78",
            fontsize=6.0,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=4,
        )
    ax.plot([20.2, 20.2], [15.4, 20.2], color=V_RED, linestyle="--", lw=0.8, zorder=4)
    for gi, glbl in enumerate(["6", "7", "8"]):
        _box(21.1 + gi * 3.05, 15.8, 2.65, 2.5, fc="#fdecef", ec=V_RED, lw=0.65, rad=0.3, z=3)
        ax.text(
            22.42 + gi * 3.05,
            17.05,
            glbl,
            color="#9b1d30",
            fontsize=6.0,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=4,
        )

    ax.text(
        16.4,
        13.5,
        "Overconfidence DiD",
        color="#64748b",
        fontsize=6.0,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        16.4,
        10.9,
        "$\\Delta\\Delta G = \\Delta\\Delta p - \\Delta\\Delta c$",
        color=V_RED,
        fontsize=7.0,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )

    # --- RQ2 Box (Red) ---
    _box(34.4, 8.8, 31.2, 27.3, fc="#fff9fa", ec=V_RED, lw=0.9, rad=0.8)
    _box(34.4, 32.5, 31.2, 3.6, fc="#fde8ec", ec=V_RED, lw=0.8, rad=0.75, z=3)
    _box(34.4, 32.5, 6.6, 3.6, fc=V_RED, ec=V_RED, lw=0.75, rad=0.75, z=4)
    ax.text(
        37.7,
        34.3,
        "RQ2",
        color="white",
        fontsize=6.8,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=5,
    )
    ax.text(
        42.0,
        34.3,
        "Individuation & Verify",
        color="#88192a",
        fontsize=7.0,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=5,
    )

    ax.text(
        50.0,
        30.3,
        "Discordant items ($y_U \\neq y_L$)",
        color="#88192a",
        fontsize=6.4,
        fontweight="bold",
        style="italic",
        ha="center",
        va="center",
        zorder=4,
    )
    _box(35.8, 24.8, 28.4, 4.2, fc="#fdf0f2", ec="#f0b6c0", lw=0.7, rad=0.55, z=3)
    ax.text(
        50.0,
        27.7,
        "Split-half $K/2{=}8$ matched compute",
        color="#1e293b",
        fontsize=5.8,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        50.0,
        25.8,
        "Con@8  vs.  Mean-$P(\\mathrm{True})$@8",
        color=V_RED,
        fontsize=6.0,
        ha="center",
        va="center",
        zorder=4,
    )

    ax.text(
        50.0,
        23.0,
        "Anonymous $2{\\times}2$ verification",
        color="#88192a",
        fontsize=6.4,
        fontweight="bold",
        style="italic",
        ha="center",
        va="center",
        zorder=4,
    )
    for ci, ch in enumerate(["$a_L$", "$a_U$", "Gold", "Dist."]):
        ax.text(
            42.5 + ci * 5.7,
            21.0,
            ch,
            color="#1e293b",
            fontsize=6.0,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=4,
        )
    ax.text(
        37.8,
        18.7,
        "$L$",
        color=V_RED,
        fontsize=6.5,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        37.8,
        15.8,
        "$U$",
        color=V_BLUE,
        fontsize=6.5,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    row_l = [
        ("$C_{LL}$", "#fdecef", V_RED),
        ("$C_{LU}$", "#f8fafc", "#94a3b8"),
        ("$s_L(a^*)$", "#f8fafc", "#94a3b8"),
        ("$s_L(a_-)$", "#f8fafc", "#94a3b8"),
    ]
    row_u = [
        ("$C_{UL}$", "#f8fafc", "#94a3b8"),
        ("$C_{UU}$", "#eaf3fb", V_BLUE),
        ("$s_U(a^*)$", "#f8fafc", "#94a3b8"),
        ("$s_U(a_-)$", "#f8fafc", "#94a3b8"),
    ]
    for ci, (txt, fcol, ecol) in enumerate(row_l):
        _box(39.9 + ci * 5.7, 17.55, 5.2, 2.3, fc=fcol, ec=ecol, lw=0.65, rad=0.3, z=3)
        ax.text(
            42.5 + ci * 5.7, 18.7, txt, color="#1e293b", fontsize=5.8, ha="center", va="center", zorder=4
        )
    for ci, (txt, fcol, ecol) in enumerate(row_u):
        _box(39.9 + ci * 5.7, 14.65, 5.2, 2.3, fc=fcol, ec=ecol, lw=0.65, rad=0.3, z=3)
        ax.text(
            42.5 + ci * 5.7, 15.8, txt, color="#1e293b", fontsize=5.8, ha="center", va="center", zorder=4
        )

    ax.text(
        50.0,
        13.0,
        "Format-matched distractors + CoT verify",
        color="#475569",
        fontsize=5.9,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        50.0,
        10.8,
        "$D = C_{UU}{-}C_{LL} = \\Delta_{\\mathrm{cand}} + \\Delta_{\\mathrm{rater}}$",
        color="#88192a",
        fontsize=6.4,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )

    # --- RQ3 & RQ4 Box (Blue) ---
    _box(68.0, 8.8, 31.2, 27.3, fc="#f8fbfe", ec=V_BLUE, lw=0.9, rad=0.8)
    _box(68.0, 32.5, 31.2, 3.6, fc="#eaf3fb", ec=V_BLUE, lw=0.8, rad=0.75, z=3)
    _box(68.0, 32.5, 6.6, 3.6, fc=V_BLUE, ec=V_BLUE, lw=0.75, rad=0.75, z=4)
    ax.text(
        71.3,
        34.3,
        "RQ3",
        color="white",
        fontsize=6.8,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=5,
    )
    ax.text(
        75.6,
        34.3,
        "Mid-Layer Probes",
        color="#0c4a78",
        fontsize=7.0,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=5,
    )

    ax.text(
        83.6,
        30.3,
        "50% depth (pre- vs. post-gen)",
        color="#0c4a78",
        fontsize=6.2,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        83.6,
        28.1,
        "Raw vs. OLS-residualized features",
        color="#1e293b",
        fontsize=6.0,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        83.6,
        26.0,
        "Linear & 2-layer GELU MLP probes",
        color="#1e293b",
        fontsize=6.0,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        83.6,
        23.9,
        "OOF SFT$\\to$GRPO + $80$-perm null",
        color="#1e293b",
        fontsize=5.9,
        ha="center",
        va="center",
        zorder=4,
    )

    _box(68.0, 18.8, 31.2, 3.5, fc="#fef0e1", ec=V_ORANGE, lw=0.8, rad=0.55, z=3)
    _box(68.0, 18.8, 6.6, 3.5, fc=V_ORANGE, ec=V_ORANGE, lw=0.75, rad=0.55, z=4)
    ax.text(
        71.3,
        20.55,
        "RQ4",
        color="white",
        fontsize=6.8,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=5,
    )
    ax.text(
        75.6,
        20.55,
        "Fixes & Trace+$k$-Check",
        color="#8c3b00",
        fontsize=6.8,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=5,
    )

    ax.text(
        83.6,
        16.7,
        "5 Active Fixes (LoRA)",
        color="#8c3b00",
        fontsize=6.1,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        83.6,
        14.8,
        "R-Tune, Calib, FQ-DPO, RLCR, Surgery",
        color="#1e293b",
        fontsize=5.8,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.plot([70.0, 97.2], [13.4, 13.4], color="#cbd5e1", linestyle="--", lw=0.7, zorder=4)
    ax.text(
        83.6,
        12.0,
        "Zero-Edit Confidence & Merging",
        color=V_BLUE,
        fontsize=6.1,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        83.6,
        10.2,
        "Trace-1$\\times$, Trace+1-Check, $T^*$, Late-25%",
        color="#1e293b",
        fontsize=5.8,
        ha="center",
        va="center",
        zorder=4,
    )

    # --- Bottom Ext. Banner (Clean Navy-Blue) ---
    _box(0.8, 0.8, 98.4, 6.4, fc="#f1f5fa", ec="#1f3a5f", lw=0.9, rad=0.8)
    _box(0.8, 0.8, 9.6, 6.4, fc="#1f3a5f", ec="#1f3a5f", lw=0.8, rad=0.8, z=3)
    ax.text(
        5.6,
        4.0,
        "Ext.",
        color="white",
        fontsize=7.0,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        11.8,
        5.1,
        "Cross-Family Readout",
        color="#1f3a5f",
        fontsize=6.7,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )
    ax.text(
        11.8,
        2.7,
        "Replication",
        color="#1f3a5f",
        fontsize=6.7,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )
    ax.plot([34.0, 34.0], [1.7, 6.3], color="#94a3b8", lw=0.75, zorder=4)
    ax.text(
        55.8,
        5.1,
        "OLMo-7B (Non-Qwen)",
        color="#0c4a78",
        fontsize=6.7,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        55.8,
        2.6,
        "Base $\\to$ SFT $\\to$ DPO $\\to$ RLVR  |  MATH, MMLU, SciQA",
        color="#334155",
        fontsize=6.0,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.plot([77.8, 77.8], [1.7, 6.3], color="#94a3b8", lw=0.75, zorder=4)
    ax.text(
        88.5,
        5.1,
        "Qwen2.5-1.5B",
        color="#0c4a78",
        fontsize=6.7,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        88.5, 2.6, "Base vs. Instruct", color="#334155", fontsize=6.0, ha="center", va="center", zorder=4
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
