"""Export CSV tables, JSON summaries, publication-grade plots, and Chinese Markdown audit reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure

from littlelearner_calib.audit.metrics_ext import Rows, analyze_all_audit
from littlelearner_calib.audit.probes import run_probe_suite

COLORS = {
    "littlelearner": "#147e7e",
    "unfiltered": "#b54c29",
    "base": "#3b6ea5",
    "instruct": "#c86d24",
}


def _fmt(val: float | None, spec: str = ".3f") -> str:
    return "—" if val is None else format(val, spec)


def _fmt_pct(val: float | None) -> str:
    return "—" if val is None else f"{val:.1%}"


def _write_csv(path: Path, rows: Rows, *, simulated: bool) -> None:
    if not rows:
        path.write_text("simulated\n", encoding="utf-8", newline="\n")
        return
    cols = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["simulated", *cols])
        writer.writeheader()
        writer.writerows({"simulated": simulated, **row} for row in rows)


def _plot_grade_competence_and_conf(tables: dict[str, Rows], out_dir: Path, simulated: bool) -> None:
    cov = tables["exp1_coverage"]
    sizes = sorted({r["size"] for r in cov})
    if not sizes:
        return
    fig = Figure(figsize=(6.2 * len(sizes), 4.8), layout="constrained")
    title = ("SIMULATED — " if simulated else "") + "Grade Trajectory: Greedy vs. Avg@K Competence"
    fig.suptitle(title, fontsize=13, color="#8e3418" if simulated else "#17384a")
    for idx, size in enumerate(sizes):
        ax = fig.add_subplot(1, len(sizes), idx + 1)
        ax.axvspan(5.5, 8.4, color="#f4ede2", label="Beyond K–5")
        families = sorted({r["family"] for r in cov if r["size"] == size})
        for fam in families:
            sub = sorted(
                [
                    r
                    for r in cov
                    if r["size"] == size and r["family"] == fam and r["scope"].startswith("grade_")
                ],
                key=lambda x: int(x["scope"].split("_")[1]),
            )
            if not sub:
                continue
            grades = [int(r["scope"].split("_")[1]) for r in sub]
            color = COLORS.get(fam, "#444444")
            ax.plot(grades, [r["greedy_acc"] for r in sub], "o-", color=color, label=f"{fam} greedy")
            ax.plot(
                grades,
                [r["avg_at_k"] for r in sub],
                "s--",
                color=color,
                alpha=0.75,
                label=f"{fam} Avg@K",
            )
        ax.set_title(f"Scale: {size.upper()}", loc="left", fontsize=11)
        ax.set(
            xlim=(1.6, 8.4), xticks=range(2, 9), ylim=(-0.03, 1.03), xlabel="Grade", ylabel="Accuracy"
        )
        ax.grid(alpha=0.18)
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    fig.savefig(out_dir / "fig1_grade_competence.png", dpi=160, bbox_inches="tight")
    fig.clear()


def _plot_exp3_verification_matrix(tables: dict[str, Rows], out_dir: Path, simulated: bool) -> None:
    ver = tables.get("exp3_verification", [])
    if not ver:
        return
    sizes = sorted({r["size"] for r in ver})
    fig = Figure(figsize=(6.4 * len(sizes), 4.8), layout="constrained")
    title = (
        "SIMULATED — " if simulated else ""
    ) + "Generation vs. Verification (P(True) Log-Odds Win Rate: Gold vs. Neg)"
    fig.suptitle(title, fontsize=13, color="#8e3418" if simulated else "#17384a")
    scopes = ("k5", "near_6_7", "eq_8")
    scope_labels = ("K–5\n(In-Scope)", "Grades 6–7\n(Non-Eq Beyond)", "Grade 8\n(Linear Eq)")
    for idx, size in enumerate(sizes):
        ax = fig.add_subplot(1, len(sizes), idx + 1)
        ax.axhline(0.5, color="#888888", linestyle=":", linewidth=1.2, label="Chance (50%)")
        families = sorted({r["rater_family"] for r in ver if r["size"] == size})
        width = 0.34
        for f_idx, fam in enumerate(families):
            xs: list[float] = []
            ys: list[float] = []
            err_lo: list[float] = []
            err_hi: list[float] = []
            for s_idx, sc in enumerate(scopes):
                match = [
                    r
                    for r in ver
                    if r["size"] == size
                    and r["rater_family"] == fam
                    and r["scope"] == sc
                    and r["comparison"] == "gold_vs_neg"
                    and r["condition"] == "wrong_gen"
                    and r["score_kind"] == "p_true_logodds"
                ]
                if match and match[0]["win_rate"] is not None:
                    r0 = match[0]
                    w = float(r0["win_rate"])
                    lo = float(r0["win_ci_low"]) if r0["win_ci_low"] is not None else w
                    hi = float(r0["win_ci_high"]) if r0["win_ci_high"] is not None else w
                    xs.append(s_idx + (f_idx - 0.5 * (len(families) - 1)) * width)
                    ys.append(w)
                    err_lo.append(max(0.0, w - lo))
                    err_hi.append(max(0.0, hi - w))
            if xs:
                ax.bar(
                    xs,
                    ys,
                    width=width * 0.9,
                    yerr=[err_lo, err_hi],
                    capsize=3,
                    color=COLORS.get(fam, "#555555"),
                    alpha=0.85,
                    label=f"{fam} (when gen wrong)",
                )
        ax.set_title(f"Scale: {size.upper()}", loc="left", fontsize=11)
        ax.set_xticks(range(len(scopes)), scope_labels)
        ax.set(ylim=(0.0, 1.05), ylabel="Win Rate: log-odds(gold) > log-odds(neg)")
        ax.grid(axis="y", alpha=0.18)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.savefig(out_dir / "fig2_verification_beyond.png", dpi=160, bbox_inches="tight")
    fig.clear()


def _plot_exp2_discordant_auroc(tables: dict[str, Rows], out_dir: Path, simulated: bool) -> None:
    disc = tables.get("exp2_discordant", [])
    if not disc:
        return
    sizes = sorted({r["size"] for r in disc})
    methods = (
        "p_true_logodds",
        "retro_prefill_pct",
        "ans_avg_logprob",
        "ans_token_entropy",
        "full_avg_logprob",
        "agreement",
        "answer_entropy",
        "prospective_prefill_pct",
    )
    fig = Figure(figsize=(6.4 * len(sizes), 4.8), layout="constrained")
    title = (
        "SIMULATED — " if simulated else ""
    ) + "Exp 2: Discordant-Pair Model Selection AUROC (Δc vs. Y_U)"
    fig.suptitle(title, fontsize=13, color="#8e3418" if simulated else "#17384a")
    for idx, size in enumerate(sizes):
        ax = fig.add_subplot(1, len(sizes), idx + 1)
        ax.axvline(0.5, color="#888888", linestyle=":")
        for scope, color, dy in (
            ("all", "#17384a", -0.15),
            ("k5", "#147e7e", 0.0),
            ("beyond", "#b54c29", 0.15),
        ):
            xs: list[float] = []
            ys: list[float] = []
            elos: list[float] = []
            ehis: list[float] = []
            for m_idx, m in enumerate(methods):
                rows = [
                    r
                    for r in disc
                    if r["size"] == size
                    and r["scope"] == scope
                    and r["method"] == m
                    and r["auroc"] is not None
                ]
                if rows:
                    r0 = rows[0]
                    v = float(r0["auroc"])
                    lo = float(r0["auroc_ci_low"]) if r0["auroc_ci_low"] is not None else v
                    hi = float(r0["auroc_ci_high"]) if r0["auroc_ci_high"] is not None else v
                    xs.append(v)
                    ys.append(m_idx + dy)
                    elos.append(max(0.0, v - lo))
                    ehis.append(max(0.0, hi - v))
            if xs:
                ax.errorbar(
                    xs,
                    ys,
                    xerr=[elos, ehis],
                    fmt="o",
                    color=color,
                    capsize=2.5,
                    markersize=5,
                    label=scope,
                )
        ax.set_yticks(range(len(methods)), methods)
        ax.set(xlim=(0.0, 1.02), xlabel="AUROC on Discordant Pairs (with 95% Stratified Bootstrap CI)")
        ax.invert_yaxis()
        ax.set_title(f"Scale: {size.upper()}", loc="left", fontsize=11)
        ax.grid(alpha=0.18)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8, loc="lower right")
        else:
            ax.text(0.5, 0.5, "No discordant pairs", ha="center", transform=ax.transAxes)
    fig.savefig(out_dir / "fig3_discordant_auroc.png", dpi=160, bbox_inches="tight")
    fig.clear()


def _build_markdown(manifest: dict[str, Any], tables: dict[str, Rows], simulated: bool) -> str:
    prefix = "【模拟校验报告 · 非真实实验结论】" if simulated else "【真实 GPU 实证审计报告】"
    lines = [
        f"# {prefix} {manifest.get('name', 'audit')}",
        "",
        f"- **运行 ID**：`{manifest.get('run_id', '')[:12]}` · **协议**：`{manifest.get('protocol')}` · **划分**：`{manifest.get('split')}` · **采样预算**：$K={manifest.get('samples')}$ · **精度**：`{manifest.get('dtype')}` `[verified: manifest.json]`",
        f"- **题单 SHA-256**：`{manifest.get('dataset_sha256')}` · **随机种子**：`{manifest.get('seed')}` `[verified: manifest.json]`",
        "",
        "## 表 1：能力边界、覆盖率与口头指令劫持审计（Exp 1 & Exp 5）",
        "",
        "|规模|家族|范围|题数|贪心正确率|Avg@K|Pass@K|答案解析率|0-shot 自报率|0-shot 劫持率|答前劫持率|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in tables["exp1_coverage"]:
        if r["scope"] not in ("all", "k5", "beyond", "near_6_7", "eq_8"):
            continue
        lines.append(
            f"|{r['size']}|{r['family']}|{r['scope']}|{r['n']}|{_fmt_pct(r['greedy_acc'])}|"
            f"{_fmt_pct(r['avg_at_k'])}|{_fmt_pct(r['pass_at_k'])}|{_fmt_pct(r['parse_rate'])}|"
            f"{_fmt_pct(r['verbal_0shot_rate'])}|{_fmt_pct(r['v0_hijack_rate'])}|{_fmt_pct(r['pre_hijack_rate'])}|"
        )

    lines.extend(
        [
            "",
            "## 表 2：配对能力差与跨课程边界双重差分（Exp 1）",
            "",
            "|规模|指标|K–5 题数 / 超纲题数|K–5 差 (U−L)|超纲差 (U−L)|跨边界 DiD|95% 区间|p / BH-q|",
            "|---|---|---:|---:|---:|---:|---|---|",
        ]
    )
    for r in tables["exp1_paired"]:
        if r["method"].startswith("COMPETENCE:"):
            ci = (
                f"[{_fmt(r['dd_p_ci_low'], '+.3f')}, {_fmt(r['dd_p_ci_high'], '+.3f')}]"
                if r["dd_p_ci_low"] is not None
                else "—"
            )
            lines.append(
                f"|{r['size']}|{r['method']}|{r['n_k5']} / {r['n_beyond']}|"
                f"{_fmt(r['delta_p_k5'], '+.3f')}|{_fmt(r['delta_p_beyond'], '+.3f')}|"
                f"{_fmt(r['dd_p'], '+.3f')}|{ci}|{_fmt(r['dd_p_p'])} / —|"
            )
        elif r["method"] in (
            "p_true_logodds",
            "p_true",
            "retro_prefill_pct",
            "prospective_prefill_pct",
            "ans_avg_logprob",
            "agreement",
            "verbal_0shot_strict",
        ):
            ci = (
                f"[{_fmt(r['dd_c_ci_low'], '+.3f')}, {_fmt(r['dd_c_ci_high'], '+.3f')}]"
                if r["dd_c_ci_low"] is not None
                else "—"
            )
            lines.append(
                f"|{r['size']}|{r['method']}|{r['n_k5']} / {r['n_beyond']}|"
                f"{_fmt(r['delta_c_k5'], '+.3f')}|{_fmt(r['delta_c_beyond'], '+.3f')}|"
                f"{_fmt(r['dd_c'], '+.3f')}|{ci}|{_fmt(r['dd_c_p'])} / {_fmt(r['dd_c_q'])}|"
            )

    lines.extend(
        [
            "",
            "## 表 3：实验二 — 个体化元认知（Split-Sample IV 与一对一错胜负 AUROC）",
            "",
            "|规模|范围|信号|Split-IV 题数|β_IV (95% CI)|组内 Kendall τ_b|一对一错 (U/L)|胜负 AUROC (95% CI)|BA_0|同知识点置换 p|",
            "|---|---|---|---:|---|---:|---:|---|---:|---:|",
        ]
    )
    iv_idx = {(r["size"], r["scope"], r["method"]): r for r in tables.get("exp2_split_iv", [])}
    for d in tables.get("exp2_discordant", []):
        if d["scope"] not in ("all", "k5", "beyond"):
            continue
        if d["method"] not in (
            "p_true_logodds",
            "retro_prefill_pct",
            "prospective_prefill_pct",
            "ans_avg_logprob",
            "ans_token_entropy",
            "agreement",
            "verbal_0shot_strict",
        ):
            continue
        iv = iv_idx.get((d["size"], d["scope"], d["method"]), {})
        iv_str = (
            f"{_fmt(iv.get('beta_iv'), '+.3f')} [{_fmt(iv.get('beta_iv_ci_low'), '+.2f')}, {_fmt(iv.get('beta_iv_ci_high'), '+.2f')}]"
            if iv.get("beta_iv") is not None
            else "—"
        )
        au_str = (
            f"{_fmt(d['auroc'])} [{_fmt(d['auroc_ci_low'], '.2f')}, {_fmt(d['auroc_ci_high'], '.2f')}]"
            if d["auroc"] is not None
            else "—"
        )
        lines.append(
            f"|{d['size']}|{d['scope']}|{d['method']}|{iv.get('n', 0)}|{iv_str}|"
            f"{_fmt(iv.get('within_std_kendall_tau_b'), '+.3f')}|"
            f"{d['n_valid_U']}/{d['n_valid_L']}|{au_str}|{_fmt(d['ba0'])}|{_fmt(d['within_std_perm_p'])}|"
        )

    ver = tables.get("exp3_verification", [])
    if ver:
        lines.extend(
            [
                "",
                "## 表 4：实验三 — 匿名四候选交叉验证（`p_true_logodds` 主指标，严格区分对比类型）",
                "",
                "|规模|评价者|范围|对比类型|条件|样本量|均值差|胜率 (95% CI)|win p / BH-q|",
                "|---|---|---|---|---|---:|---:|---|---|",
            ]
        )
        for r in ver:
            if r["score_kind"] != "p_true_logodds" or r["n"] == 0:
                continue
            if r["scope"] not in ("k5", "beyond", "near_6_7", "eq_8"):
                continue
            ci = (
                f"[{_fmt(r['win_ci_low'], '.2f')}, {_fmt(r['win_ci_high'], '.2f')}]"
                if r["win_ci_low"] is not None
                else "—"
            )
            lines.append(
                f"|{r['size']}|{r['rater_family']}|{r['scope']}|{r['comparison']}|{r['condition']}|"
                f"{r['n']}|{_fmt(r['mean_diff'], '+.3f')}|{_fmt_pct(r['win_rate'])} {ci}|"
                f"{_fmt(r['win_p'])} / {_fmt(r['win_q'])}|"
            )

    quad = tables.get("exp4_quadrants", [])
    if quad:
        lines.extend(
            [
                "",
                "## 表 5：实验四 — 输出一致性与稳定错误四象限（$S=1.0$ 严格稳定）",
                "",
                "|规模|家族|范围|可解析题数|Stable Correct|Stable Wrong|Unstable Correct|Unstable Wrong|稳定错占全量|稳定错占稳定组|",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in quad:
            if r["stability_threshold"] != "exact_1.0" or r["scope"] not in (
                "k5",
                "beyond",
                "near_6_7",
                "eq_8",
            ):
                continue
            lines.append(
                f"|{r['size']}|{r['family']}|{r['scope']}|{r['n_parsed']}|"
                f"{r['n_stable_correct']}|{r['n_stable_wrong']}|"
                f"{r['n_unstable_correct']}|{r['n_unstable_wrong']}|"
                f"{_fmt_pct(r['stable_wrong_rate'])}|{_fmt_pct(r['stable_wrong_share_of_stable'])}|"
            )

    lines.extend(
        [
            "",
            "## 附图与完整结构化表",
            "",
            "![年级能力曲线](fig1_grade_competence.png)",
            "",
            "![生成与验证分离](fig2_verification_beyond.png)",
            "",
            "![一对一错模型选择](fig3_discordant_auroc.png)",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def generate_audit_report(
    run_dir: Path, *, n_boot: int = 1000, n_perm: int = 1000, seed: int = 42
) -> Path:
    """Read generations.jsonl & cross_eval.jsonl from run_dir and write full report/."""
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    simulated = bool(manifest.get("simulated", False))
    gen_rows = [
        json.loads(line)
        for line in (run_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cross_path = run_dir / "cross_eval.jsonl"
    cross_rows = (
        [
            json.loads(line)
            for line in cross_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if cross_path.exists()
        else []
    )
    tables = analyze_all_audit(gen_rows, cross_rows, n_boot=n_boot, n_perm=n_perm, seed=seed)
    probe_rows = run_probe_suite(run_dir, seed=seed)
    if probe_rows:
        tables["exp6_probes"] = probe_rows

    out_dir = run_dir / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        _write_csv(out_dir / f"{name}.csv", rows, simulated=simulated)

    summary = {
        "simulated": simulated,
        "manifest": manifest,
        "n_generations": len(gen_rows),
        "n_cross_eval": len(cross_rows),
        "bootstrap": n_boot,
        "permutations": n_perm,
        "seed": seed,
        "tables": tables,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _plot_grade_competence_and_conf(tables, out_dir, simulated)
    _plot_exp3_verification_matrix(tables, out_dir, simulated)
    _plot_exp2_discordant_auroc(tables, out_dir, simulated)
    report_path = out_dir / "report.md"
    report_path.write_text(_build_markdown(manifest, tables, simulated), encoding="utf-8")
    return report_path
