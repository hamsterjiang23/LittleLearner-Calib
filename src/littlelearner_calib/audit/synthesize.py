"""Cross-run aggregator and publication-grade ACL Main multi-panel figure builder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure

Record = dict[str, Any]


def load_run_summaries(audit_root: Path) -> list[dict[str, Any]]:
    """Load all real (non-simulated) summary.json files under experiment_result/audit/."""
    runs: list[dict[str, Any]] = []
    if not audit_root.is_dir():
        return runs
    for rep_json in sorted(audit_root.glob("*/report/summary.json")):
        payload = json.loads(rep_json.read_text(encoding="utf-8"))
        if payload.get("simulated") is True:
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


def plot_scaling_summary(runs: list[dict[str, Any]], out_path: Path) -> bool:
    """Plot cross-scale (0.6B -> 1.3B -> 5B) generation vs. verification across K-5 / 6-7 / 8."""
    # Pick paired GRPO runs (prefer main if available, else pilot)
    selected: dict[str, dict[str, Any]] = {}
    for run in runs:
        man = run.get("manifest", {})
        if man.get("protocol") != "grpo":
            continue
        split = str(man.get("split", ""))
        if split not in ("pilot", "main"):
            continue
        for sz in man.get("sizes", []):
            prev = selected.get(sz)
            if prev is None or (prev["manifest"].get("split") == "pilot" and split == "main"):
                selected[sz] = run

    order = [sz for sz in ("0.6b", "1.3b", "5b") if sz in selected]
    if not order:
        return False

    fig = Figure(figsize=(5.4 * len(order), 8.2), layout="constrained")
    fig.suptitle(
        "Controlled Pretraining Exposure Across Scales: Generation vs. Anonymous Verification",
        fontsize=13,
        color="#17384a",
    )
    scopes = ("k5", "near_6_7", "eq_8")
    labels = ("K–5\n(In-Scope)", "Grades 6–7\n(Beyond Non-Eq)", "Grade 8\n(Linear Eq)")
    colors = {"littlelearner": "#147e7e", "unfiltered": "#b54c29"}

    for col, sz in enumerate(order):
        run = selected[sz]
        tables = run.get("tables", {})
        cov = tables.get("exp1_coverage", [])
        ver = tables.get("exp3_verification", [])
        split_tag = run["manifest"].get("split", "")

        # Row 1: Generation Avg@K
        ax_top = fig.add_subplot(2, len(order), col + 1)
        w = 0.34
        for fi, fam in enumerate(("littlelearner", "unfiltered")):
            vals = []
            for sc in scopes:
                r = _find_table_row(cov, size=sz, family=fam, scope=sc)
                vals.append(float(r["avg_at_k"]) if r and r.get("avg_at_k") is not None else 0.0)
            xs = [i + (fi - 0.5) * w for i in range(len(scopes))]
            ax_top.bar(xs, vals, width=w * 0.9, color=colors[fam], alpha=0.88, label=fam)
        ax_top.set_title(f"{sz.upper()} ({split_tag}) — Generation (Avg@K)", loc="left", fontsize=10.5)
        ax_top.set_xticks(range(len(scopes)), labels)
        ax_top.set(ylim=(0, 1.0), ylabel="Avg@K Accuracy" if col == 0 else "")
        ax_top.grid(axis="y", alpha=0.2)
        if col == 0:
            ax_top.legend(frameon=False, fontsize=8.5)

        # Row 2: Verification Win Rate when Generation is Wrong (gold vs neg, P(True) log-odds)
        ax_bot = fig.add_subplot(2, len(order), len(order) + col + 1)
        ax_bot.axhline(0.5, color="#888888", linestyle=":", linewidth=1.2)
        for fi, fam in enumerate(("littlelearner", "unfiltered")):
            xs, ys, elo, ehi = [], [], [], []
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
                if r and r.get("win_rate") is not None:
                    v = float(r["win_rate"])
                    lo = float(r["win_ci_low"]) if r.get("win_ci_low") is not None else v
                    hi = float(r["win_ci_high"]) if r.get("win_ci_high") is not None else v
                    xs.append(si + (fi - 0.5) * w)
                    ys.append(v)
                    elo.append(max(0.0, v - lo))
                    ehi.append(max(0.0, hi - v))
            if xs:
                ax_bot.bar(
                    xs,
                    ys,
                    width=w * 0.9,
                    yerr=[elo, ehi],
                    capsize=3,
                    color=colors[fam],
                    alpha=0.88,
                    label=fam,
                )
        ax_bot.set_title(
            f"{sz.upper()} ({split_tag}) — Verification When Wrong (Gold > Neg)",
            loc="left",
            fontsize=10.5,
        )
        ax_bot.set_xticks(range(len(scopes)), labels)
        ax_bot.set(ylim=(0, 1.05), ylabel="Win Rate (95% CI)" if col == 0 else "")
        ax_bot.grid(axis="y", alpha=0.2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    fig.clear()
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
