"""Write deterministic, explicitly scoped evaluation tables and figures."""

import csv
import json
from pathlib import Path
from typing import Any

from littlelearner_calib.metrics import LOG_FLOOR

from .paired import format_contrasts, paired_estimates
from .plots import plot
from .tables import Rows, matched_agreement, summarize, validate


def _markdown(tables: dict[str, Rows], simulated: bool, bootstrap: int) -> str:
    title = "模拟输出 · 仅验证流程" if simulated else "模型输出 · 置信度评估"
    lines = [
        f"# {title}",
        "",
        "主表按原始题量统计。无法解析的主答案记错。答后置信度指标仅使用答案和分数均有效的记录。 "
        "`[verified: analysis/tables.py _coverage、score]`",
        "",
        "|规模 | 模型 | 题型 | 题数 | 正确率 | 作答可解析率 | 有效答案中的百分比可解析率 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in tables["coverage"]:
        if row["scope"] != "all":
            continue
        percentage = row["verbal_parse_rate_given_answer"]
        printed = f"{percentage:.1%}" if percentage is not None else "未定义"
        lines.append(
            f"|{row['size']}|{row['family']}|{row['form']}|{row['n']}|{row['accuracy']:.1%}|"
            f"{row['answer_parse_rate']:.1%}|{printed} `[verified: coverage.csv scope=all 同行]`|"
        )
    lines.extend(
        [
            "",
            "## 跨课程偏差",
            "",
            f"同一题先减去对照模型的置信度偏差，再计算六年级起减五年级及以内的差。"
            f"按知识点分层重抽 {bootstrap} 次。区间仅反映题目抽样波动。 "
            "`[verified: analysis/paired.py paired_estimates]`",
            "",
            "|规模|题型|方法|可用题 K–5 / 超纲|缺少配对 / 无效配对|偏差差值|95% 区间|",
            "|---|---|---|---:|---:|---:|---|",
        ]
    )
    for row in tables["paired"]:
        if row["support"] != "available":
            continue
        est = row["delta_delta_gap"]
        point = "未定义" if est is None else f"{est:+.3f}"
        ci = "未定义" if row["ci_low"] is None else f"{row['ci_low']:+.3f} 至 {row['ci_high']:+.3f}"
        lines.append(
            f"|{row['size']}|{row['form']}|{row['method']}|{row['n_k5']} / {row['n_beyond']}|"
            f"{row['missing_pairs']} / {row['invalid_pairs']}|{point}|{ci} "
            "`[verified: paired.csv support=available 同行]`|"
        )
    lines.extend(
        [
            "",
            "## 结果文件",
            "",
            "[各方法指标](metrics.csv) · [可靠性分箱](reliability.csv) · [拒答与覆盖](coverage.csv) · "
            "[排序风险曲线](curves.csv) · [模型配对](paired.csv) · [题型配对](formats.csv) · "
            "[相同一致率下的口头置信度](matched.csv) · [JSON 摘要](summary.json)",
            "",
            "![年级曲线](grades.png)",
            "",
            "![校准图](reliability.png)",
            "",
            "![排序比较](comparison.png)",
            "",
        ]
    )
    return "\n".join(lines)


def analyze(
    rows: list[dict[str, Any]], out_dir: Path, *, bootstrap: int, seed: int, simulated: bool
) -> None:
    """Generate a report for one split, preserving partial-run coverage."""
    if bootstrap < 0 or seed < 0:
        raise ValueError("bootstrap count and seed must be non-negative")
    ordered = validate(rows)
    tables = summarize(ordered)
    tables["paired"] = paired_estimates(ordered, bootstrap, seed)
    tables["formats"] = format_contrasts(ordered)
    tables["matched"] = matched_agreement(ordered)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, records in tables.items():
        columns = list(dict.fromkeys(k for row in records for k in row))
        with (out_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["simulated", *columns])
            writer.writeheader()
            writer.writerows({"simulated": simulated, **row} for row in records)
    summary = {
        "simulated": simulated,
        "seed": seed,
        "bootstrap": bootstrap,
        "nll_clip": LOG_FLOOR,
        "input_rows": len(rows),
        **{k: v for k, v in tables.items() if k != "curves"},
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    plot(tables, out_dir, simulated)
    (out_dir / "report.md").write_text(_markdown(tables, simulated, bootstrap), encoding="utf-8")
