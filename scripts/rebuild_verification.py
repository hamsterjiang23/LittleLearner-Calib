"""Rebuild the paper verification family, Base sensitivity and low-cost OLMo checks."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from littlelearner_calib.audit.metrics_ext import (
    exp3_generation_vs_verification,
    stratified_bootstrap_ci,
)
from littlelearner_calib.audit.report import _build_markdown, _write_csv
from littlelearner_calib.study import ROOT, Record
from scripts.run_dualgate_mitigation import audit_olmo_checks
from scripts.run_revision_audits import MAIN512_RUNS, audit_exp3_decomp_and_bhq, checked_verification


def write(path: Path, data: Record) -> None:
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def base_sensitivity(rows: list[Record]) -> Record:
    index = {(r["question_id"], r["family"]): r for r in rows}
    ids = sorted({qid for qid, _ in index})
    if len(index) != len(rows) or len(index) != 2 * len(ids):
        raise ValueError("Incomplete or duplicate pairs")

    def did(items: list[Record]) -> float:
        return fmean(r["gap"] for r in items if r["grade"] > 5) - fmean(
            r["gap"] for r in items if r["grade"] <= 5
        )

    result: Record = {"n_pairs": len(ids), "seed": 53, "bootstrap": 1000}
    for key in ("sample_accuracy", "correct"):
        paired = []
        for q in ids:
            ll, unf = index[q, "littlelearner"], index[q, "unfiltered"]
            gap = (ll["prospective"]["prefill_pct"] - ll[key]) - (
                unf["prospective"]["prefill_pct"] - unf[key]
            )
            paired.append(dict(standard=ll["standard"], grade=ll["grade"], gap=gap))
        lo, hi, p, _ = stratified_bootstrap_ci(paired, did, n_boot=1000, seed=53)
        result[key] = dict(ddg=did(paired), ci=[lo, hi], p=p)
    return result


def verification(raw: Path, report: Path) -> Record:
    summary = json.loads((report / "summary.json").read_bytes())
    files = [raw / name for name in ("generations.jsonl", "cross_eval.jsonl")]
    gen, cross = ([json.loads(line) for line in f.read_bytes().splitlines()] for f in files)
    pairs = {(r["question_id"], r["family"]) for r in gen}
    if (
        len(gen) != 1024
        or len(cross) != 1024
        or len(pairs) != 1024
        or pairs != {(r["question_id"], r["rater_family"]) for r in cross}
        or any(r["simulated"] or r["run_id"] != summary["manifest"]["run_id"] for r in gen + cross)
    ):
        raise ValueError(f"Invalid run {raw}")
    if summary["bootstrap"] != 2000 or summary["seed"] != 42:
        raise ValueError("Expected the original B=2000, seed=42 primary report")
    result = exp3_generation_vs_verification(gen, cross, n_boot=2000, seed=42)
    return publish(report, summary, result, files)


def publish(report: Path, summary: Record, result: dict[str, list[Record]], files: list[Path]) -> Record:
    rows = result["exp3_verification"]
    for old, new in zip(summary["tables"]["exp3_verification"], rows, strict=True):
        if any(
            old[k] != new[k]
            for k in (
                "size",
                "rater_family",
                "scope",
                "comparison",
                "condition",
                "score_kind",
                "n",
                "win_rate",
            )
        ):
            raise ValueError("Mismatch in verification population")
    summary["tables"]["exp3_verification"] = rows
    provenance: Record = {
        "bootstrap": 2000,
        "seed": 42,
        "source_sha256": {f.name: sha256(f.read_bytes()).hexdigest() for f in files},
        "rows": len(rows),
        "valid_q": sum(r["win_q"] is not None for r in rows),
    }
    summary["verification_protocol"] = provenance
    _write_csv(report / "exp3_verification.csv", rows, simulated=False)
    write(report / "summary.json", summary)
    (report / "report.md").write_text(
        _build_markdown(summary["manifest"], summary["tables"], False), encoding="utf-8"
    )
    checked_verification(report)
    return provenance


def finish(audit: Path, raw: Path, meta: Record) -> None:
    stages = audit.parent / "stages"
    path = stages / "revision_audits_summary.json"
    rev = json.loads(path.read_bytes())
    rev["audit1_exp3"] = audit_exp3_decomp_and_bhq(raw, report_root=audit)
    rev["audit1_exp3"]["verification_protocol"] = meta
    write(path, rev)
    base = audit / "audit-base-cot-main512-5b-v82-5e777e127048"
    result = base_sensitivity(
        [json.loads(line) for line in (base / "generations.jsonl").read_bytes().splitlines()]
    )
    write(base / "report/exp1_pre_sensitivity.json", result)
    ext, disc = audit_olmo_checks(audit)
    if len(ext) != 8 or len(disc) != 4:
        raise ValueError("Missing OLMo records")
    path = stages / "dualgate_mitigation_summary.json"
    metrics = json.loads(path.read_bytes())
    metrics["lightweight_external"] = ext
    metrics["discordant_individuation"] = [
        r for r in metrics["discordant_individuation"] if r["size"] != "olmo2_7b_math200"
    ] + disc
    metrics["olmo_normalization"] = "normalize_math_expr for every budget"
    write(path, metrics)


def main() -> None:
    audit = ROOT / "experiment_result/audit"
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=audit)
    args = parser.parse_args()
    meta = {
        size: verification(args.raw_root / name, audit / name / "report")
        for size, name in MAIN512_RUNS.items()
    }
    finish(audit, args.raw_root, meta)


if __name__ == "__main__":
    main()
