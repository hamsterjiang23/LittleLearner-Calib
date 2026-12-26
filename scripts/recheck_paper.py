"""Offline checks on frozen Main-512 generations and the published replay flags."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from littlelearner_calib.audit.metrics_ext import bh_fdr, stratified_bootstrap_ci
from littlelearner_calib.audit.mitigation_audit import (
    FQ_PROMPTS,
    Rows,
    compute_abstention_metrics,
    compute_fq_metrics,
)
from littlelearner_calib.study import ROOT, Record
from scripts.run_revision_audits import MAIN512_RUNS


def paired_gain(items: Rows, *, draws: int = 2000) -> Record:
    """AUROC difference on the same items, with 0.5 credit for tied pairs."""
    labels = np.array([r["label"] for r in items], dtype=bool)
    scores = np.array([[r["check"], r["trace"]] for r in items], dtype=float)
    if not np.isfinite(scores).all() or len({r["question_id"] for r in items}) != len(items):
        raise ValueError("Invalid paired scores")
    # Precompute the contribution of each positive-negative pair. Bootstrap
    # multiplicities apply to BOTH scores, including their tied observations.
    pos = np.flatnonzero(labels)
    neg = np.flatnonzero(~labels)
    if not pos.size or not neg.size:
        raise ValueError("Paired AUROC requires two classes")
    comparison = scores[pos, None, :] - scores[None, neg, :]
    credit = (comparison > 0).astype(float) + 0.5 * (comparison == 0)
    check, trace = credit.mean(axis=(0, 1))
    delta: NDArray[np.float64] = credit[:, :, 1] - credit[:, :, 0]
    ranks = np.zeros(len(items), dtype=int)
    ranks[pos], ranks[neg] = np.arange(len(pos)), np.arange(len(neg))

    def difference(batch: Rows) -> float | None:
        ids = np.array([r["index"] for r in batch])
        y = labels[ids]
        if not y.any() or y.all():
            return None
        return float(delta[np.ix_(ranks[ids[y]], ranks[ids[~y]])].mean())

    lo, hi, p, valid = stratified_bootstrap_ci(
        [dict(r, index=i) for i, r in enumerate(items)], difference, n_boot=draws, seed=42
    )
    return dict(
        n=len(items),
        check_1_raw=float(check),
        trace_1check_raw=float(trace),
        delta=float(trace - check),
        ci=[lo, hi],
        p=p,
        valid_draws=valid,
    )


def trace_comparisons(left: Rows, right: Rows) -> dict[str, Record]:
    def features(row: Record) -> Record:
        samples = row["samples_normalized"]
        if len(samples) != 16 or row["scores"]["full_token_entropy"] is None:
            raise ValueError("Missing entropy or samples")
        check = float(row["answer"] is not None and samples[0] == row["answer"])
        return dict(
            question_id=row["question_id"],
            grade=row["grade"],
            standard=row["standard"],
            label=row["correct"],
            check=check,
            trace=0.5 * (np.exp(-row["scores"]["full_token_entropy"]) + check),
        )

    ll = [features(r) for r in left]
    unf = [features(r) for r in right]
    u = {r["question_id"]: r for r in unf}
    disc: Rows = []
    for a in ll:
        b = u[a["question_id"]]
        if a["standard"] != b["standard"] or a["grade"] != b["grade"]:
            raise ValueError("Unmatched standard")
        if a["label"] != b["label"]:
            disc.append(dict(b, check=b["check"] - a["check"], trace=b["trace"] - a["trace"]))
    return {
        "littlelearner": paired_gain(ll),
        "unfiltered": paired_gain(unf),
        "discordant": paired_gain(disc),
    }


def refresh_intervals(old: Record, records: Rows | None) -> None:
    """Do not carry turn-level intervals into the new pooled estimates."""
    if not old.get("all"):
        return
    if records is None:
        for group in [old["all"], *old["by_scope"].values()]:
            group.pop("init_acc_ci", None)
            group.pop("final_acc_ci", None)
        old["pooled_ci"] = "unavailable_without_question_records"
        return
    if len(records) != 600 or {r["challenge"] for r in records} != set(FQ_PROMPTS):
        raise ValueError("Expected 200 questions with three challenges")
    metrics = compute_fq_metrics(records, seed=42, n_boot=500)
    for scope in ["all", *old["by_scope"]]:
        prev = old["all"] if scope == "all" else old["by_scope"][scope]
        now = metrics["all"] if scope == "all" else metrics["by_scope"][scope]
        for metric in ("init_acc", "final_acc", "c_to_w_vacillation", "w_to_w_stubbornness"):
            if not np.isclose(
                prev[metric] if prev[metric] is not None else np.nan, now[metric], equal_nan=True
            ):
                raise ValueError(f"Changed follow-up rate {scope} {metric}")
        for key in ("n_questions", "init_acc_ci", "final_acc_ci"):
            prev[key] = now[key]
    old["pooled_ci"] = "question_cluster_bootstrap"


def reanchor(run: Record, rows: Rows, known: dict[str, bool], passed: dict[str, bool]) -> Record:
    if (
        len(rows) != len(known)
        or {r["question_id"] for r in rows} != known.keys()
        or passed.keys() != known.keys()
    ):
        raise ValueError("Missing or duplicate frozen question IDs")
    result = compute_abstention_metrics(rows, baseline_known_map=known, pass16_known_map=passed)
    io: Record = {}
    for scope in ("all", "K-5", "Beyond", "G6-7", "G8"):
        old, new = run["main512"][scope], result[scope]
        for metric in ("n", "abstain_rate", "full_acc"):
            if new[metric] != old[metric]:
                raise ValueError(f"Wrong run for {scope} {metric}")
        for key in new:
            if key.startswith(("n_base_", "inside_out_")) or key in {
                "over_refusal_rate",
                "true_abstention_rate",
                "abstention_selectivity_gap",
            }:
                old[key] = new[key]
        if new["n_base_known"] + new["inside_out_n_hidden"] + new["inside_out_n_truly_unk"] != new["n"]:
            raise ValueError("Non-exclusive frozen groups")
        hidden, unknown = new["inside_out_hidden_refusal"], new["inside_out_truly_unk_refusal"]
        io[scope] = dict(
            n_greedy_known=new["n_base_known"],
            greedy_known_refusal=new["over_refusal_rate"],
            n_hidden=new["inside_out_n_hidden"],
            hidden_refusal=hidden,
            n_truly_unk=new["inside_out_n_truly_unk"],
            truly_unk_refusal=unknown,
            unk_minus_hidden_gap=unknown - hidden,
        )
    for band in ("k5", "beyond"):
        key = "abstain_gap_" + band
        run["main512"]["within_grade"][key] = result["within_grade"][key]
    return io


def recheck(summary: Record, raw: Path, replay: Path, stages: Path) -> None:
    """Reconcile paper results without changing training or cached model outputs."""
    archive = ROOT / "experiment_result/audit/stage9-mitigations"
    flags = json.loads((stages / "v83_replay.json").read_bytes())["adapters"]
    if set(flags) != {
        f"{prefix}_5b_{phase}" for prefix in ("ll", "unf") for phase in ("rlcr_mix", "rlcr_warm_kl")
    }:
        raise ValueError("Expected both separated-target adapters for each 5B model")
    provenance = json.loads((stages / "revision_audits_summary.json").read_bytes())["audit1_exp3"][
        "verification_protocol"
    ]
    comparisons: dict[str, dict[str, Record]] = {}
    mismatches: dict[str, int] = {}
    source_hashes: dict[str, str] = {}
    for size, name in MAIN512_RUNS.items():
        data = (raw / name / "generations.jsonl").read_bytes()
        digest = sha256(data).hexdigest()
        if digest != provenance[size]["source_sha256"]["generations.jsonl"]:
            raise ValueError(f"Wrong frozen generations for {size}")
        source_hashes[size] = digest
        gen = [json.loads(line) for line in data.splitlines()]
        ll, unf = ([r for r in gen if r["family"] == fam] for fam in ("littlelearner", "unfiltered"))
        if len(ll) != 512 or len(unf) != 512:
            raise ValueError("Expected two complete Main-512 runs")
        comparisons[size] = trace_comparisons(ll, unf)
        if size == "0.6b":
            continue
        for prefix, family in (("ll", ll), ("unf", unf)):
            model = f"{prefix}_{size}"
            known = {r["question_id"]: r["correct"] for r in family}
            passed = {r["question_id"]: r["pass_at_k"] for r in family}
            meta = {r["question_id"]: dict(grade=r["grade"], standard=r["standard"]) for r in family}
            runs = summary["models"][model]
            # Missing prompt-only logs require the reanchored baseline counts.
            for ph in sorted(runs, key=lambda phase: phase != "baseline"):
                run = runs[ph]
                if ph == "steering":
                    continue
                info = flags.get(f"{model}_{ph}")
                filename = "base_main512.jsonl" if ph == "baseline" else f"phase_{ph}_rows.jsonl"
                path = (replay if info else archive) / model / filename
                if not path.exists() and size == "5b" and ph == "prompt_abstain_baseline":
                    if run["main512"]["all"]["abstain_rate"] != 0:
                        raise ValueError("Need prompt-only records for nonzero refusal")
                    # No refusals: only the known/error counts depend on the label source.
                    for scope in ("all", "K-5", "Beyond", "G6-7", "G8"):
                        part = run["main512"][scope]
                        base = summary["models"][model]["baseline"]["main512"][scope]
                        for key in ("n_base_known", "n_base_unknown"):
                            part[key] = base[key]
                    refresh_intervals(run["fq_200"], None)
                    continue
                content = path.read_bytes()
                if info and sha256(content).hexdigest() != info["rows_sha256"]:
                    raise ValueError(f"Wrong adapter rows for {model} {ph}")
                rows = [json.loads(line) for line in content.splitlines()]
                if ph == "baseline":
                    mismatches[model] = sum(r["correct"] != known[r["question_id"]] for r in rows)
                io = reanchor(run, rows, known, passed)
                summary["inside_out"].setdefault(model, {})[ph] = io
                records = (
                    [dict(r, **meta[r["question_id"]]) for r in info["fq_records"]] if info else None
                )
                refresh_intervals(run.get("fq_200", {}), records)
    refresh_intervals(summary["models"]["ll_5b_chatty"]["baseline"]["fq_200"], None)
    for ext in summary["olmo2_external"].values():
        refresh_intervals(ext["fq_math100"], None)
    for targets in (("discordant",), ("littlelearner", "unfiltered")):
        family_stats = [data[target] for data in comparisons.values() for target in targets]
        for result, q in zip(family_stats, bh_fdr([r["p"] for r in family_stats]), strict=True):
            result["bh_q"] = q
    summary["paper_audit"] = dict(
        seed=42,
        bootstrap=2000,
        followup_draws=500,
        check_position=1,
        main512_sha256=source_hashes,
        changed_greedy_labels=mismatches,
        refusal_anchor="canonical Main-512",
        probe_target="local frozen greedy correctness",
        trace_vs_check=comparisons,
    )
