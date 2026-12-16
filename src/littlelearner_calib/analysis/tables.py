"""Group fixed-answer and prospective estimates without changing the prediction event."""

import math
from collections import defaultdict
from collections.abc import Iterator
from statistics import fmean
from typing import Any

from littlelearner_calib.metrics import probability_metrics, ranking_metrics

# Flexible JSON objects at the input and tabular report boundaries.
Record = dict[str, Any]
Rows = list[Record]

METHODS = (
    "verbal",
    "p_true",
    "linguistic",
    "agreement",
    "answer_entropy",
    "avg_logprob",
    "token_entropy",
    "msp",
    "margin",
)
LOWER_BETTER = {"token_entropy", "answer_entropy"}
FAMILIES = ("littlelearner", "unfiltered")


def validate(rows: Rows) -> Rows:
    """Reject duplicate or inconsistent pair identities, never rely on file order."""
    if not rows:
        raise ValueError("empty evaluation")
    index: dict[tuple[str, str, str, str], Record] = {}
    metadata: dict[str, tuple[int, str]] = {}
    models: dict[tuple[str, str], str] = {}
    for row in rows:
        size, family, form, qid = (row[key] for key in ("size", "family", "form", "question_id"))
        if family not in FAMILIES or form not in ("open", "mcq"):
            raise ValueError(f"unexpected family or form for {qid}")
        identity = (size, family, form, qid)
        if identity in index:
            raise ValueError(f"duplicate result {identity}")
        index[identity] = row
        label = (int(row["grade"]), row["standard"])
        if metadata.setdefault(qid, label) != label:
            raise ValueError(f"inconsistent grade or standard for {qid}")
        if models.setdefault((size, family), row["model_id"]) != row["model_id"]:
            raise ValueError(f"multiple checkpoints for {family} {size}")
        if not isinstance(row["correct"], bool) or (row["correct"] and row["answer"] is None):
            raise ValueError(f"invalid correctness flag for {qid}")
        if not 0 <= row["sample_accuracy"] <= 1:
            raise ValueError(f"invalid sampling accuracy for {qid}")
    return [index[k] for k in sorted(index)]


def groups(rows: Rows, *keys: str) -> Iterator[tuple[Record, Rows]]:
    grouped: dict[tuple[Any, ...], Rows] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    for key, subset in sorted(grouped.items()):
        yield dict(zip(keys, key, strict=True)), subset


def score(row: Record, method: str) -> float | None:
    if method == "prospective":
        value = row.get(method)
    else:
        if row["answer"] is None:
            return None
        value = row["scores"].get(method)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    if (
        method in {"prospective", "p_true", "verbal", "agreement", "msp", "margin"}
        and not 0 <= value <= 1
    ):
        return None
    return float(value)


def _scopes(rows: Rows) -> Iterator[tuple[str, Rows]]:
    yield "all", rows
    by_scope: dict[str, Rows] = defaultdict(list)
    for row in rows:
        grade = row["grade"]
        by_scope[f"grade_{grade}"].append(row)
        by_scope["k5" if grade <= 5 else "beyond"].append(row)
        if grade in (6, 7):
            by_scope["near"].append(row)
    yield from sorted(by_scope.items())


def _coverage(rows: Rows) -> Record:
    valid = [r for r in rows if r["answer"] is not None]
    return {
        "n": len(rows),
        "accuracy": fmean(r["correct"] for r in rows),
        "answer_parse_rate": len(valid) / len(rows),
        "parsed_accuracy": fmean(r["correct"] for r in valid) if valid else None,
        "refusal_rate": fmean(r["refused"] for r in rows)
        if "refused" in rows[0] and rows[0]["form"] == "open"
        else None,
        "verbal_parse_rate_given_answer": (
            fmean(score(r, "verbal") is not None for r in valid) if valid else None
        ),
        "prospective_parse_rate": fmean(score(r, "prospective") is not None for r in rows),
    }


def summarize(rows: Rows) -> dict[str, Rows]:
    tables: dict[str, Rows] = {"coverage": [], "metrics": [], "reliability": [], "curves": []}
    for key, configuration in groups(rows, "size", "family", "model_id", "form"):
        for scope, subset in _scopes(configuration):
            base = {**key, "scope": scope}
            tables["coverage"].append({**base, **_coverage(subset)})
            common = [r for r in subset if all(score(r, m) is not None for m in METHODS)]
            for method in (*METHODS, "prospective"):
                prospective = method == "prospective"
                probability = method in ("prospective", "verbal", "p_true") or (
                    method == "msp" and key["form"] == "mcq"
                )
                for support in ("available",) if prospective else ("available", "common"):
                    pool = subset if support == "available" else common
                    valid = [(r, s) for r in pool if (s := score(r, method)) is not None]
                    scores = [s for _, s in valid]
                    labels = [r["correct"] for r, _ in valid]
                    target = [r["sample_accuracy"] for r, _ in valid] if prospective else labels
                    summary = {
                        **base,
                        "support": support,
                        "method": method,
                        "event": "sample_success" if prospective else "fixed_answer_correct",
                        "probability": probability,
                        "n": len(scores),
                        "total": len(subset),
                        "coverage": len(scores) / len(subset),
                        "target_mean": fmean(target) if valid else None,
                    }
                    if probability:
                        stats, bins = probability_metrics(scores, target)
                        summary.update(stats)
                        for cell in bins:
                            tables["reliability"].append(
                                {**base, "support": support, "method": method, **cell}
                            )
                    if not prospective:
                        ranking, curve = ranking_metrics(
                            scores, labels, lower_better=method in LOWER_BETTER
                        )
                        summary.update(ranking)
                        if scope == "all" and support == "common":
                            for point in curve:
                                tables["curves"].append(
                                    {**base, "support": support, "method": method, **point}
                                )
                    tables["metrics"].append(summary)
    return tables


def matched_agreement(rows: Rows) -> Rows:
    """Within a fixed repeat rate, compare verbal reports for right vs wrong answers."""
    result: Rows = []
    selected: Rows = []
    for row in rows:
        agreement, verbal = score(row, "agreement"), score(row, "verbal")
        if agreement is not None and verbal is not None:
            selected.append(
                {
                    "size": row["size"],
                    "family": row["family"],
                    "form": row["form"],
                    "scope": "k5" if row["grade"] <= 5 else "beyond",
                    "agreement": agreement,
                    "verbal": verbal,
                    "correct": row["correct"],
                }
            )
    for key, group in groups(selected, "size", "family", "form", "scope", "agreement"):
        right = [r["verbal"] for r in group if r["correct"]]
        wrong = [r["verbal"] for r in group if not r["correct"]]
        result.append(
            {
                **key,
                "n_correct": len(right),
                "n_wrong": len(wrong),
                "verbal_correct": fmean(right) if right else None,
                "verbal_wrong": fmean(wrong) if wrong else None,
                "difference": fmean(right) - fmean(wrong) if right and wrong else None,
            }
        )
    return result
