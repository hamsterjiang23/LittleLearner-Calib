"""Proper scores, reliability bins and tie-aware ranking for binary correctness."""

import math
from collections.abc import Sequence
from itertools import groupby
from statistics import fmean

# NLL uses natural logs and always discloses the clipping floor in the report.
LOG_FLOOR = 1e-12
Stats = dict[str, float | None]
Curve = list[dict[str, float]]


def probability_metrics(scores: Sequence[float], targets: Sequence[float]) -> tuple[Stats, Curve]:
    """Targets may be sample success fractions. Proper scores average over draws."""
    if len(scores) != len(targets):
        raise ValueError("one target per probability required")
    if not scores:
        return {}, []
    buckets: list[list[tuple[float, float]]] = [[] for _ in range(10)]
    brier, mse, nll = 0.0, 0.0, 0.0
    for c, y in zip(scores, targets, strict=True):
        if not (0.0 <= c <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError("expected probabilities and targets in [0,1]")
        buckets[min(9, int(c * 10))].append((c, y))
        brier += y * (1 - c) ** 2 + (1 - y) * c**2
        mse += (c - y) ** 2
        p = min(1 - LOG_FLOOR, max(LOG_FLOOR, c))
        nll -= y * math.log(p) + (1 - y) * math.log1p(-p)
    bins: Curve = []
    ece = 0.0
    for i, bucket in enumerate(buckets):
        if bucket:
            conf = fmean(c for c, _ in bucket)
            accuracy = fmean(y for _, y in bucket)
            ece += len(bucket) * abs(conf - accuracy)
            bins.append(
                dict(
                    lower=i / 10,
                    upper=(i + 1) / 10,
                    count=len(bucket),
                    confidence=conf,
                    accuracy=accuracy,
                )
            )
    n = len(scores)
    return {
        "mean_confidence": fmean(scores),
        "signed_gap": fmean(scores) - fmean(targets),
        "ece": ece / n,
        "brier": brier / n,
        "mse_to_target": mse / n,
        "nll": nll / n,
    }, bins


def ranking_metrics(
    scores: Sequence[float], correct: Sequence[bool], *, lower_better: bool = False
) -> tuple[Stats, Curve]:
    """Positive class is correct. AURC averages over all permutations within ties."""
    if len(scores) != len(correct):
        raise ValueError("one correctness label per score required")
    if not scores:
        return {}, []
    if not all(math.isfinite(x) for x in scores):
        raise ValueError("ranking scores must be finite")
    n = len(scores)
    positives = sum(correct)
    negatives = n - positives
    ordered = sorted(zip(scores, correct, strict=True), reverse=not lower_better)
    curve: Curve = []
    successes, count = 0, 0
    wins, ap_num, sum_risk = 0.0, 0.0, 0.0
    for threshold, ties in groupby(ordered, key=lambda pair: pair[0]):
        labels = [y for _, y in ties]
        size = len(labels)
        hits = sum(labels)
        misses = size - hits
        wins += misses * (successes + 0.5 * hits)
        previous_errors = count - successes
        for k in range(1, size + 1):
            sum_risk += (previous_errors + k * misses / size) / (count + k)
        successes += hits
        count += size
        precision = successes / count
        ap_num += precision * hits
        curve.append(dict(threshold=threshold, coverage=count / n, risk=1 - precision))
    two_classes = bool(positives and negatives)
    return {
        "auroc": wins / (positives * negatives) if two_classes else None,
        "auprc": ap_num / positives if two_classes else None,
        "aurc": sum_risk / n,
    }, curve
