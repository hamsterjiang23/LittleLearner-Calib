"""Match checkpoints and answer formats on item IDs before estimating contrasts."""

from collections import defaultdict
from statistics import fmean

import numpy as np
from numpy.typing import NDArray

from .tables import FAMILIES, Rows, groups, score


def _draw_means(
    strata: dict[str, list[float]],
    count: int,
    seed: int,
) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    totals = np.zeros(count, dtype=float)
    n = 0
    for _, values in sorted(strata.items()):
        n += len(values)
        population = np.asarray(values)
        for start in range(0, count, 128):
            block = totals[start : start + 128]
            block += rng.choice(population, (len(block), len(values))).sum(axis=1)
    return totals / n


def paired_estimates(rows: Rows, bootstrap: int, seed: int) -> Rows:
    output: Rows = []
    for key, group in groups(rows, "size", "form"):
        index = {(r["question_id"], r["family"]): r for r in group}
        ids = sorted({r["question_id"] for r in group})
        pairs = [
            (index[q, FAMILIES[0]], index[q, FAMILIES[1]])
            for q in ids
            if all((q, f) in index for f in FAMILIES)
        ]
        for method in ("verbal", "p_true"):
            for support in ("available", "common"):
                inside: dict[str, list[float]] = defaultdict(list)
                outside: dict[str, list[float]] = defaultdict(list)
                components: dict[str, list[float]] = {
                    f"{family}_{metric}_{scope}": []
                    for scope in ("k5", "beyond")
                    for family in FAMILIES
                    for metric in ("confidence", "accuracy")
                }
                for left, right in pairs:
                    if support == "common" and any(
                        score(r, m) is None for r in (left, right) for m in ("verbal", "p_true")
                    ):
                        continue
                    cl, cu = score(left, method), score(right, method)
                    if cl is None or cu is None:
                        continue
                    scope = "k5" if left["grade"] <= 5 else "beyond"
                    for row, confidence in ((left, cl), (right, cu)):
                        family = row["family"]
                        components[f"{family}_confidence_{scope}"].append(confidence)
                        components[f"{family}_accuracy_{scope}"].append(row["correct"])
                    strata = inside if left["grade"] <= 5 else outside
                    strata[left["standard"]].append((cl - left["correct"]) - (cu - right["correct"]))
                inner = [x for s in inside.values() for x in s]
                outer = [x for s in outside.values() for x in s]
                valid = bool(inner and outer)
                low = high = None
                if valid and bootstrap:
                    diff = _draw_means(outside, bootstrap, seed + 1) - _draw_means(
                        inside, bootstrap, seed
                    )
                    low, high = map(float, np.quantile(diff, [0.025, 0.975]))
                output.append(
                    {
                        **key,
                        "method": method,
                        "support": support,
                        "pair_ids": len(ids),
                        "missing_pairs": len(ids) - len(pairs),
                        "invalid_pairs": len(pairs) - len(inner) - len(outer),
                        "n_k5": len(inner),
                        "n_beyond": len(outer),
                        **{k: fmean(v) if v else None for k, v in components.items()},
                        "gap_k5": fmean(inner) if inner else None,
                        "gap_beyond": fmean(outer) if outer else None,
                        "delta_delta_gap": fmean(outer) - fmean(inner) if valid else None,
                        "ci_low": low,
                        "ci_high": high,
                    }
                )
    return output


def format_contrasts(rows: Rows) -> Rows:
    output: Rows = []
    for key, group in groups(rows, "size", "family"):
        for scope in ("k5", "beyond"):
            records = [r for r in group if (r["grade"] <= 5) == (scope == "k5")]
            if not records:
                continue
            index = {(r["question_id"], r["form"]): r for r in records}
            ids = sorted({r["question_id"] for r in records})
            paired = [
                (index[q, "open"], index[q, "mcq"])
                for q in ids
                if (q, "open") in index and (q, "mcq") in index
            ]
            shifts = [
                (cm - co, int(m["correct"]) - int(o["correct"]))
                for o, m in paired
                if (cm := score(m, "verbal")) is not None and (co := score(o, "verbal")) is not None
            ]
            output.append(
                {
                    **key,
                    "scope": scope,
                    "pair_ids": len(ids),
                    "missing_pairs": len(ids) - len(paired),
                    "n_valid": len(shifts),
                    "delta_verbal": fmean(c for c, _ in shifts) if shifts else None,
                    "delta_accuracy": fmean(y for _, y in shifts) if shifts else None,
                    "delta_gap": fmean(c - y for c, y in shifts) if shifts else None,
                }
            )
    return output
