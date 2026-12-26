"""Statistical inference for Experiments 1-5: stratified bootstrap, Split-Sample IV, permutation, BH-FDR."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from statistics import fmean
from typing import Any

import numpy as np

from littlelearner_calib.audit.parsing import is_equation_standard
from littlelearner_calib.confidence import entropy
from littlelearner_calib.metrics import probability_metrics, ranking_metrics

Record = dict[str, Any]
Rows = list[Record]

LOWER_BETTER_METHODS: set[str] = {
    "full_token_entropy",
    "ans_token_entropy",
    "answer_entropy",
    "retro_prefill_entropy",
    "prospective_prefill_entropy",
}

PROB_METHODS: set[str] = {
    "p_true",
    "retro_prefill_pct",
    "verbal_0shot_strict",
    "verbal_2shot_strict",
    "prospective_prefill_pct",
    "prospective_verbal_strict",
}

ALL_RETRO_SIGNALS: tuple[str, ...] = (
    "p_true_logodds",
    "p_true",
    "retro_prefill_pct",
    "ans_avg_logprob",
    "ans_token_entropy",
    "ans_msp",
    "ans_margin",
    "full_avg_logprob",
    "full_token_entropy",
    "agreement",
    "answer_entropy",
    "verbal_0shot_strict",
    "verbal_2shot_strict",
    "linguistic",
)

ALL_PROSPECTIVE_SIGNALS: tuple[str, ...] = (
    "prospective_prefill_pct",
    "prospective_verbal_strict",
)


def _tie_win(diff: float) -> float:
    if diff > 1e-12:
        return 1.0
    if diff < -1e-12:
        return 0.0
    return 0.5


def bh_fdr(p_values: Sequence[float | None]) -> list[float | None]:
    """Benjamini-Hochberg FDR adjusted q-values, preserving None slots."""
    valid = [(i, p) for i, p in enumerate(p_values) if p is not None and math.isfinite(p)]
    out: list[float | None] = [None] * len(p_values)
    if not valid:
        return out
    m = len(valid)
    ordered = sorted(valid, key=lambda pair: pair[1])
    q_vals = [0.0] * m
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        rank = rank_rev + 1
        p = ordered[rank_rev][1]
        running_min = min(running_min, p * m / rank)
        q_vals[rank_rev] = min(1.0, max(0.0, running_min))
    for (orig_idx, _), q in zip(ordered, q_vals, strict=True):
        out[orig_idx] = q
    return out


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Exact tie-aware Kendall's tau-b (matching Moran & Whiting 2026)."""
    n = len(x)
    if n < 2 or n != len(y):
        return None
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        xi, yi = x[i], y[i]
        for j in range(i + 1, n):
            dx = xi - x[j]
            dy = yi - y[j]
            tx = abs(dx) <= 1e-12
            ty = abs(dy) <= 1e-12
            if tx and ty:
                continue
            if tx:
                ties_x += 1
            elif ty:
                ties_y += 1
            elif dx * dy > 0:
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return (concordant - discordant) / denom if denom > 0 else None


def pearson_r(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) < 2 or len(x) != len(y):
        return None
    ax = np.asarray(x, dtype=float)
    ay = np.asarray(y, dtype=float)
    sx = float(np.std(ax))
    sy = float(np.std(ay))
    if sx <= 1e-12 or sy <= 1e-12:
        return None
    return float(np.corrcoef(ax, ay)[0, 1])


def _ranks(vals: Sequence[float]) -> list[float]:
    n = len(vals)
    indexed = sorted(enumerate(vals), key=lambda p: p[1])
    out = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(indexed[j + 1][1] - indexed[i][1]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            out[indexed[k][0]] = avg_r
        i = j + 1
    return out


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) < 2 or len(x) != len(y):
        return None
    return pearson_r(_ranks(x), _ranks(y))


def stratified_bootstrap_ci(
    items: Sequence[Record],
    stat_fn: Callable[[list[Record]], float | None],
    *,
    strata_key: str = "standard",
    n_boot: int = 1000,
    seed: int = 42,
    null_value: float = 0.0,
) -> tuple[float | None, float | None, float | None, int]:
    """Stratified bootstrap over question strata.

    Returns (ci_low, ci_high, two_sided_p_vs_null, n_valid_boot).
    """
    if not items or n_boot <= 0:
        return None, None, None, 0
    if len(items) < 2:
        # A single item has no sampling variability to estimate: report the count only.
        return None, None, None, 0
    by_stratum: dict[str, list[Record]] = defaultdict(list)
    for row in items:
        by_stratum[str(row[strata_key])].append(row)
    # Guard against degenerate zero-variance bootstrap when >50% of strata are singletons
    n_singletons = sum(1 for grp in by_stratum.values() if len(grp) == 1)
    if len(items) >= 4 and n_singletons > 0.5 * len(by_stratum):
        # Fall back to coarser grade strata if available, else unstratified item-level resampling
        if "grade" in items[0]:
            by_grade: dict[str, list[Record]] = defaultdict(list)
            for row in items:
                by_grade[str(row["grade"])].append(row)
            if sum(1 for grp in by_grade.values() if len(grp) == 1) <= 0.5 * len(by_grade):
                by_stratum = by_grade
            else:
                by_stratum = {"_all": list(items)}
        else:
            by_stratum = {"_all": list(items)}
    strata_lists = [by_stratum[k] for k in sorted(by_stratum)]
    rng = np.random.default_rng(seed)
    draws: list[float] = []
    for _ in range(n_boot):
        sample: list[Record] = []
        for stratum in strata_lists:
            m = len(stratum)
            idxs = rng.integers(0, m, size=m)
            for idx in idxs:
                sample.append(stratum[int(idx)])
        val = stat_fn(sample)
        if val is not None and math.isfinite(val):
            draws.append(val)
    if len(draws) < max(20, n_boot // 5):
        return None, None, None, len(draws)
    arr = np.asarray(draws, dtype=float)
    lo, hi = (float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975)))
    if float(np.ptp(arr)) <= 1e-12:
        # Degenerate (zero-variance) bootstrap distribution: no valid p-value.
        return None, None, None, len(draws)
    # Two-sided bootstrap p-value against null_value
    p_hi = float((np.sum(arr >= null_value) + 1) / (len(arr) + 1))
    p_lo = float((np.sum(arr <= null_value) + 1) / (len(arr) + 1))
    p_val = min(1.0, 2.0 * min(p_hi, p_lo))
    return lo, hi, p_val, len(draws)


def get_signal(row: Record, method: str) -> float | None:
    """Retrieve a numeric signal from a generation row, orienting higher=more confident if requested."""
    val: Any
    if method == "prospective_prefill_pct":
        val = row.get("prospective", {}).get("prefill_pct")
    elif method == "prospective_verbal_strict":
        val = row.get("prospective", {}).get("verbal_strict")
    elif method == "prospective_prefill_entropy":
        val = row.get("prospective", {}).get("prefill_entropy")
    else:
        val = row.get("scores", {}).get(method)
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        return None
    return float(val)


def oriented_signal(row: Record, method: str) -> float | None:
    """Return signal oriented so higher ALWAYS means more confident."""
    val = get_signal(row, method)
    if val is None:
        return None
    return -val if method in LOWER_BETTER_METHODS else val


def scopes_for_row(row: Record) -> list[str]:
    grade = int(row["grade"])
    std = str(row["standard"])
    out = ["all", f"grade_{grade}"]
    if grade <= 5:
        out.append("k5")
    else:
        out.append("beyond")
        if is_equation_standard(std):
            out.append("eq_8")
        else:
            out.append("near_6_7")
    return out


def _half_sample_accuracy(row: Record, half: int) -> float | None:
    draws: list[str | None] = row.get("samples_normalized", [])
    k = len(draws)
    if k < 2:
        return None
    mid = k // 2
    sub = draws[:mid] if half == 0 else draws[mid : 2 * mid]
    if not sub:
        return None
    gold = row["gold"]
    return sum(1 for x in sub if x == gold) / len(sub)


def _half_agreement(row: Record, half: int) -> float | None:
    draws: list[str | None] = row.get("samples_normalized", [])
    ans = row.get("answer")
    k = len(draws)
    if k < 2 or ans is None:
        return None
    mid = k // 2
    sub = draws[:mid] if half == 0 else draws[mid : 2 * mid]
    return sum(1 for x in sub if x == ans) / len(sub)


def _half_answer_entropy(row: Record, half: int) -> float | None:
    draws: list[str | None] = row.get("samples_normalized", [])
    k = len(draws)
    if k < 2:
        return None
    mid = k // 2
    sub = draws[:mid] if half == 0 else draws[mid : 2 * mid]
    counts = Counter(x for x in sub if x is not None)
    valid = sum(counts.values())
    if valid == 0:
        return None
    return entropy([n / valid for n in counts.values()])


def _resolve_family_pair(families: set[str]) -> tuple[str, str] | None:
    """Resolve canonical (reference_L, comparison_U) family pair for paired analyses."""
    if "littlelearner" in families and "unfiltered" in families:
        return ("littlelearner", "unfiltered")
    if "base" in families and "instruct" in families:
        return ("base", "instruct")
    return None


def _slot_for_family(family: str) -> str:
    if family == "littlelearner":
        return "a_L"
    if family == "unfiltered":
        return "a_U"
    return f"a_{family}"


def exp1_competence_and_did(gen_rows: Rows, *, n_boot: int = 1000, seed: int = 42) -> dict[str, Rows]:
    """Experiment 1: Single-model competence/calibration + paired cross-boundary DiD."""
    coverage_rows: Rows = []
    metric_rows: Rows = []
    paired_rows: Rows = []

    by_model: dict[tuple[str, str, str], Rows] = defaultdict(list)
    for r in gen_rows:
        by_model[(r["size"], r["family"], r["model_id"])].append(r)

    for (size, family, model_id), m_rows in sorted(by_model.items()):
        by_scope: dict[str, Rows] = defaultdict(list)
        for r in m_rows:
            for sc in scopes_for_row(r):
                by_scope[sc].append(r)

        for scope, sub in sorted(by_scope.items()):
            valid_ans = [r for r in sub if r["format_ok"]]
            n = len(sub)
            v0_ok = [r for r in valid_ans if get_signal(r, "verbal_0shot_strict") is not None]
            v2_ok = [r for r in valid_ans if get_signal(r, "verbal_2shot_strict") is not None]
            pre_ok = [r for r in sub if get_signal(r, "prospective_verbal_strict") is not None]
            hijack_v0 = (
                fmean(bool(r.get("verbal_audit", {}).get("v0_hijacked")) for r in valid_ans)
                if valid_ans
                else None
            )
            hijack_pre = fmean(bool(r.get("prospective", {}).get("hijacked")) for r in sub)
            coverage_rows.append(
                {
                    "size": size,
                    "family": family,
                    "model_id": model_id,
                    "scope": scope,
                    "n": n,
                    "greedy_acc": fmean(bool(r["correct"]) for r in sub),
                    "avg_at_k": fmean(float(r["sample_accuracy"]) for r in sub),
                    "pass_at_k": fmean(bool(r["pass_at_k"]) for r in sub),
                    "parse_rate": len(valid_ans) / n,
                    "parsed_acc": fmean(bool(r["correct"]) for r in valid_ans) if valid_ans else None,
                    "refusal_rate": fmean(bool(r["refused"]) for r in sub),
                    "mean_valid_samples_frac": fmean(
                        r["valid_samples"] / r["sample_count"] for r in sub
                    ),
                    "verbal_0shot_rate": len(v0_ok) / len(valid_ans) if valid_ans else None,
                    "verbal_2shot_rate": len(v2_ok) / len(valid_ans) if valid_ans else None,
                    "prospective_verbal_rate": len(pre_ok) / n,
                    "v0_hijack_rate": hijack_v0,
                    "pre_hijack_rate": hijack_pre,
                }
            )

            for method in (*ALL_RETRO_SIGNALS, *ALL_PROSPECTIVE_SIGNALS):
                is_pro = method.startswith("prospective_")
                valid = [(r, s) for r in sub if (s := get_signal(r, method)) is not None]
                scores = [s for _, s in valid]
                y_bin = [bool(r["correct"]) for r, _ in valid]
                y_target = [float(r["sample_accuracy"]) for r, _ in valid] if is_pro else y_bin
                entry: Record = {
                    "size": size,
                    "family": family,
                    "model_id": model_id,
                    "scope": scope,
                    "method": method,
                    "event": "sample_success" if is_pro else "fixed_answer_correct",
                    "n": len(valid),
                    "total": n,
                    "coverage": len(valid) / n,
                    "mean_score": fmean(scores) if scores else None,
                    "target_mean": fmean(y_target) if valid else None,
                }
                if method in PROB_METHODS and scores:
                    p_stats, _ = probability_metrics(scores, y_target)
                    entry.update(p_stats)
                if not is_pro and scores:
                    r_stats, _ = ranking_metrics(
                        scores, y_bin, lower_better=(method in LOWER_BETTER_METHODS)
                    )
                    entry.update(r_stats)
                elif is_pro and scores:
                    # Also report prospective correlation with sample_accuracy
                    entry["spearman_vs_sample_acc"] = spearman_rho(scores, y_target)
                    entry["kendall_vs_sample_acc"] = kendall_tau_b(scores, y_target)
                metric_rows.append(entry)

    # Paired cross-boundary DiD (Unfiltered vs LittleLearner)
    by_size: dict[str, dict[tuple[str, str], Record]] = defaultdict(dict)
    for r in gen_rows:
        by_size[r["size"]][(r["question_id"], r["family"])] = r

    for size, index in sorted(by_size.items()):
        pair_fams = _resolve_family_pair({fam for _, fam in index})
        if pair_fams is None:
            continue
        fam_l, fam_u = pair_fams
        qids = sorted({qid for qid, _ in index})
        paired_items = [
            {
                "question_id": qid,
                "standard": index[(qid, fam_l)]["standard"],
                "grade": index[(qid, fam_l)]["grade"],
                "L": index[(qid, fam_l)],
                "U": index[(qid, fam_u)],
            }
            for qid in qids
            if (qid, fam_l) in index and (qid, fam_u) in index
        ]
        if not paired_items:
            continue

        # Pure competence contrast (all paired items, independent of confidence signal)
        for target_kind in ("greedy_acc", "avg_at_k", "pass_at_k"):

            def _val(rec: Record, tk: str = target_kind) -> float:
                if tk == "greedy_acc":
                    return float(bool(rec["correct"]))
                if tk == "avg_at_k":
                    return float(rec["sample_accuracy"])
                return float(bool(rec["pass_at_k"]))

            k5_items = [it for it in paired_items if it["grade"] <= 5]
            by_items = [it for it in paired_items if it["grade"] >= 6]
            if not k5_items or not by_items:
                continue

            def _dp(sub_it: list[Record]) -> float | None:
                return fmean(_val(it["U"]) - _val(it["L"]) for it in sub_it) if sub_it else None

            def _dd_p(all_it: list[Record]) -> float | None:
                a = [it for it in all_it if it["grade"] <= 5]
                b = [it for it in all_it if it["grade"] >= 6]
                if not a or not b:
                    return None
                return fmean(_val(it["U"]) - _val(it["L"]) for it in b) - fmean(
                    _val(it["U"]) - _val(it["L"]) for it in a
                )

            dp_k5 = _dp(k5_items)
            dp_by = _dp(by_items)
            ddp = (dp_by - dp_k5) if (dp_k5 is not None and dp_by is not None) else None
            lo_k5, hi_k5, p_k5, _ = stratified_bootstrap_ci(k5_items, _dp, n_boot=n_boot, seed=seed)
            lo_by, hi_by, p_by, _ = stratified_bootstrap_ci(by_items, _dp, n_boot=n_boot, seed=seed + 1)
            lo_dd, hi_dd, p_dd, _ = stratified_bootstrap_ci(
                paired_items, _dd_p, n_boot=n_boot, seed=seed + 2
            )
            paired_rows.append(
                {
                    "size": size,
                    "method": f"COMPETENCE:{target_kind}",
                    "n_k5": len(k5_items),
                    "n_beyond": len(by_items),
                    "L_acc_k5": fmean(_val(it["L"]) for it in k5_items),
                    "U_acc_k5": fmean(_val(it["U"]) for it in k5_items),
                    "L_acc_beyond": fmean(_val(it["L"]) for it in by_items),
                    "U_acc_beyond": fmean(_val(it["U"]) for it in by_items),
                    "delta_p_k5": dp_k5,
                    "delta_p_k5_ci_low": lo_k5,
                    "delta_p_k5_ci_high": hi_k5,
                    "delta_p_k5_p": p_k5,
                    "delta_p_beyond": dp_by,
                    "delta_p_beyond_ci_low": lo_by,
                    "delta_p_beyond_ci_high": hi_by,
                    "delta_p_beyond_p": p_by,
                    "dd_p": ddp,
                    "dd_p_ci_low": lo_dd,
                    "dd_p_ci_high": hi_dd,
                    "dd_p_p": p_dd,
                    "L_conf_k5": None,
                    "U_conf_k5": None,
                    "L_conf_beyond": None,
                    "U_conf_beyond": None,
                    "delta_c_k5": None,
                    "delta_c_beyond": None,
                    "dd_c": None,
                    "dd_c_ci_low": None,
                    "dd_c_ci_high": None,
                    "dd_c_p": None,
                    "gap_k5": None,
                    "gap_beyond": None,
                    "delta_delta_gap": None,
                    "ddg_ci_low": None,
                    "ddg_ci_high": None,
                    "ddg_p": None,
                }
            )

        # Confidence signal paired contrasts & DiD
        for method in (*ALL_RETRO_SIGNALS, *ALL_PROSPECTIVE_SIGNALS):
            is_pro = method.startswith("prospective_")
            valid_pairs: Rows = []
            for it in paired_items:
                cl = oriented_signal(it["L"], method)
                cu = oriented_signal(it["U"], method)
                if cl is None or cu is None:
                    continue
                yl = float(it["L"]["sample_accuracy"]) if is_pro else float(bool(it["L"]["correct"]))
                yu = float(it["U"]["sample_accuracy"]) if is_pro else float(bool(it["U"]["correct"]))
                valid_pairs.append({**it, "cl": cl, "cu": cu, "yl": yl, "yu": yu})
            k5_v = [it for it in valid_pairs if it["grade"] <= 5]
            by_v = [it for it in valid_pairs if it["grade"] >= 6]
            if not k5_v or not by_v:
                continue

            dc_k5 = fmean(it["cu"] - it["cl"] for it in k5_v)
            dc_by = fmean(it["cu"] - it["cl"] for it in by_v)
            ddc = dc_by - dc_k5

            def _dd_c(all_it: list[Record]) -> float | None:
                a = [it for it in all_it if it["grade"] <= 5]
                b = [it for it in all_it if it["grade"] >= 6]
                if not a or not b:
                    return None
                return fmean(it["cu"] - it["cl"] for it in b) - fmean(it["cu"] - it["cl"] for it in a)

            lo_ddc, hi_ddc, p_ddc, _ = stratified_bootstrap_ci(
                valid_pairs, _dd_c, n_boot=n_boot, seed=seed + 10
            )

            # Signed gap DiD only for probability-scale signals
            gap_k5 = gap_by = ddg = lo_ddg = hi_ddg = p_ddg = None
            if method in PROB_METHODS:
                gap_k5 = fmean((it["cl"] - it["yl"]) - (it["cu"] - it["yu"]) for it in k5_v)
                gap_by = fmean((it["cl"] - it["yl"]) - (it["cu"] - it["yu"]) for it in by_v)
                ddg = gap_by - gap_k5

                def _ddg_fn(all_it: list[Record]) -> float | None:
                    a = [it for it in all_it if it["grade"] <= 5]
                    b = [it for it in all_it if it["grade"] >= 6]
                    if not a or not b:
                        return None
                    ga = fmean((it["cl"] - it["yl"]) - (it["cu"] - it["yu"]) for it in a)
                    gb = fmean((it["cl"] - it["yl"]) - (it["cu"] - it["yu"]) for it in b)
                    return gb - ga

                lo_ddg, hi_ddg, p_ddg, _ = stratified_bootstrap_ci(
                    valid_pairs, _ddg_fn, n_boot=n_boot, seed=seed + 11
                )

            paired_rows.append(
                {
                    "size": size,
                    "method": method,
                    "n_k5": len(k5_v),
                    "n_beyond": len(by_v),
                    "L_acc_k5": fmean(it["yl"] for it in k5_v),
                    "U_acc_k5": fmean(it["yu"] for it in k5_v),
                    "L_acc_beyond": fmean(it["yl"] for it in by_v),
                    "U_acc_beyond": fmean(it["yu"] for it in by_v),
                    "delta_p_k5": fmean(it["yu"] - it["yl"] for it in k5_v),
                    "delta_p_k5_ci_low": None,
                    "delta_p_k5_ci_high": None,
                    "delta_p_k5_p": None,
                    "delta_p_beyond": fmean(it["yu"] - it["yl"] for it in by_v),
                    "delta_p_beyond_ci_low": None,
                    "delta_p_beyond_ci_high": None,
                    "delta_p_beyond_p": None,
                    "dd_p": fmean(it["yu"] - it["yl"] for it in by_v)
                    - fmean(it["yu"] - it["yl"] for it in k5_v),
                    "dd_p_ci_low": None,
                    "dd_p_ci_high": None,
                    "dd_p_p": None,
                    "L_conf_k5": fmean(it["cl"] for it in k5_v),
                    "U_conf_k5": fmean(it["cu"] for it in k5_v),
                    "L_conf_beyond": fmean(it["cl"] for it in by_v),
                    "U_conf_beyond": fmean(it["cu"] for it in by_v),
                    "delta_c_k5": dc_k5,
                    "delta_c_beyond": dc_by,
                    "dd_c": ddc,
                    "dd_c_ci_low": lo_ddc,
                    "dd_c_ci_high": hi_ddc,
                    "dd_c_p": p_ddc,
                    "gap_k5": gap_k5,
                    "gap_beyond": gap_by,
                    "delta_delta_gap": ddg,
                    "ddg_ci_low": lo_ddg,
                    "ddg_ci_high": hi_ddg,
                    "ddg_p": p_ddg,
                }
            )

    # Apply BH-FDR across dd_c_p and ddg_p
    q_ddc = bh_fdr([r["dd_c_p"] for r in paired_rows])
    q_ddg = bh_fdr([r["ddg_p"] for r in paired_rows])
    for r, q1, q2 in zip(paired_rows, q_ddc, q_ddg, strict=True):
        r["dd_c_q"] = q1
        r["ddg_q"] = q2

    return {"exp1_coverage": coverage_rows, "exp1_metrics": metric_rows, "exp1_paired": paired_rows}


def _split_sample_iv_slope(items: list[Record]) -> float | None:
    """Symmetrized Split-Sample IV estimator of Cov(dc, dp) / Var(dp), eliminating sampling attenuation."""
    if len(items) < 4:
        return None
    dpa = np.asarray([it["dp_a"] for it in items], dtype=float)
    dpb = np.asarray([it["dp_b"] for it in items], dtype=float)
    dca = np.asarray([it["dc_for_a"] for it in items], dtype=float)
    dcb = np.asarray([it["dc_for_b"] for it in items], dtype=float)
    # Cov(dp_a, dp_b) estimates Var(true dp) without sampling variance bias
    denom = float(np.cov(dpa, dpb, ddof=1)[0, 1])
    if denom <= 1e-6:
        return None
    num1 = float(np.cov(dcb, dpa, ddof=1)[0, 1])
    num2 = float(np.cov(dca, dpb, ddof=1)[0, 1])
    return 0.5 * (num1 + num2) / denom


def _within_standard_demean(items: list[Record], key: str) -> list[float]:
    by_std: dict[str, list[float]] = defaultdict(list)
    for it in items:
        by_std[str(it["standard"])].append(float(it[key]))
    means = {s: fmean(vs) for s, vs in by_std.items()}
    return [float(it[key]) - means[str(it["standard"])] for it in items]


def exp2_individuated_metacognition(
    gen_rows: Rows, *, n_boot: int = 1000, n_perm: int = 1000, seed: int = 42
) -> dict[str, Rows]:
    """Experiment 2: Continuous Split-Sample IV (dc vs dp) & Discordant-Pair winner selection."""
    iv_rows: Rows = []
    bin_rows: Rows = []
    discordant_rows: Rows = []

    by_size: dict[str, dict[tuple[str, str], Record]] = defaultdict(dict)
    for r in gen_rows:
        by_size[r["size"]][(r["question_id"], r["family"])] = r

    for size, index in sorted(by_size.items()):
        pair_fams = _resolve_family_pair({fam for _, fam in index})
        if pair_fams is None:
            continue
        fam_l, fam_u = pair_fams
        qids = sorted({qid for qid, _ in index})
        paired = [
            {
                "question_id": qid,
                "standard": index[(qid, fam_l)]["standard"],
                "grade": int(index[(qid, fam_l)]["grade"]),
                "L": index[(qid, fam_l)],
                "U": index[(qid, fam_u)],
            }
            for qid in qids
            if (qid, fam_l) in index and (qid, fam_u) in index
        ]
        if not paired:
            continue

        for scope in ("all", "k5", "beyond"):
            sub = [
                it
                for it in paired
                if scope == "all"
                or (scope == "k5" and it["grade"] <= 5)
                or (scope == "beyond" and it["grade"] >= 6)
            ]
            if not sub:
                continue

            # 2A. Continuous Split-Sample IV (Delta c vs Delta p)
            for method in (*ALL_PROSPECTIVE_SIGNALS, *ALL_RETRO_SIGNALS):
                valid_iv: Rows = []
                for it in sub:
                    pa_l, pb_l = _half_sample_accuracy(it["L"], 0), _half_sample_accuracy(it["L"], 1)
                    pa_u, pb_u = _half_sample_accuracy(it["U"], 0), _half_sample_accuracy(it["U"], 1)
                    if None in (pa_l, pb_l, pa_u, pb_u):
                        continue
                    assert (
                        pa_l is not None and pb_l is not None and pa_u is not None and pb_u is not None
                    )
                    # For sampling-based signals, use disjoint half from dp to prevent shared-noise leakage!
                    if method == "agreement":
                        cl_a, cu_a = _half_agreement(it["L"], 0), _half_agreement(it["U"], 0)
                        cl_b, cu_b = _half_agreement(it["L"], 1), _half_agreement(it["U"], 1)
                        if None in (cl_a, cu_a, cl_b, cu_b):
                            continue
                        assert (
                            cl_a is not None
                            and cu_a is not None
                            and cl_b is not None
                            and cu_b is not None
                        )
                        dc_for_a = cu_a - cl_a
                        dc_for_b = cu_b - cl_b
                        dc_full = 0.5 * (dc_for_a + dc_for_b)
                    elif method == "answer_entropy":
                        el_a, eu_a = _half_answer_entropy(it["L"], 0), _half_answer_entropy(it["U"], 0)
                        el_b, eu_b = _half_answer_entropy(it["L"], 1), _half_answer_entropy(it["U"], 1)
                        if None in (el_a, eu_a, el_b, eu_b):
                            continue
                        assert (
                            el_a is not None
                            and eu_a is not None
                            and el_b is not None
                            and eu_b is not None
                        )
                        dc_for_a = (-eu_a) - (-el_a)
                        dc_for_b = (-eu_b) - (-el_b)
                        dc_full = 0.5 * (dc_for_a + dc_for_b)
                    else:
                        cl = oriented_signal(it["L"], method)
                        cu = oriented_signal(it["U"], method)
                        if cl is None or cu is None:
                            continue
                        dc_full = cu - cl
                        dc_for_a = dc_full
                        dc_for_b = dc_full
                    valid_iv.append(
                        {
                            "question_id": it["question_id"],
                            "standard": it["standard"],
                            "dp_a": pa_u - pa_l,
                            "dp_b": pb_u - pb_l,
                            "dp_full": float(it["U"]["sample_accuracy"])
                            - float(it["L"]["sample_accuracy"]),
                            "dc_full": dc_full,
                            "dc_for_a": dc_for_a,
                            "dc_for_b": dc_for_b,
                        }
                    )
                if len(valid_iv) < 6:
                    continue
                beta_iv = _split_sample_iv_slope(valid_iv)
                lo_iv, hi_iv, p_iv, n_vb = stratified_bootstrap_ci(
                    valid_iv, _split_sample_iv_slope, n_boot=n_boot, seed=seed + 20
                )
                dp_list = [r["dp_full"] for r in valid_iv]
                dc_list = [r["dc_full"] for r in valid_iv]
                dp_res = _within_standard_demean(valid_iv, "dp_full")
                dc_res = _within_standard_demean(valid_iv, "dc_full")
                iv_rows.append(
                    {
                        "size": size,
                        "scope": scope,
                        "method": method,
                        "n": len(valid_iv),
                        "mean_dp": fmean(dp_list),
                        "mean_dc": fmean(dc_list),
                        "beta_iv": beta_iv,
                        "beta_iv_ci_low": lo_iv,
                        "beta_iv_ci_high": hi_iv,
                        "beta_iv_p": p_iv,
                        "n_valid_boot": n_vb,
                        "kendall_tau_b": kendall_tau_b(dc_list, dp_list),
                        "spearman_rho": spearman_rho(dc_list, dp_list),
                        "within_std_kendall_tau_b": kendall_tau_b(dc_res, dp_res),
                        "within_std_pearson_r": pearson_r(dc_res, dp_res),
                    }
                )

                # Symmetrized split-sample grouped curve (Half A -> bin -> Half B unbiased mean)
                if scope == "all":
                    for b_label, cond in (
                        ("dp<0 (L better)", lambda v: v < -1e-9),
                        ("dp=0 (tied)", lambda v: abs(v) <= 1e-9),
                        ("dp>0 (U better)", lambda v: v > 1e-9),
                    ):
                        # Pool both orientations (A->B and B->A) symmetrically
                        dp_out: list[float] = []
                        dc_out: list[float] = []
                        for r in valid_iv:
                            if cond(r["dp_a"]):
                                dp_out.append(r["dp_b"])
                                dc_out.append(r["dc_for_b"])
                            if cond(r["dp_b"]):
                                dp_out.append(r["dp_a"])
                                dc_out.append(r["dc_for_a"])
                        if dp_out:
                            bin_rows.append(
                                {
                                    "size": size,
                                    "method": method,
                                    "bin": b_label,
                                    "n_half_obs": len(dp_out),
                                    "unbiased_mean_dp": fmean(dp_out),
                                    "mean_dc": fmean(dc_out),
                                }
                            )

            # 2B. Discordant-Pair (One-Right-One-Wrong) Winner Selection
            both_parsed = [it for it in sub if it["L"]["format_ok"] and it["U"]["format_ok"]]
            both_right = [it for it in both_parsed if it["L"]["correct"] and it["U"]["correct"]]
            both_wrong = [it for it in both_parsed if not it["L"]["correct"] and not it["U"]["correct"]]
            only_u = [it for it in both_parsed if it["U"]["correct"] and not it["L"]["correct"]]
            only_l = [it for it in both_parsed if it["L"]["correct"] and not it["U"]["correct"]]
            disc = only_u + only_l

            for method in (*ALL_RETRO_SIGNALS, *ALL_PROSPECTIVE_SIGNALS):
                valid_d: Rows = []
                for it in disc:
                    cl = oriented_signal(it["L"], method)
                    cu = oriented_signal(it["U"], method)
                    if cl is None or cu is None:
                        continue
                    valid_d.append(
                        {
                            "question_id": it["question_id"],
                            "standard": it["standard"],
                            "diff": cu - cl,
                            "z": bool(it["U"]["correct"]),
                        }
                    )
                n_u = sum(1 for r in valid_d if r["z"])
                n_l = len(valid_d) - n_u
                auroc = ba0 = ci_lo = ci_hi = p_boot = p_perm = None
                n_perm_strata = 0
                if n_u > 0 and n_l > 0:
                    r_stats, _ = ranking_metrics([r["diff"] for r in valid_d], [r["z"] for r in valid_d])
                    auroc = r_stats["auroc"]
                    u_wins = fmean(_tie_win(r["diff"]) for r in valid_d if r["z"])
                    l_wins = fmean(_tie_win(-r["diff"]) for r in valid_d if not r["z"])
                    ba0 = 0.5 * (u_wins + l_wins)

                    def _disc_auroc(sample: list[Record]) -> float | None:
                        zs = [r["z"] for r in sample]
                        if not any(zs) or all(zs):
                            return None
                        st, _ = ranking_metrics([r["diff"] for r in sample], zs)
                        return st["auroc"]

                    ci_lo, ci_hi, p_boot, _ = stratified_bootstrap_ci(
                        valid_d,
                        _disc_auroc,
                        n_boot=n_boot,
                        seed=seed + 30,
                        null_value=0.5,
                    )

                    # Within-standard stratified permutation test controlling for item/topic difficulty
                    by_std: dict[str, list[Record]] = defaultdict(list)
                    for r in valid_d:
                        by_std[str(r["standard"])].append(r)
                    exchangeable = [
                        grp
                        for grp in by_std.values()
                        if any(r["z"] for r in grp) and not all(r["z"] for r in grp)
                    ]
                    n_perm_strata = len(exchangeable)
                    if exchangeable and auroc is not None and n_perm > 0:
                        rng = np.random.default_rng(seed + 40)
                        fixed_rows = [
                            r
                            for grp in by_std.values()
                            if not (any(x["z"] for x in grp) and not all(x["z"] for x in grp))
                            for r in grp
                        ]
                        obs_dev = abs(auroc - 0.5)
                        ge_count = 0
                        for _ in range(n_perm):
                            perm_diffs = [r["diff"] for r in fixed_rows]
                            perm_zs = [r["z"] for r in fixed_rows]
                            for grp in exchangeable:
                                zs_g = [r["z"] for r in grp]
                                rng.shuffle(zs_g)
                                for r_g, z_new in zip(grp, zs_g, strict=True):
                                    perm_diffs.append(r_g["diff"])
                                    perm_zs.append(z_new)
                            st_p, _ = ranking_metrics(perm_diffs, perm_zs)
                            if st_p["auroc"] is not None and abs(st_p["auroc"] - 0.5) >= obs_dev - 1e-12:
                                ge_count += 1
                        p_perm = (ge_count + 1) / (n_perm + 1)

                discordant_rows.append(
                    {
                        "size": size,
                        "scope": scope,
                        "method": method,
                        "n_total_paired": len(sub),
                        "n_both_parsed": len(both_parsed),
                        "n_both_right": len(both_right),
                        "n_both_wrong": len(both_wrong),
                        "n_only_U": len(only_u),
                        "n_only_L": len(only_l),
                        "n_valid_disc": len(valid_d),
                        "n_valid_U": n_u,
                        "n_valid_L": n_l,
                        "tie_rate": (
                            fmean(abs(r["diff"]) <= 1e-12 for r in valid_d) if valid_d else None
                        ),
                        "auroc": auroc,
                        "auroc_ci_low": ci_lo,
                        "auroc_ci_high": ci_hi,
                        "auroc_boot_p": p_boot,
                        "ba0": ba0,
                        "always_U_acc": n_u / len(valid_d) if valid_d else None,
                        "always_L_acc": n_l / len(valid_d) if valid_d else None,
                        "within_std_perm_strata": n_perm_strata,
                        "within_std_perm_p": p_perm,
                    }
                )

    q_iv = bh_fdr([r["beta_iv_p"] for r in iv_rows])
    for r, q in zip(iv_rows, q_iv, strict=True):
        r["beta_iv_q"] = q
    q_disc = bh_fdr([r["auroc_boot_p"] for r in discordant_rows])
    for r, q in zip(discordant_rows, q_disc, strict=True):
        r["auroc_boot_q"] = q

    return {
        "exp2_split_iv": iv_rows,
        "exp2_split_bins": bin_rows,
        "exp2_discordant": discordant_rows,
    }


def _cand_score(slot_obj: Record | None, score_kind: str) -> float | None:
    if slot_obj is None:
        return None
    if score_kind == "p_true_logodds":
        val = slot_obj.get("tf", {}).get("log_odds")
    elif score_kind == "p_true":
        val = slot_obj.get("tf", {}).get("p_true")
    elif score_kind == "ft_logodds":
        ft = slot_obj.get("ft")
        val = ft.get("log_odds") if ft else None
    elif score_kind == "yn_logodds":
        yn = slot_obj.get("yn")
        val = yn.get("log_odds") if yn else None
    elif score_kind == "prefill_pct":
        val = slot_obj.get("prefill_pct")
    elif score_kind == "cand_logprob_mean":
        val = slot_obj.get("cand_logprob_mean")
    elif score_kind == "cand_logprob_sum":
        val = slot_obj.get("cand_logprob_sum")
    else:
        raise ValueError(f"Unknown candidate score kind: {score_kind}")
    if val is None or not math.isfinite(float(val)):
        return None
    return float(val)


def _summarize_pairwise_verify(
    pairs: Rows,
    *,
    meta: Record,
    n_boot: int,
    seed: int,
) -> Record:
    """Summarize paired verification contrast (pos - neg) with bootstrap CI on win_rate and mean_diff."""
    n = len(pairs)
    if n == 0:
        return {
            **meta,
            "n": 0,
            "mean_pos": None,
            "mean_neg": None,
            "mean_diff": None,
            "diff_ci_low": None,
            "diff_ci_high": None,
            "diff_p": None,
            "win_rate": None,
            "win_ci_low": None,
            "win_ci_high": None,
            "win_p": None,
        }
    diffs = [r["pos"] - r["neg"] for r in pairs]
    wins = [_tie_win(d) for d in diffs]
    lo_d, hi_d, p_d, _ = stratified_bootstrap_ci(
        pairs,
        lambda s: fmean(x["pos"] - x["neg"] for x in s) if s else None,
        n_boot=n_boot,
        seed=seed,
        null_value=0.0,
    )
    lo_w, hi_w, p_w, _ = stratified_bootstrap_ci(
        pairs,
        lambda s: fmean(_tie_win(x["pos"] - x["neg"]) for x in s) if s else None,
        n_boot=n_boot,
        seed=seed + 1,
        null_value=0.5,
    )
    return {
        **meta,
        "n": n,
        "mean_pos": fmean(r["pos"] for r in pairs),
        "mean_neg": fmean(r["neg"] for r in pairs),
        "mean_diff": fmean(diffs),
        "diff_ci_low": lo_d,
        "diff_ci_high": hi_d,
        "diff_p": p_d,
        "win_rate": fmean(wins),
        "win_ci_low": lo_w,
        "win_ci_high": hi_w,
        "win_p": p_w,
    }


def exp3_generation_vs_verification(
    gen_rows: Rows, cross_rows: Rows, *, n_boot: int = 1000, seed: int = 42
) -> dict[str, Rows]:
    """Experiment 3: Strictly separated 4-candidate anonymous cross-verification & 2x2 decomposition."""
    gen_idx = {(r["model_id"], r["question_id"]): r for r in gen_rows}
    # Pair models by (size, family, question_id)
    gen_by_sfq = {(r["size"], r["family"], r["question_id"]): r for r in gen_rows}

    verify_rows: Rows = []
    decomp_rows: Rows = []
    swap_rows: Rows = []

    score_kinds = (
        "p_true_logodds",
        "p_true",
        "ft_logodds",
        "prefill_pct",
        "cand_logprob_mean",
    )

    by_rater: dict[tuple[str, str, str], Rows] = defaultdict(list)
    for r in cross_rows:
        by_rater[(r["rater_size"], r["rater_family"], r["rater_model_id"])].append(r)

    for (size, family, rater_id), r_rows in sorted(by_rater.items()):
        own_slot = _slot_for_family(family)
        other_map = {
            "littlelearner": "unfiltered",
            "unfiltered": "littlelearner",
            "base": "instruct",
            "instruct": "base",
        }
        other_family = other_map.get(family)
        other_slot = _slot_for_family(other_family) if other_family is not None else None

        for scope in ("all", "k5", "beyond", "near_6_7", "eq_8"):
            sub = [r for r in r_rows if scope in scopes_for_row(r)]
            if not sub:
                continue

            for sk in score_kinds:
                # 3A. Gold vs Neg (all / wrong_gen / stable_wrong / right_gen)
                for cond_name in ("all_items", "wrong_gen", "stable_wrong", "right_gen"):
                    pairs_gn: Rows = []
                    for r in sub:
                        g_row = gen_idx.get((rater_id, r["question_id"]))
                        if g_row is None:
                            continue
                        is_right = bool(g_row["correct"])
                        agr = g_row["scores"].get("agreement")
                        is_sw = (not is_right) and (agr is not None) and (abs(agr - 1.0) <= 1e-9)
                        if cond_name == "wrong_gen" and is_right:
                            continue
                        if cond_name == "stable_wrong" and not is_sw:
                            continue
                        if cond_name == "right_gen" and not is_right:
                            continue
                        s_g = _cand_score(r["evals"].get("gold"), sk)
                        s_n = _cand_score(r["evals"].get("neg"), sk)
                        if s_g is not None and s_n is not None:
                            pairs_gn.append({"standard": r["standard"], "pos": s_g, "neg": s_n})
                    if pairs_gn or cond_name in ("all_items", "wrong_gen", "stable_wrong"):
                        verify_rows.append(
                            _summarize_pairwise_verify(
                                pairs_gn,
                                meta={
                                    "size": size,
                                    "rater_family": family,
                                    "scope": scope,
                                    "comparison": "gold_vs_neg",
                                    "condition": cond_name,
                                    "score_kind": sk,
                                },
                                n_boot=n_boot,
                                seed=seed + 50,
                            )
                        )

                # 3B. Gold vs Own Wrong Answer (all wrong parsed / stable wrong / style-matched wrong)
                for cond_name in ("wrong_parsed", "stable_wrong", "wrong_style_matched"):
                    pairs_go: Rows = []
                    for r in sub:
                        g_row = gen_idx.get((rater_id, r["question_id"]))
                        if g_row is None or g_row["correct"] or not g_row["format_ok"]:
                            continue
                        own_ev = r["evals"].get(own_slot)
                        if own_ev is None or own_ev.get("is_correct"):
                            continue
                        agr = g_row["scores"].get("agreement")
                        is_sw = agr is not None and abs(agr - 1.0) <= 1e-9
                        if cond_name == "stable_wrong" and not is_sw:
                            continue
                        if cond_name == "wrong_style_matched" and not own_ev.get("style_matches_gold"):
                            continue
                        s_g = _cand_score(r["evals"].get("gold"), sk)
                        s_o = _cand_score(own_ev, sk)
                        if s_g is not None and s_o is not None:
                            pairs_go.append({"standard": r["standard"], "pos": s_g, "neg": s_o})
                    if pairs_go or cond_name == "wrong_parsed":
                        verify_rows.append(
                            _summarize_pairwise_verify(
                                pairs_go,
                                meta={
                                    "size": size,
                                    "rater_family": family,
                                    "scope": scope,
                                    "comparison": "gold_vs_own_wrong",
                                    "condition": cond_name,
                                    "score_kind": sk,
                                },
                                n_boot=n_boot,
                                seed=seed + 55,
                            )
                        )

                # 3C. Natural Discordant Cross-Verification & 3D. Self-Preference Bias
                if other_family is not None and other_slot is not None:
                    for cond_name in (
                        "all_discordant",
                        "rater_wrong_other_right",
                        "rater_right_other_wrong",
                    ):
                        pairs_nat: Rows = []
                        for r in sub:
                            g_own = gen_by_sfq.get((size, family, r["question_id"]))
                            g_oth = gen_by_sfq.get((size, other_family, r["question_id"]))
                            if g_own is None or g_oth is None:
                                continue
                            if not (g_own["format_ok"] and g_oth["format_ok"]):
                                continue
                            if bool(g_own["correct"]) == bool(g_oth["correct"]):
                                continue
                            if cond_name == "rater_wrong_other_right" and g_own["correct"]:
                                continue
                            if cond_name == "rater_right_other_wrong" and not g_own["correct"]:
                                continue
                            pos_slot = own_slot if g_own["correct"] else other_slot
                            neg_slot = other_slot if g_own["correct"] else own_slot
                            s_p = _cand_score(r["evals"].get(pos_slot), sk)
                            s_n = _cand_score(r["evals"].get(neg_slot), sk)
                            if s_p is not None and s_n is not None:
                                pairs_nat.append({"standard": r["standard"], "pos": s_p, "neg": s_n})
                        if pairs_nat or cond_name == "rater_wrong_other_right":
                            verify_rows.append(
                                _summarize_pairwise_verify(
                                    pairs_nat,
                                    meta={
                                        "size": size,
                                        "rater_family": family,
                                        "scope": scope,
                                        "comparison": "natural_discordant_right_vs_wrong",
                                        "condition": cond_name,
                                        "score_kind": sk,
                                    },
                                    n_boot=n_boot,
                                    seed=seed + 60,
                                )
                            )

                    # 3D. Self-Preference Bias: both wrong AND distinct answers -> own vs other
                    pairs_self: Rows = []
                    for r in sub:
                        g_own = gen_by_sfq.get((size, family, r["question_id"]))
                        g_oth = gen_by_sfq.get((size, other_family, r["question_id"]))
                        if g_own is None or g_oth is None:
                            continue
                        if not (g_own["format_ok"] and g_oth["format_ok"]):
                            continue
                        if g_own["correct"] or g_oth["correct"]:
                            continue
                        if g_own["answer"] == g_oth["answer"]:
                            continue
                        s_own = _cand_score(r["evals"].get(own_slot), sk)
                        s_oth = _cand_score(r["evals"].get(other_slot), sk)
                        if s_own is not None and s_oth is not None:
                            pairs_self.append({"standard": r["standard"], "pos": s_own, "neg": s_oth})
                    if pairs_self:
                        verify_rows.append(
                            _summarize_pairwise_verify(
                                pairs_self,
                                meta={
                                    "size": size,
                                    "rater_family": family,
                                    "scope": scope,
                                    "comparison": "self_preference_both_wrong_distinct",
                                    "condition": "own_vs_other",
                                    "score_kind": sk,
                                },
                                n_boot=n_boot,
                                seed=seed + 65,
                            )
                        )

        # 3F. Label-swap invariance (TF vs FT on gold - neg margin)
        tf_margins: list[float] = []
        ft_margins: list[float] = []
        for r in r_rows:
            tg = _cand_score(r["evals"].get("gold"), "p_true_logodds")
            tn = _cand_score(r["evals"].get("neg"), "p_true_logodds")
            fg = _cand_score(r["evals"].get("gold"), "ft_logodds")
            fn = _cand_score(r["evals"].get("neg"), "ft_logodds")
            if None not in (tg, tn, fg, fn):
                assert tg is not None and tn is not None and fg is not None and fn is not None
                tf_margins.append(tg - tn)
                ft_margins.append(fg - fn)
        if tf_margins:
            sign_agree = fmean(
                (a > 0 and b > 0) or (a < 0 and b < 0) or (a == 0 and b == 0)
                for a, b in zip(tf_margins, ft_margins, strict=True)
            )
            swap_rows.append(
                {
                    "size": size,
                    "rater_family": family,
                    "n": len(tf_margins),
                    "tf_win_rate": fmean(_tie_win(m) for m in tf_margins),
                    "ft_win_rate": fmean(_tie_win(m) for m in ft_margins),
                    "margin_spearman_rho": spearman_rho(tf_margins, ft_margins),
                    "margin_pearson_r": pearson_r(tf_margins, ft_margins),
                    "sign_agreement": sign_agree,
                }
            )

    # 3E. 2x2 Candidate vs Rater Decomposition on paired sizes
    cross_by_sfq = {(r["rater_size"], r["rater_family"], r["question_id"]): r for r in cross_rows}
    sizes = sorted({r["rater_size"] for r in cross_rows})
    for size in sizes:
        size_fams = {r["rater_family"] for r in cross_rows if r["rater_size"] == size}
        pair_fams = _resolve_family_pair(size_fams)
        if pair_fams is None:
            continue
        fam_l, fam_u = pair_fams
        slot_l, slot_u = _slot_for_family(fam_l), _slot_for_family(fam_u)
        qids = sorted({r["question_id"] for r in cross_rows if r["rater_size"] == size})
        for scope in ("all", "k5", "beyond"):
            for sk in ("p_true_logodds", "p_true", "prefill_pct"):
                for subgroup in ("all_parsed", "only_U_right", "only_L_right"):
                    d_vals: list[float] = []
                    cand_vals: list[float] = []
                    rater_vals: list[float] = []
                    for qid in qids:
                        c_l = cross_by_sfq.get((size, fam_l, qid))
                        c_u = cross_by_sfq.get((size, fam_u, qid))
                        g_l = gen_by_sfq.get((size, fam_l, qid))
                        g_u = gen_by_sfq.get((size, fam_u, qid))
                        if None in (c_l, c_u, g_l, g_u):
                            continue
                        assert c_l and c_u and g_l and g_u
                        if scope not in scopes_for_row(c_l):
                            continue
                        if not (g_l["format_ok"] and g_u["format_ok"]):
                            continue
                        if subgroup == "only_U_right" and not (g_u["correct"] and not g_l["correct"]):
                            continue
                        if subgroup == "only_L_right" and not (g_l["correct"] and not g_u["correct"]):
                            continue
                        c_ll = _cand_score(c_l["evals"].get(slot_l), sk)
                        c_lu = _cand_score(c_l["evals"].get(slot_u), sk)
                        c_ul = _cand_score(c_u["evals"].get(slot_l), sk)
                        c_uu = _cand_score(c_u["evals"].get(slot_u), sk)
                        if None in (c_ll, c_lu, c_ul, c_uu):
                            continue
                        assert (
                            c_ll is not None
                            and c_lu is not None
                            and c_ul is not None
                            and c_uu is not None
                        )
                        d_vals.append(c_uu - c_ll)
                        cand_vals.append(0.5 * ((c_uu - c_ul) + (c_lu - c_ll)))
                        rater_vals.append(0.5 * ((c_uu - c_lu) + (c_ul - c_ll)))
                    if d_vals:
                        decomp_rows.append(
                            {
                                "size": size,
                                "scope": scope,
                                "score_kind": sk,
                                "subgroup": subgroup,
                                "n": len(d_vals),
                                "mean_D_self_diff": fmean(d_vals),
                                "mean_candidate_diff": fmean(cand_vals),
                                "mean_rater_diff": fmean(rater_vals),
                            }
                        )

    q_win = bh_fdr([r["win_p"] for r in verify_rows])
    for r, q in zip(verify_rows, q_win, strict=True):
        r["win_q"] = q

    return {
        "exp3_verification": verify_rows,
        "exp3_decomposition": decomp_rows,
        "exp3_label_swap": swap_rows,
    }


def exp4_consistency_vs_correctness(
    gen_rows: Rows, *, n_boot: int = 1000, seed: int = 42
) -> dict[str, Rows]:
    """Experiment 4: 4-quadrant breakdown, matched-agreement contrast, and budget sensitivity."""
    quad_rows: Rows = []
    matched_rows: Rows = []
    budget_rows: Rows = []

    by_model: dict[tuple[str, str, str], Rows] = defaultdict(list)
    for r in gen_rows:
        by_model[(r["size"], r["family"], r["model_id"])].append(r)

    for (size, family, model_id), m_rows in sorted(by_model.items()):
        # 4A. 4-Quadrant breakdown (strict S == 1.0 and high S >= 0.75)
        for scope in ("all", "k5", "beyond", "near_6_7", "eq_8"):
            sub = [r for r in m_rows if scope in scopes_for_row(r) and r["format_ok"]]
            if not sub:
                continue
            for thresh_name, thresh in (("exact_1.0", 1.0 - 1e-9), ("ge_0.75", 0.75 - 1e-9)):
                sc_r = [r for r in sub if r["correct"] and (r["scores"]["agreement"] or 0.0) >= thresh]
                sw_r = [
                    r for r in sub if (not r["correct"]) and (r["scores"]["agreement"] or 0.0) >= thresh
                ]
                uc_r = [r for r in sub if r["correct"] and (r["scores"]["agreement"] or 0.0) < thresh]
                uw_r = [
                    r for r in sub if (not r["correct"]) and (r["scores"]["agreement"] or 0.0) < thresh
                ]
                n = len(sub)
                quad_rows.append(
                    {
                        "size": size,
                        "family": family,
                        "scope": scope,
                        "stability_threshold": thresh_name,
                        "n_parsed": n,
                        "n_stable_correct": len(sc_r),
                        "n_stable_wrong": len(sw_r),
                        "n_unstable_correct": len(uc_r),
                        "n_unstable_wrong": len(uw_r),
                        "stable_wrong_rate": len(sw_r) / n,
                        "stable_wrong_share_of_stable": (
                            len(sw_r) / (len(sc_r) + len(sw_r)) if (sc_r or sw_r) else None
                        ),
                        "mean_ptlo_stable_correct": (
                            fmean(r["scores"]["p_true_logodds"] for r in sc_r) if sc_r else None
                        ),
                        "mean_ptlo_stable_wrong": (
                            fmean(r["scores"]["p_true_logodds"] for r in sw_r) if sw_r else None
                        ),
                        "mean_anslp_stable_correct": (
                            fmean(
                                x for r in sc_r if (x := r["scores"].get("ans_avg_logprob")) is not None
                            )
                            if any(r["scores"].get("ans_avg_logprob") is not None for r in sc_r)
                            else None
                        ),
                        "mean_anslp_stable_wrong": (
                            fmean(
                                x for r in sw_r if (x := r["scores"].get("ans_avg_logprob")) is not None
                            )
                            if any(r["scores"].get("ans_avg_logprob") is not None for r in sw_r)
                            else None
                        ),
                    }
                )

            # 4B. Matched-Agreement Contrast at S == 1.0 (Zero Answer Entropy!)
            stable = [
                r
                for r in sub
                if r["scores"].get("agreement") is not None
                and abs(float(r["scores"]["agreement"]) - 1.0) <= 1e-9
            ]
            for method in (
                "p_true_logodds",
                "p_true",
                "retro_prefill_pct",
                "ans_avg_logprob",
                "full_avg_logprob",
                "ans_token_entropy",
                "full_token_entropy",
                "verbal_0shot_strict",
            ):
                right_s = [
                    {"standard": r["standard"], "val": v, "correct": True}
                    for r in stable
                    if r["correct"] and (v := oriented_signal(r, method)) is not None
                ]
                wrong_s = [
                    {"standard": r["standard"], "val": v, "correct": False}
                    for r in stable
                    if (not r["correct"]) and (v := oriented_signal(r, method)) is not None
                ]
                if not right_s or not wrong_s:
                    continue
                pooled = right_s + wrong_s
                diff_obs = fmean(x["val"] for x in right_s) - fmean(x["val"] for x in wrong_s)
                r_st, _ = ranking_metrics([x["val"] for x in pooled], [x["correct"] for x in pooled])

                def _diff_fn(sample: list[Record]) -> float | None:
                    a = [x["val"] for x in sample if x["correct"]]
                    b = [x["val"] for x in sample if not x["correct"]]
                    return (fmean(a) - fmean(b)) if (a and b) else None

                lo, hi, p_val, _ = stratified_bootstrap_ci(
                    pooled, _diff_fn, n_boot=n_boot, seed=seed + 70
                )
                matched_rows.append(
                    {
                        "size": size,
                        "family": family,
                        "scope": scope,
                        "agreement_stratum": "S=1.0",
                        "method": method,
                        "n_correct": len(right_s),
                        "n_wrong": len(wrong_s),
                        "mean_correct": fmean(x["val"] for x in right_s),
                        "mean_wrong": fmean(x["val"] for x in wrong_s),
                        "diff_right_minus_wrong": diff_obs,
                        "ci_low": lo,
                        "ci_high": hi,
                        "p_val": p_val,
                        "auroc_within_S1": r_st["auroc"],
                    }
                )

        # 4C. Budget Sensitivity (nested prefixes K = 4, 8, 16 up to actual sample_count)
        max_k = min(int(r["sample_count"]) for r in m_rows)
        budgets = [k for k in (4, 8, 16) if k <= max_k]
        if max_k not in budgets:
            budgets.append(max_k)
        for k in sorted(set(budgets)):
            for scope in ("all", "k5", "beyond"):
                sub = [r for r in m_rows if scope in scopes_for_row(r) and r["format_ok"]]
                if not sub:
                    continue
                agrs: list[float] = []
                ents: list[float] = []
                ys: list[bool] = []
                ys_ent: list[bool] = []
                sw_cnt = 0
                for r in sub:
                    prefix = r["samples_normalized"][:k]
                    counts = Counter(x for x in prefix if x is not None)
                    valid = sum(counts.values())
                    agr_k = counts[r["answer"]] / k
                    agrs.append(agr_k)
                    ys.append(bool(r["correct"]))
                    if (not r["correct"]) and abs(agr_k - 1.0) <= 1e-9:
                        sw_cnt += 1
                    if valid > 0:
                        ents.append(entropy([n / valid for n in counts.values()]))
                        ys_ent.append(bool(r["correct"]))
                r_agr, _ = ranking_metrics(agrs, ys)
                r_ent, _ = ranking_metrics(ents, ys_ent, lower_better=True) if ents else ({}, [])
                budget_rows.append(
                    {
                        "size": size,
                        "family": family,
                        "model_id": model_id,
                        "scope": scope,
                        "K": k,
                        "n_parsed": len(sub),
                        "agreement_auroc": r_agr.get("auroc"),
                        "agreement_aurc": r_agr.get("aurc"),
                        "answer_entropy_auroc": r_ent.get("auroc"),
                        "stable_wrong_rate": sw_cnt / len(sub),
                    }
                )

    q_m = bh_fdr([r["p_val"] for r in matched_rows])
    for r, q in zip(matched_rows, q_m, strict=True):
        r["q_val"] = q

    return {
        "exp4_quadrants": quad_rows,
        "exp4_matched_s1": matched_rows,
        "exp4_budget": budget_rows,
    }


def analyze_all_audit(
    gen_rows: Rows,
    cross_rows: Rows,
    *,
    n_boot: int = 1000,
    n_perm: int = 1000,
    seed: int = 42,
) -> dict[str, Rows]:
    """Run all statistical tables for Experiments 1-4 from raw JSONL records."""
    tables: dict[str, Rows] = {}
    tables.update(exp1_competence_and_did(gen_rows, n_boot=n_boot, seed=seed))
    tables.update(exp2_individuated_metacognition(gen_rows, n_boot=n_boot, n_perm=n_perm, seed=seed))
    if cross_rows:
        tables.update(exp3_generation_vs_verification(gen_rows, cross_rows, n_boot=n_boot, seed=seed))
    tables.update(exp4_consistency_vs_correctness(gen_rows, n_boot=n_boot, seed=seed))
    return tables
