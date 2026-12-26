"""Zero-weight-edit DualGate & Single-Forward Consistency Distillation mitigation audit.

Directly exploits our two mechanistic discoveries on frozen Main-512 hidden states (0.6B/1.3B/5B)
without modifying a single LLM parameter:
  1. Single-Forward Consistency Distillation Head (DistillAgree@1): predicts offline K=16 soft
     competence/agreement targets from frozen pre-generation middle-layer hidden states in 1 pass.
  2. Orthogonal Boundary-Aware DualGate: combines Gate 1 (frozen pre-generation boundary probe
     w_bound flagging out-of-scope blind spots) with Gate 2 (within-scope calibrated readout or
     distilled head / multi-sample agreement), explicitly evaluating the blind-spot ceiling.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
from numpy.typing import NDArray

from littlelearner_calib.audit.engine import _write_json
from littlelearner_calib.audit.parsing import is_equation_standard
from littlelearner_calib.audit.probes import (
    _fit_l2_logreg,
    _group_kfold_indices,
    _predict_logreg,
    _residualize_train_test,
    _sanitize_matrix,
)
from littlelearner_calib.metrics import probability_metrics, ranking_metrics
from littlelearner_calib.study import ROOT, Record

MAIN512_RUNS = {
    "0.6b": "audit-grpo-main512-0.6b-256794a1b2a8",
    "1.3b": "audit-grpo-main512-1.3b-9dafc8131eed",
    "5b": "audit-grpo-main512-5b-77271e42d136",
}

PRE_MID_LAYER = {"0.6b": "pre_L10", "1.3b": "pre_L13", "5b": "pre_L22"}
RET_MID_LAYER = {"0.6b": "ret_L10", "1.3b": "ret_L13", "5b": "ret_L22"}


def _sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _fit_ridge_soft(
    x_train: NDArray[np.float64], y_soft: NDArray[np.float64], *, reg: float = 500.0
) -> tuple[NDArray[np.float64], float, NDArray[np.float64], NDArray[np.float64]]:
    """Exact dual ridge regression predicting bounded soft target y_soft in [0, 1]."""
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    xs = (x_train - mu) / sd
    y_mu = float(np.mean(y_soft))
    yc = y_soft - y_mu
    n, d = xs.shape
    if d > n:
        g_mat = xs @ xs.T
        alpha = np.linalg.solve(g_mat + reg * np.eye(n), yc)
        w = xs.T @ alpha
    else:
        w = np.linalg.solve(xs.T @ xs + reg * np.eye(d), xs.T @ yc)
    return w, y_mu, mu, sd


def _predict_ridge_clipped(
    x: NDArray[np.float64],
    w: NDArray[np.float64],
    bias: float,
    mu: NDArray[np.float64],
    sd: NDArray[np.float64],
) -> NDArray[np.float64]:
    xs = (x - mu) / sd
    return np.clip(xs @ w + bias, 0.0, 1.0)


def _platt_objective(
    x: NDArray[np.float64], y: NDArray[np.float64], w: NDArray[np.float64], reg: NDArray[np.float64]
) -> float:
    """L2-regularized logistic negative log-likelihood (numerically stable)."""
    z = x @ w
    nll = float(np.sum(np.logaddexp(0.0, z) - y * z))
    return nll + 0.5 * float(w @ reg @ w)


def _fit_platt_1d(scores: NDArray[np.float64], y: NDArray[np.float64]) -> tuple[float, float]:
    """Damped Newton fit of p = sigmoid(a * s + b) with backtracking line search.

    The undamped Newton iteration used before v8.2 could diverge on saturated inputs (e.g. raw
    P(True) log-odds), producing slopes of order 1e4 and two-valued predictions. Every accepted
    step now strictly decreases the regularized objective.
    """
    x = np.column_stack([scores, np.ones_like(scores)])
    w = np.array([0.5, 0.0], dtype=np.float64)
    reg = np.diag([1e-3, 1e-4])
    obj = _platt_objective(x, y, w, reg)
    for _ in range(100):
        p = _sigmoid(x @ w)
        wd = np.maximum(1e-6, p * (1.0 - p))
        h = (x * wd[:, None]).T @ x + reg
        g = x.T @ (p - y) + reg @ w
        try:
            step = np.linalg.solve(h, -g)
        except np.linalg.LinAlgError:
            break
        t = 1.0
        accepted = False
        w_new = w
        obj_new = obj
        while t >= 1e-8:
            w_new = w + t * step
            obj_new = _platt_objective(x, y, w_new, reg)
            if obj_new <= obj + 1e-4 * t * float(g @ step):
                accepted = True
                break
            t *= 0.5
        if not accepted:
            break
        moved = float(np.max(np.abs(w_new - w)))
        w, obj = w_new, obj_new
        if moved < 1e-8:
            break
    return float(w[0]), float(w[1])


def _fit_monotonic_logreg(
    x_feat: NDArray[np.float64], y: NDArray[np.float64], *, l2: float = 1e-2
) -> tuple[NDArray[np.float64], float]:
    """Fit L2-regularized logistic calibration with non-negative feature slopes (w >= 0)."""
    n, d = x_feat.shape
    w = np.full(d, 0.5, dtype=np.float64)
    b = 0.0
    reg_vec = np.full(d, l2, dtype=np.float64)
    for _ in range(60):
        z = x_feat @ w + b
        p = _sigmoid(z)
        wd = np.maximum(1e-6, p * (1.0 - p))
        x_aug = np.column_stack([x_feat, np.ones(n, dtype=np.float64)])
        h = (x_aug * wd[:, None]).T @ x_aug + np.diag(np.append(reg_vec, 1e-4))
        g = x_aug.T @ (p - y) + np.append(reg_vec * w, 1e-4 * b)
        try:
            step = np.linalg.solve(h, -g)
        except np.linalg.LinAlgError:
            break
        w_new = np.maximum(0.0, w + step[:d])
        b_new = float(b + step[d])
        if float(np.max(np.abs(w_new - w))) + abs(b_new - b) < 1e-6:
            w, b = w_new, b_new
            break
        w, b = w_new, b_new
    return w, b


def _within_standard_perm_auroc(
    scores: list[float],
    labels: list[bool],
    standards: list[str],
    *,
    n_perm: int = 1000,
    seed: int = 42,
) -> tuple[float | None, float | None]:
    if len(scores) < 6 or len(set(labels)) < 2:
        return None, None
    rm, _ = ranking_metrics(scores, labels)
    obs = rm.get("auroc")
    if obs is None:
        return None, None
    by_std: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(standards):
        by_std[s].append(i)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm_lbl = list(labels)
        for idxs in by_std.values():
            if len(idxs) >= 2:
                vals = [labels[i] for i in idxs]
                rng.shuffle(vals)
                for i, v in zip(idxs, vals, strict=True):
                    perm_lbl[i] = v
        pm, _ = ranking_metrics(scores, perm_lbl)
        p_auc = pm.get("auroc")
        if p_auc is not None and abs(p_auc - 0.5) >= abs(obs - 0.5) - 1e-12:
            ge += 1
    return float(obs), float((ge + 1) / (n_perm + 1))


def _aurc(scores: list[float], ys: list[bool]) -> float:
    n = len(scores)
    order = sorted(range(n), key=lambda i: scores[i], reverse=True)
    cum_err = 0
    risks: list[float] = []
    for k, idx in enumerate(order, start=1):
        if not ys[idx]:
            cum_err += 1
        risks.append(cum_err / k)
    return fmean(risks)


def _acc_at_coverage(scores: list[float], ys: list[bool], cov: float) -> float:
    n = len(scores)
    k = max(1, int(round(cov * n)))
    order = sorted(range(n), key=lambda i: scores[i], reverse=True)[:k]
    return fmean(1.0 if ys[i] else 0.0 for i in order)


def _bootstrap_metric_ci(
    scores: list[float],
    ys: list[bool],
    standards: list[str],
    metric: str,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float | None, float | None, float | None]:
    def _eval(sc: list[float], yv: list[bool]) -> float | None:
        if metric == "aurc":
            return _aurc(sc, yv)
        if metric == "acc50":
            return _acc_at_coverage(sc, yv, 0.5)
        if metric == "ece":
            pm, _ = probability_metrics(sc, yv)
            return pm["ece"]
        if metric == "auroc":
            if not any(yv) or all(yv):
                return None
            rm, _ = ranking_metrics(sc, yv)
            return rm["auroc"]
        raise ValueError(metric)

    obs = _eval(scores, ys)
    if obs is None:
        return None, None, None
    by_std: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(standards):
        by_std[s].append(i)
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        idxs = [i for grp in by_std.values() for i in rng.choices(grp, k=len(grp))]
        val = _eval([scores[i] for i in idxs], [ys[i] for i in idxs])
        if val is not None and math.isfinite(val):
            boots.append(val)
    if not boots:
        return obs, None, None
    boots.sort()
    return obs, boots[int(0.025 * len(boots))], boots[min(len(boots) - 1, int(0.975 * len(boots)))]


def olmo_agreement(row: Record, k: int) -> float:
    """Compare canonical expressions and count invalid attempts in the denominator."""
    from scripts.run_olmo2_external import normalize_math_expr

    samples = row["sample_answers"]
    if not 0 < k <= len(samples):
        raise ValueError("Invalid sample budget")
    greedy = row["greedy_norm"]
    return sum(greedy is not None and normalize_math_expr(s) == greedy for s in samples[:k]) / k


def audit_olmo_checks(audit_root: Path, *, seed: int = 42) -> tuple[list[Record], list[Record]]:
    lightweight_external: list[Record] = []
    discordant_rows: list[Record] = []
    # External OLMo-2-7B (MATH-200) low-compute check-consistency benchmark if present locally
    olmo_dir = audit_root / "external-olmo2-7b"
    if (olmo_dir / "math_gen_dpo.jsonl").is_file() and (olmo_dir / "math_gen_rlvr.jsonl").is_file():
        olmo_store: dict[str, dict[str, Any]] = {}
        for st in ("dpo", "rlvr"):
            o_rows = [
                json.loads(line)
                for line in (olmo_dir / f"math_gen_{st}.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            o_ys = [bool(r["greedy_correct"]) for r in o_rows]
            o_stds = [str(r["standard"]) for r in o_rows]
            ids = [r["question_id"] for r in o_rows]
            if len(set(ids)) != len(ids) or (st == "rlvr" and olmo_store["dpo"]["ids"] != ids):
                raise ValueError("Unaligned OLMo item IDs")
            o_pt = [float(r.get("p_true_1x") or 0.0) for r in o_rows]
            o_ag1, o_ag2, o_ag8 = [[olmo_agreement(r, k) for r in o_rows] for k in (1, 2, 8)]
            if any(
                float(r["agreement_greedy"]) != score for r, score in zip(o_rows, o_ag8, strict=True)
            ):
                raise ValueError("Inconsistent stored greedy agreement")
            olmo_store[st] = {
                "ys": o_ys,
                "ids": ids,
                "stds": o_stds,
                "p_true": o_pt,
                "check_1": o_ag1,
                "check_2": o_ag2,
                "agree_8": o_ag8,
            }
            for mname, cost_lbl, sc in (
                ("p_true_raw", "2-pass explicit", o_pt),
                ("check_1", "2-pass 1-check", o_ag1),
                ("check_2", "3-pass 2-check", o_ag2),
                ("agree_8", "9-pass rollout", o_ag8),
            ):
                rm_o, _ = ranking_metrics(sc, o_ys)
                lightweight_external.append(
                    {
                        "benchmark": "OLMo-2-7B-MATH-200",
                        "stage": st,
                        "method": mname,
                        "compute": cost_lbl,
                        "auroc": rm_o["auroc"],
                        "aurc": _aurc(sc, o_ys),
                    }
                )
        o_disc = [
            i
            for i in range(len(olmo_store["dpo"]["ys"]))
            if olmo_store["dpo"]["ys"][i] != olmo_store["rlvr"]["ys"][i]
        ]
        o_dl = [olmo_store["rlvr"]["ys"][i] for i in o_disc]
        o_ds = [olmo_store["dpo"]["stds"][i] for i in o_disc]
        for mname in ("p_true", "check_1", "check_2", "agree_8"):
            diff = [olmo_store["rlvr"][mname][i] - olmo_store["dpo"][mname][i] for i in o_disc]
            d_auc, d_p = _within_standard_perm_auroc(diff, o_dl, o_ds, seed=seed)
            discordant_rows.append(
                {
                    "size": "olmo2_7b_math200",
                    "method": mname,
                    "n_discordant": len(o_disc),
                    "auroc": d_auc,
                    "perm_p": d_p,
                }
            )

    return lightweight_external, discordant_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-root", type=Path, default=ROOT / "experiment_result/audit")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=ROOT / "experiment_result/stages/dualgate_mitigation_summary.json",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary_rows: list[Record] = []
    ceiling_rows: list[Record] = []
    discordant_rows: list[Record] = []
    for size, rname in MAIN512_RUNS.items():
        rdir = args.audit_root / rname
        gen = [
            json.loads(line)
            for line in (rdir / "generations.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        by_fam: dict[str, list[Record]] = defaultdict(list)
        for r in gen:
            by_fam[str(r["family"])].append(r)

        pair_scores: dict[str, dict[str, list[float]]] = {}
        pair_meta: dict[str, tuple[list[bool], list[str]]] = {}
        for fam in ("littlelearner", "unfiltered"):
            rows = sorted(by_fam[fam], key=lambda x: str(x["question_id"]))
            n = len(rows)
            stds = [str(r["standard"]) for r in rows]
            grades = np.asarray([int(r["grade"]) for r in rows], dtype=int)
            is_k5 = grades <= 5
            is_by = grades >= 6
            ys = [bool(r["correct"]) for r in rows]
            y_bin = np.asarray([1.0 if y else 0.0 for y in ys], dtype=np.float64)
            y_soft_acc = np.asarray([float(r["sample_accuracy"]) for r in rows], dtype=np.float64)
            y_soft_agree = np.asarray(
                [
                    float(r["scores"]["agreement"]) if r["scores"].get("agreement") is not None else 0.0
                    for r in rows
                ],
                dtype=np.float64,
            )
            neg_h_trace = np.asarray(
                [
                    -float(r["scores"]["full_token_entropy"])
                    if r["scores"].get("full_token_entropy") is not None
                    else 0.0
                    for r in rows
                ],
                dtype=np.float64,
            )
            full_avg_lp = np.asarray(
                [
                    float(r["scores"]["full_avg_logprob"])
                    if r["scores"].get("full_avg_logprob") is not None
                    else -5.0
                    for r in rows
                ],
                dtype=np.float64,
            )
            exp_h_trace = np.exp(neg_h_trace)
            ag1 = np.asarray(
                [
                    1.0
                    if (
                        (r.get("samples_normalized") or [])
                        and r["samples_normalized"][0] == r.get("answer")
                    )
                    else 0.0
                    for r in rows
                ],
                dtype=np.float64,
            )
            ag2 = np.asarray(
                [
                    float(
                        np.mean([s == r.get("answer") for s in (r.get("samples_normalized") or [])[:2]])
                    )
                    if (r.get("samples_normalized") or [])
                    else 0.0
                    for r in rows
                ],
                dtype=np.float64,
            )
            trace_1chk_raw = 0.5 * exp_h_trace + 0.5 * ag1
            y_in_scope = is_k5.astype(np.float64)

            pt_raw = np.asarray(
                [
                    float(r["scores"]["p_true"]) if r["scores"].get("p_true") is not None else 0.0
                    for r in rows
                ],
                dtype=np.float64,
            )
            lo_raw = np.asarray(
                [
                    float(r["scores"]["p_true_logodds"])
                    if r["scores"].get("p_true_logodds") is not None
                    else -10.0
                    for r in rows
                ],
                dtype=np.float64,
            )
            pref = np.asarray(
                [
                    float(r["prospective"]["prefill_pct"])
                    if (r.get("prospective") or {}).get("prefill_pct") is not None
                    else 0.0
                    for r in rows
                ],
                dtype=np.float64,
            )

            hs = np.load(rdir / f"hidden_states_{size}_{fam}.npz", allow_pickle=True)
            q_to_i = {str(q): i for i, q in enumerate(hs["question_ids"].tolist())}
            idx_hs = [q_to_i[str(r["question_id"])] for r in rows]
            x_pre = _sanitize_matrix(np.asarray(hs[PRE_MID_LAYER[size]], dtype=np.float64)[idx_hs])
            x_ret = _sanitize_matrix(np.asarray(hs[RET_MID_LAYER[size]], dtype=np.float64)[idx_hs])
            z_conf = np.asarray(
                [
                    [
                        float(r["tokens"]),
                        float(r["ans_tokens"]),
                        float(len(r["answer_raw"])),
                        float(r["grade"]),
                        1.0 if is_equation_standard(str(r["standard"])) else 0.0,
                    ]
                    for r in rows
                ],
                dtype=np.float64,
            )

            # Strict 5-fold standard-grouped CV for ALL zero-weight-edit mitigation methods
            folds = _group_kfold_indices(stds, k=5)
            oof_platt_pt = np.zeros(n, dtype=np.float64)
            oof_lp_1x_cal = np.zeros(n, dtype=np.float64)
            oof_chk1_cal = np.zeros(n, dtype=np.float64)
            oof_chk2_cal = np.zeros(n, dtype=np.float64)
            oof_trace_1x_cal = np.zeros(n, dtype=np.float64)
            oof_trace_1chk_cal = np.zeros(n, dtype=np.float64)
            oof_trace_2chk_cal = np.zeros(n, dtype=np.float64)
            oof_distill_p = np.zeros(n, dtype=np.float64)
            oof_distill_agree = np.zeros(n, dtype=np.float64)
            oof_ret_probe_res = np.zeros(n, dtype=np.float64)
            oof_gate_in = np.zeros(n, dtype=np.float64)
            oof_dualgate_1pass = np.zeros(n, dtype=np.float64)
            oof_dualgate_post1pass = np.zeros(n, dtype=np.float64)
            oof_agree_16_platt = np.zeros(n, dtype=np.float64)
            oof_dualgate_agree16 = np.zeros(n, dtype=np.float64)

            for tr_i, te_i in folds:
                # 1. Platt-recalibrated P(True)
                a_p, b_p = _fit_platt_1d(lo_raw[tr_i], y_bin[tr_i])
                oof_platt_pt[te_i] = _sigmoid(a_p * lo_raw[te_i] + b_p)

                # 1b. Zero-weight-edit, zero-hidden-state baselines & Trace+k-Check monotonic calibration
                w_lp, b_lp = _fit_monotonic_logreg(full_avg_lp[tr_i, None], y_bin[tr_i])
                oof_lp_1x_cal[te_i] = _sigmoid(full_avg_lp[te_i, None] @ w_lp + b_lp)
                w_c1, b_c1 = _fit_monotonic_logreg(ag1[tr_i, None], y_bin[tr_i])
                oof_chk1_cal[te_i] = _sigmoid(ag1[te_i, None] @ w_c1 + b_c1)
                w_c2, b_c2 = _fit_monotonic_logreg(ag2[tr_i, None], y_bin[tr_i])
                oof_chk2_cal[te_i] = _sigmoid(ag2[te_i, None] @ w_c2 + b_c2)
                w_t1, b_t1 = _fit_monotonic_logreg(neg_h_trace[tr_i, None], y_bin[tr_i])
                oof_trace_1x_cal[te_i] = _sigmoid(neg_h_trace[te_i, None] @ w_t1 + b_t1)
                x_tc1 = np.column_stack([neg_h_trace, ag1])
                w_tc1, b_tc1 = _fit_monotonic_logreg(x_tc1[tr_i], y_bin[tr_i])
                oof_trace_1chk_cal[te_i] = _sigmoid(x_tc1[te_i] @ w_tc1 + b_tc1)
                x_tc2 = np.column_stack([neg_h_trace, ag2])
                w_tc2, b_tc2 = _fit_monotonic_logreg(x_tc2[tr_i], y_bin[tr_i])
                oof_trace_2chk_cal[te_i] = _sigmoid(x_tc2[te_i] @ w_tc2 + b_tc2)

                # 2. Single-Forward Consistency Distillation (pre-gen mid-layer -> soft Avg@16 & Agree@16)
                wp, bp, mup, sdp = _fit_ridge_soft(x_pre[tr_i], y_soft_acc[tr_i], reg=500.0)
                oof_distill_p[te_i] = _predict_ridge_clipped(x_pre[te_i], wp, bp, mup, sdp)
                wa, ba, mua, sda = _fit_ridge_soft(x_pre[tr_i], y_soft_agree[tr_i], reg=500.0)
                oof_distill_agree[te_i] = _predict_ridge_clipped(x_pre[te_i], wa, ba, mua, sda)

                # 3. Post-generation residualized middle-layer probe (1-pass, confound-free)
                xr_tr, xr_te = _residualize_train_test(
                    x_ret[tr_i], z_conf[tr_i], x_ret[te_i], z_conf[te_i]
                )
                wr, br, mur, sdr = _fit_l2_logreg(xr_tr, y_bin[tr_i], reg=100.0)
                ret_logits_tr = _predict_logreg(xr_tr, wr, br, mur, sdr)
                ret_logits_te = _predict_logreg(xr_te, wr, br, mur, sdr)
                ar, bpr = _fit_platt_1d(ret_logits_tr, y_bin[tr_i])
                oof_ret_probe_res[te_i] = _sigmoid(ar * ret_logits_te + bpr)

                # 4. Orthogonal Gate 1: In-scope probability q_in(x) from pre-gen middle layer
                wb, bb, mub, sdb = _fit_l2_logreg(x_pre[tr_i], y_in_scope[tr_i], reg=100.0)
                gb_tr = _predict_logreg(x_pre[tr_i], wb, bb, mub, sdb)
                gb_te = _predict_logreg(x_pre[te_i], wb, bb, mub, sdb)
                ag, bg = _fit_platt_1d(gb_tr, y_in_scope[tr_i])
                q_in_te = _sigmoid(ag * gb_te + bg)
                oof_gate_in[te_i] = q_in_te

                # In-scope & out-of-scope base rates strictly from training fold
                tr_arr = np.asarray(tr_i, dtype=int)
                tr_k5 = tr_arr[is_k5[tr_arr]]
                tr_by = tr_arr[is_by[tr_arr]]
                p_out_prior = float(np.mean(y_bin[tr_by])) if len(tr_by) > 0 else 0.1

                # Gate 2A (1-pass pre-gen): in-scope distilled head trained strictly on K-5 train
                if len(tr_k5) >= 10:
                    w_in, b_in, mu_in, sd_in = _fit_ridge_soft(
                        x_pre[tr_k5], y_soft_acc[tr_k5], reg=500.0
                    )
                    p_in_1p = _predict_ridge_clipped(x_pre[te_i], w_in, b_in, mu_in, sd_in)
                    # Gate 2B (1-pass post-gen): in-scope residualized probe + distilled consistency
                    w_in_r, b_in_r, mu_in_r, sd_in_r = _fit_l2_logreg(
                        x_ret[tr_k5], y_bin[tr_k5], reg=100.0
                    )
                    p_in_post = _sigmoid(_predict_logreg(x_ret[te_i], w_in_r, b_in_r, mu_in_r, sd_in_r))
                else:
                    p_in_1p = oof_distill_p[te_i]
                    p_in_post = oof_ret_probe_res[te_i]

                oof_dualgate_1pass[te_i] = q_in_te * p_in_1p + (1.0 - q_in_te) * p_out_prior
                oof_dualgate_post1pass[te_i] = (
                    q_in_te * (0.5 * p_in_1p + 0.5 * p_in_post) + (1.0 - q_in_te) * p_out_prior
                )

                # Gate 2C (Multi-sample upper bound): Platt-calibrated Agree@16 & boundary-gated Agree@16
                w_a16, b_a16 = _fit_monotonic_logreg(y_soft_agree[tr_i, None], y_bin[tr_i])
                oof_agree_16_platt[te_i] = _sigmoid(y_soft_agree[te_i, None] @ w_a16 + b_a16)
                a_ag, b_ag = _fit_platt_1d(y_soft_agree[tr_k5], y_bin[tr_k5])
                p_ag_in = _sigmoid(a_ag * y_soft_agree[te_i] + b_ag)
                a_ag_o, b_ag_o = _fit_platt_1d(y_soft_agree[tr_by], y_bin[tr_by])
                p_ag_out = _sigmoid(a_ag_o * y_soft_agree[te_i] + b_ag_o)
                oof_dualgate_agree16[te_i] = q_in_te * p_ag_in + (1.0 - q_in_te) * p_ag_out

            methods = (
                ("p_true_raw", "1x + 1-tok prefill", pt_raw.tolist()),
                ("p_true_platt", "1x + 1-tok prefill", oof_platt_pt.tolist()),
                ("prefill_pct", "1x + 1-tok prefill", pref.tolist()),
                ("full_logprob_1x_cal", "1x decode (0 extra)", oof_lp_1x_cal.tolist()),
                ("trace_1x_raw", "1x decode (0 extra)", exp_h_trace.tolist()),
                ("trace_1x_cal", "1x decode (0 extra)", oof_trace_1x_cal.tolist()),
                ("check_1_only_raw", "2x decode (0 train)", ag1.tolist()),
                ("check_1_only_cal", "2x decode (2-scalar)", oof_chk1_cal.tolist()),
                ("check_2_only_cal", "3x decode (2-scalar)", oof_chk2_cal.tolist()),
                ("trace_1check_raw", "2x decode (0 train)", trace_1chk_raw.tolist()),
                ("trace_1check_cal", "2x decode (3-scalar)", oof_trace_1chk_cal.tolist()),
                ("trace_2check_cal", "3x decode (3-scalar)", oof_trace_2chk_cal.tolist()),
                ("ret_probe_resid", "1x decode (white-box)", oof_ret_probe_res.tolist()),
                ("distill_soft_acc_1pass", "1x decode (white-box)", oof_distill_p.tolist()),
                ("dualgate_pre_1pass", "1x decode (white-box)", oof_dualgate_1pass.tolist()),
                ("dualgate_post_1pass", "1x decode (white-box)", oof_dualgate_post1pass.tolist()),
                ("agree_16_raw", "17x decode", y_soft_agree.tolist()),
                ("agree_16_platt", "17x decode (2-scalar)", oof_agree_16_platt.tolist()),
                ("dualgate_agree_16", "17x decode (white-box)", oof_dualgate_agree16.tolist()),
            )
            pair_scores[fam] = {mname: scores for mname, _, scores in methods}
            pair_meta[fam] = (ys, stds)

            for mname, mcost, scores in methods:
                aurc_v, aurc_lo, aurc_hi = _bootstrap_metric_ci(
                    scores, ys, stds, "aurc", seed=args.seed ^ 0x111
                )
                acc50_v, acc50_lo, acc50_hi = _bootstrap_metric_ci(
                    scores, ys, stds, "acc50", seed=args.seed ^ 0x222
                )
                ece_v, ece_lo, ece_hi = _bootstrap_metric_ci(
                    scores, ys, stds, "ece", seed=args.seed ^ 0x333
                )
                auroc_v, auroc_lo, auroc_hi = _bootstrap_metric_ci(
                    scores, ys, stds, "auroc", seed=args.seed ^ 0x444
                )
                pm, _ = probability_metrics(scores, ys)
                summary_rows.append(
                    {
                        "size": size,
                        "family": fam,
                        "method": mname,
                        "compute": mcost,
                        "ece": ece_v,
                        "ece_ci_low": ece_lo,
                        "ece_ci_high": ece_hi,
                        "brier": pm["brier"],
                        "auroc": auroc_v,
                        "auroc_ci_low": auroc_lo,
                        "auroc_ci_high": auroc_hi,
                        "aurc": aurc_v,
                        "aurc_ci_low": aurc_lo,
                        "aurc_ci_high": aurc_hi,
                        "acc_at_50cov": acc50_v,
                        "acc50_ci_low": acc50_lo,
                        "acc50_ci_high": acc50_hi,
                    }
                )

            # Blind-spot ceiling audit: K-5 vs Beyond AUROC & S=1.0 deterministic-error ceiling
            k5_idx = [i for i in range(n) if is_k5[i]]
            by_idx = [i for i in range(n) if is_by[i]]
            s1_idx = [i for i in range(n) if y_soft_agree[i] >= 0.999]
            gate_accept = [i for i in range(n) if oof_gate_in[i] >= 0.5]
            gate_abstain = [i for i in range(n) if oof_gate_in[i] < 0.5]
            rm_k5, _ = ranking_metrics(
                [oof_dualgate_post1pass[i] for i in k5_idx], [ys[i] for i in k5_idx]
            )
            rm_by, _ = ranking_metrics(
                [oof_dualgate_post1pass[i] for i in by_idx], [ys[i] for i in by_idx]
            )
            rm_by_ag, _ = ranking_metrics([y_soft_agree[i] for i in by_idx], [ys[i] for i in by_idx])
            rm_s1_tr, _ = (
                ranking_metrics([float(exp_h_trace[i]) for i in s1_idx], [ys[i] for i in s1_idx])
                if len({ys[i] for i in s1_idx}) == 2
                else ({"auroc": None}, None)
            )
            ceiling_rows.append(
                {
                    "size": size,
                    "family": fam,
                    "full_acc": fmean(float(y) for y in ys),
                    "gate1_accept_frac": len(gate_accept) / n,
                    "gate1_accept_acc": fmean(float(ys[i]) for i in gate_accept)
                    if gate_accept
                    else None,
                    "gate1_abstain_acc": fmean(float(ys[i]) for i in gate_abstain)
                    if gate_abstain
                    else None,
                    "gate1_beyond_recall": fmean(1.0 if oof_gate_in[i] < 0.5 else 0.0 for i in by_idx),
                    "dualgate_1pass_k5_auroc": rm_k5["auroc"],
                    "dualgate_1pass_beyond_auroc": rm_by["auroc"],
                    "agree16_beyond_auroc": rm_by_ag["auroc"],
                    "trace_s1_n": len(s1_idx),
                    "trace_s1_auroc": rm_s1_tr["auroc"],
                }
            )

        # Paired discordant individuation across methods (strict within-standard permutation test)
        yl, stds_l = pair_meta["littlelearner"]
        yu, _ = pair_meta["unfiltered"]
        disc = [i for i in range(len(yl)) if yl[i] != yu[i]]
        d_lbl = [yu[i] for i in disc]
        d_std = [stds_l[i] for i in disc]
        for mname in pair_scores["littlelearner"]:
            diff = [
                pair_scores["unfiltered"][mname][i] - pair_scores["littlelearner"][mname][i]
                for i in disc
            ]
            d_auc, d_p = _within_standard_perm_auroc(diff, d_lbl, d_std, seed=args.seed)
            discordant_rows.append(
                {
                    "size": size,
                    "method": mname,
                    "n_discordant": len(disc),
                    "auroc": d_auc,
                    "perm_p": d_p,
                }
            )

    lightweight_external, olmo_disc = audit_olmo_checks(args.audit_root, seed=args.seed)
    discordant_rows.extend(olmo_disc)

    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "dualgate_summary": summary_rows,
        "blindspot_ceiling": ceiling_rows,
        "discordant_individuation": discordant_rows,
        "lightweight_external": lightweight_external,
    }
    _write_json(args.out_json, payload)
    print(f"Done DualGate mitigation audit -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
