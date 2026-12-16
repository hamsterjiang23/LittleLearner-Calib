"""Frozen-backbone linear probe analysis (Experiment 6C) with strict topic-grouped CV and controls."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from littlelearner_calib.audit.parsing import is_equation_standard
from littlelearner_calib.metrics import ranking_metrics

Record = dict[str, Any]
Rows = list[Record]


def _sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    clipped = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _sanitize_matrix(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Drop or zero any non-finite outlier channels (e.g. legacy float16 overflow > 65504)."""
    if np.all(np.isfinite(x)):
        return x
    finite_cols = np.all(np.isfinite(x), axis=0)
    if np.any(finite_cols):
        return x[:, finite_cols]
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def _fit_l2_logreg(
    x_train: NDArray[np.float64],
    y_train: NDArray[np.float64],
    *,
    reg: float = 10.0,
    max_iter: int = 200,
) -> tuple[NDArray[np.float64], float, NDArray[np.float64], NDArray[np.float64]]:
    """Deterministic L2-regularized logistic regression via damped Newton / L-BFGS-free IRLS/GD.

    Pure NumPy (zero extra dependencies, runs identically on Windows CPU and Linux).
    Standardizes features strictly using training fold statistics only.
    """
    x_train = np.nan_to_num(x_train, nan=0.0, posinf=65504.0, neginf=-65504.0)
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    xs = (x_train - mean) / std
    n, d = xs.shape

    # Balanced class weights so imbalanced K-5 / beyond-K-5 accuracy doesn't collapse to majority class
    pos = float(np.sum(y_train > 0.5))
    neg = float(n - pos)
    w_pos = n / (2.0 * max(1.0, pos))
    w_neg = n / (2.0 * max(1.0, neg))
    sample_w = np.where(y_train > 0.5, w_pos, w_neg)

    # Dual / ridge-initialized gradient descent with Nesterov acceleration (fast for n << d!)
    # Use dual representation when d > n for exact, instant convergence!
    if d > n:
        # Parameterize w = X^T alpha in the n-dimensional span of training rows (exact dual Newton).
        g_mat = xs @ xs.T
        alpha = np.zeros(n, dtype=np.float64)
        bias = math.log((pos + 0.5) / (neg + 0.5))
        for _ in range(40):
            z = g_mat @ alpha + bias
            p = _sigmoid(z)
            w_d = np.maximum(1e-6, sample_w * p * (1.0 - p))
            r_z = sample_w * (p - y_train)
            # Linearized Newton for (alpha, b):
            # (W G + reg I) d_alpha + W 1 d_b = -(r_z + reg alpha)
            # (1^T W G) d_alpha + (1^T W 1) d_b = -(1^T r_z)
            a_mat = np.zeros((n + 1, n + 1), dtype=np.float64)
            wg = w_d[:, None] * g_mat
            a_mat[:n, :n] = wg + (reg + 1e-6) * np.eye(n)
            a_mat[:n, n] = w_d
            a_mat[n, :n] = w_d @ g_mat
            a_mat[n, n] = float(np.sum(w_d)) + 1e-6
            rhs = np.zeros(n + 1, dtype=np.float64)
            rhs[:n] = -(r_z + reg * alpha)
            rhs[n] = -float(np.sum(r_z))
            try:
                step = np.linalg.solve(a_mat, rhs)
            except np.linalg.LinAlgError:
                break
            alpha += step[:n]
            bias += float(step[n])
            if float(np.max(np.abs(step))) < 1e-6:
                break
        weights = xs.T @ alpha
        return weights, bias, mean, std

    # Primal Newton for low-dimensional baselines (e.g., length-only d=1..4)
    w = np.zeros(d, dtype=np.float64)
    bias = math.log((pos + 0.5) / (neg + 0.5))
    for _ in range(min(max_iter, 40)):
        z = xs @ w + bias
        p = _sigmoid(z)
        r_z = sample_w * (p - y_train)
        w_d = np.maximum(1e-6, sample_w * p * (1.0 - p))
        h = np.zeros((d + 1, d + 1), dtype=np.float64)
        wx = xs * w_d[:, None]
        h[:d, :d] = xs.T @ wx + reg * np.eye(d)
        h[:d, d] = wx.sum(axis=0)
        h[d, :d] = h[:d, d]
        h[d, d] = float(np.sum(w_d)) + 1e-6
        g = np.zeros(d + 1, dtype=np.float64)
        g[:d] = xs.T @ r_z + reg * w
        g[d] = float(np.sum(r_z))
        try:
            step = np.linalg.solve(h, -g)
        except np.linalg.LinAlgError:
            break
        w += step[:d]
        bias += float(step[d])
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return w, bias, mean, std


def _predict_logreg(
    x: NDArray[np.float64],
    w: NDArray[np.float64],
    bias: float,
    mean: NDArray[np.float64],
    std: NDArray[np.float64],
) -> NDArray[np.float64]:
    x = np.nan_to_num(x, nan=0.0, posinf=65504.0, neginf=-65504.0)
    xs = (x - mean) / std
    return xs @ w + bias


def _group_kfold_indices(groups: list[str], k: int = 5) -> list[tuple[list[int], list[int]]]:
    """Deterministic greedy load-balanced GroupKFold by CCSS standard (zero topic leakage)."""
    by_g: dict[str, list[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        by_g[g].append(idx)
    n_groups = len(by_g)
    n_folds = min(k, n_groups)
    if n_folds < 2:
        return []
    # Assign largest groups first to smallest fold
    fold_bins: list[list[int]] = [[] for _ in range(n_folds)]
    for g in sorted(by_g, key=lambda name: (-len(by_g[name]), name)):
        target = min(range(n_folds), key=lambda f: len(fold_bins[f]))
        fold_bins[target].extend(by_g[g])
    folds: list[tuple[list[int], list[int]]] = []
    for f in range(n_folds):
        test_idx = sorted(fold_bins[f])
        test_set = set(test_idx)
        train_idx = [i for i in range(len(groups)) if i not in test_set]
        folds.append((train_idx, test_idx))
    return folds


def _eval_group_cv(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    groups: list[str],
    *,
    reg: float = 100.0,
    n_folds: int = 5,
) -> tuple[float | None, NDArray[np.float64]]:
    """Out-of-fold predictions under strict GroupKFold by standard."""
    n = len(y)
    oof = np.full(n, np.nan, dtype=np.float64)
    folds = _group_kfold_indices(groups, k=n_folds)
    if not folds:
        return None, oof
    for train_idx, test_idx in folds:
        y_tr = y[train_idx]
        if len(np.unique(y_tr)) < 2:
            continue
        w, b, mu, sd = _fit_l2_logreg(x[train_idx], y_tr, reg=reg)
        oof[test_idx] = _predict_logreg(x[test_idx], w, b, mu, sd)
    valid = ~np.isnan(oof)
    if not np.any(valid):
        return None, oof
    st, _ = ranking_metrics(oof[valid].tolist(), [bool(v > 0.5) for v in y[valid]])
    return st["auroc"], oof


def _cosine(a: NDArray[np.float64], b: NDArray[np.float64]) -> float | None:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return None
    return float(np.dot(a, b) / (na * nb))


def _within_grade_mean_auroc(
    scores: NDArray[np.float64], y: NDArray[np.float64], grades: NDArray[np.int_]
) -> float | None:
    aurocs: list[float] = []
    for g in sorted({int(x) for x in grades.tolist()}):
        mask = (grades == g) & (~np.isnan(scores))
        if np.sum(mask) < 4:
            continue
        yg = [bool(v > 0.5) for v in y[mask]]
        if any(yg) and not all(yg):
            st, _ = ranking_metrics(scores[mask].tolist(), yg)
            if st["auroc"] is not None:
                aurocs.append(float(st["auroc"]))
    return float(np.mean(aurocs)) if aurocs else None


def run_probe_suite(run_dir: Path, *, reg: float = 100.0, seed: int = 42) -> Rows:
    """Run all frozen-backbone linear probes on saved hidden states in run_dir."""
    gen_rows = [
        json.loads(line)
        for line in (run_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_sf: dict[tuple[str, str], dict[str, Record]] = defaultdict(dict)
    for r in gen_rows:
        by_sf[(r["size"], r["family"])][r["question_id"]] = r

    results: Rows = []
    rng = np.random.default_rng(seed)

    for (size, family), qmap in sorted(by_sf.items()):
        hs_path = run_dir / f"hidden_states_{size}_{family}.npz"
        if hs_path.is_file():
            data = np.load(hs_path, allow_pickle=True)
            qids = [str(q) for q in data["question_ids"].tolist()]
            rows = [qmap[q] for q in qids if q in qmap]
            if len(rows) == len(qids) and len(rows) >= 12:
                y_corr = np.asarray([1.0 if r["correct"] else 0.0 for r in rows], dtype=np.float64)
                stds = [str(r["standard"]) for r in rows]
                grades = np.asarray([int(r["grade"]) for r in rows], dtype=int)
                is_k5 = grades <= 5
                is_by = grades >= 6
                is_eq8 = np.asarray([is_equation_standard(s) for s in stds], dtype=bool)
                is_n67 = is_by & (~is_eq8)
                # Control feature: question/generation token length only (leakage check!)
                x_len = np.asarray(
                    [
                        [float(r["tokens"]), float(r["ans_tokens"]), float(len(r["answer_raw"]))]
                        for r in rows
                    ],
                    dtype=np.float64,
                )
                len_auroc, len_oof = _eval_group_cv(x_len, y_corr, stds, reg=1.0)
                len_wg_auroc = _within_grade_mean_auroc(len_oof, y_corr, grades)
                len_k5_auroc = None
                if np.sum(is_k5) >= 10 and len(np.unique(y_corr[is_k5])) == 2:
                    len_k5_auroc, _ = _eval_group_cv(
                        x_len[is_k5],
                        y_corr[is_k5],
                        [stds[i] for i in range(len(rows)) if is_k5[i]],
                        reg=1.0,
                    )
                y_beyond = is_by.astype(np.float64)

                # Probe 1 (pre_) and Probe 2 (ret_) across layers
                for prefix, task_name in (
                    ("pre_", "pre_generation_competence"),
                    ("ret_", "post_generation_correctness"),
                ):
                    layer_keys = sorted(k for k in data.files if k.startswith(prefix))
                    for lk in layer_keys:
                        x_mat = _sanitize_matrix(np.asarray(data[lk], dtype=np.float64))
                        auroc_all, oof = _eval_group_cv(x_mat, y_corr, stds, reg=reg)
                        wg_auroc = _within_grade_mean_auroc(oof, y_corr, grades)
                        # Shuffled-label null check
                        y_shuf = rng.permutation(y_corr)
                        auroc_null, _ = _eval_group_cv(x_mat, y_shuf, stds, reg=reg)
                        # Curriculum boundary probe (can hidden state detect beyond-K-5?)
                        boundary_auroc = None
                        cos_corr_boundary = None
                        if len(np.unique(y_beyond)) == 2 and len(np.unique(y_corr)) == 2:
                            boundary_auroc, _ = _eval_group_cv(x_mat, y_beyond, stds, reg=reg)
                            w_c_all, _, _, _ = _fit_l2_logreg(x_mat, y_corr, reg=reg)
                            w_b_all, _, _, _ = _fit_l2_logreg(x_mat, y_beyond, reg=reg)
                            cos_corr_boundary = _cosine(w_c_all, w_b_all)

                        # AUROC within Stable items (S == 1.0) using out-of-fold scores!
                        s1_mask = np.asarray(
                            [
                                r["format_ok"]
                                and r["scores"].get("agreement") is not None
                                and abs(float(r["scores"]["agreement"]) - 1.0) <= 1e-9
                                for r in rows
                            ],
                            dtype=bool,
                        )
                        valid_s1 = s1_mask & (~np.isnan(oof))
                        auroc_s1 = None
                        if np.sum(valid_s1) >= 4:
                            st_s1, _ = ranking_metrics(
                                oof[valid_s1].tolist(), [bool(v > 0.5) for v in y_corr[valid_s1]]
                            )
                            auroc_s1 = st_s1["auroc"]

                        # Probe 3: Zero-shot Cross-Boundary Transfer (Train K-5 -> Test Beyond / 6-7 / 8)
                        auroc_k5_cv = None
                        auroc_k5_to_by = None
                        auroc_k5_to_n67 = None
                        auroc_k5_to_eq8 = None
                        cos_k5_by_corr = None
                        if np.sum(is_k5) >= 10 and len(np.unique(y_corr[is_k5])) == 2:
                            auroc_k5_cv, _ = _eval_group_cv(
                                x_mat[is_k5],
                                y_corr[is_k5],
                                [stds[i] for i in range(len(rows)) if is_k5[i]],
                                reg=reg,
                            )
                            w_k5, b_k5, mu_k5, sd_k5 = _fit_l2_logreg(
                                x_mat[is_k5], y_corr[is_k5], reg=reg
                            )
                            if np.sum(is_by) >= 10 and len(np.unique(y_corr[is_by])) == 2:
                                w_by, _, _, _ = _fit_l2_logreg(x_mat[is_by], y_corr[is_by], reg=reg)
                                cos_k5_by_corr = _cosine(w_k5, w_by)
                            for mask, label_out in (
                                (is_by, "by"),
                                (is_n67, "n67"),
                                (is_eq8, "eq8"),
                            ):
                                if np.sum(mask) >= 4 and len(np.unique(y_corr[mask])) == 2:
                                    preds = _predict_logreg(x_mat[mask], w_k5, b_k5, mu_k5, sd_k5)
                                    st_tr, _ = ranking_metrics(
                                        preds.tolist(), [bool(v > 0.5) for v in y_corr[mask]]
                                    )
                                    if label_out == "by":
                                        auroc_k5_to_by = st_tr["auroc"]
                                    elif label_out == "n67":
                                        auroc_k5_to_n67 = st_tr["auroc"]
                                    else:
                                        auroc_k5_to_eq8 = st_tr["auroc"]

                        results.append(
                            {
                                "size": size,
                                "family": family,
                                "probe_task": task_name,
                                "layer": lk,
                                "n_total": len(rows),
                                "n_pos": int(np.sum(y_corr > 0.5)),
                                "n_k5": int(np.sum(is_k5)),
                                "n_beyond": int(np.sum(is_by)),
                                "group_cv_auroc": auroc_all,
                                "within_grade_auroc": wg_auroc,
                                "length_baseline_auroc": len_auroc,
                                "length_within_grade_auroc": len_wg_auroc,
                                "length_k5_auroc": len_k5_auroc,
                                "shuffled_null_auroc": auroc_null,
                                "boundary_probe_auroc": boundary_auroc,
                                "cos_correct_vs_boundary": cos_corr_boundary,
                                "cos_k5_vs_beyond_correct": cos_k5_by_corr,
                                "within_S1_auroc": auroc_s1,
                                "k5_cv_auroc": auroc_k5_cv,
                                "k5_to_beyond_transfer_auroc": auroc_k5_to_by,
                                "k5_to_near67_transfer_auroc": auroc_k5_to_n67,
                                "k5_to_eq8_transfer_auroc": auroc_k5_to_eq8,
                            }
                        )

        # Probe 4: Verification Hidden-State Probe (vgold vs vneg paired!)
        hsv_path = run_dir / f"hidden_states_verify_{size}_{family}.npz"
        if hsv_path.is_file():
            vdata = np.load(hsv_path, allow_pickle=True)
            vqids = [str(q) for q in vdata["question_ids"].tolist()]
            vrows = [qmap[q] for q in vqids if q in qmap]
            if len(vrows) == len(vqids) and len(vrows) >= 12:
                vstds = [str(r["standard"]) for r in vrows]
                vgrades = np.asarray([int(r["grade"]) for r in vrows], dtype=int)
                is_k5 = vgrades <= 5
                is_by = vgrades >= 6
                is_eq8 = np.asarray([is_equation_standard(s) for s in vstds], dtype=bool)
                is_n67 = is_by & (~is_eq8)
                is_wrong = np.asarray([not bool(r["correct"]) for r in vrows], dtype=bool)

                layer_keys = sorted(k for k in vdata.files if k.startswith("vgold_"))
                for lk in layer_keys:
                    suffix = lk.removeprefix("vgold_")
                    nk = f"vneg_{suffix}"
                    if nk not in vdata.files:
                        continue
                    xg = _sanitize_matrix(np.asarray(vdata[lk], dtype=np.float64))
                    xn = _sanitize_matrix(np.asarray(vdata[nk], dtype=np.float64))
                    # Build stacked dataset [gold; neg] with shared question standard group (zero leakage!)
                    x_pair = np.vstack([xg, xn])
                    y_pair = np.concatenate(
                        [np.ones(len(vrows), dtype=np.float64), np.zeros(len(vrows), dtype=np.float64)]
                    )
                    g_pair = vstds + vstds
                    auroc_cv, oof = _eval_group_cv(x_pair, y_pair, g_pair, reg=reg)
                    oof_g = oof[: len(vrows)]
                    oof_n = oof[len(vrows) :]
                    valid_p = (~np.isnan(oof_g)) & (~np.isnan(oof_n))
                    win_all = (
                        float(np.mean(oof_g[valid_p] > oof_n[valid_p])) if np.any(valid_p) else None
                    )

                    # Train strictly on K-5 (gold vs neg), transfer to Beyond / 6-7 / 8 & wrong_gen!
                    k5_idx = np.where(is_k5)[0]
                    win_k5_to_by = win_k5_to_n67 = win_k5_to_eq8 = win_k5_to_by_wrong = None
                    if len(k5_idx) >= 8:
                        x_tr = np.vstack([xg[k5_idx], xn[k5_idx]])
                        y_tr = np.concatenate([np.ones(len(k5_idx)), np.zeros(len(k5_idx))])
                        w_v, b_v, mu_v, sd_v = _fit_l2_logreg(x_tr, y_tr, reg=reg)
                        sg = _predict_logreg(xg, w_v, b_v, mu_v, sd_v)
                        sn = _predict_logreg(xn, w_v, b_v, mu_v, sd_v)
                        if np.any(is_by):
                            win_k5_to_by = float(np.mean(sg[is_by] > sn[is_by]))
                        if np.any(is_n67):
                            win_k5_to_n67 = float(np.mean(sg[is_n67] > sn[is_n67]))
                        if np.any(is_eq8):
                            win_k5_to_eq8 = float(np.mean(sg[is_eq8] > sn[is_eq8]))
                        by_w = is_by & is_wrong
                        if np.any(by_w):
                            win_k5_to_by_wrong = float(np.mean(sg[by_w] > sn[by_w]))

                    results.append(
                        {
                            "size": size,
                            "family": family,
                            "probe_task": "verification_gold_vs_neg",
                            "layer": f"verify_{suffix}",
                            "n_total": len(vrows),
                            "n_pos": len(vrows),
                            "n_k5": int(np.sum(is_k5)),
                            "n_beyond": int(np.sum(is_by)),
                            "group_cv_auroc": auroc_cv,
                            "paired_cv_win_rate": win_all,
                            "k5_to_beyond_win_rate": win_k5_to_by,
                            "k5_to_near67_win_rate": win_k5_to_n67,
                            "k5_to_eq8_win_rate": win_k5_to_eq8,
                            "k5_to_beyond_wrong_gen_win_rate": win_k5_to_by_wrong,
                        }
                    )

    return results
