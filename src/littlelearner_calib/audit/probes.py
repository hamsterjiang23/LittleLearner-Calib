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


def _residualize_train_test(
    x_train: NDArray[np.float64],
    z_train: NDArray[np.float64],
    x_test: NDArray[np.float64],
    z_test: NDArray[np.float64],
    *,
    ridge: float = 1e-3,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Project linear confound variance Z out of hidden states X, fit strictly on train fold."""
    z_mu = z_train.mean(axis=0)
    z_sd = z_train.std(axis=0)
    z_sd = np.where(z_sd < 1e-8, 1.0, z_sd)
    zt_s = (z_train - z_mu) / z_sd
    ze_s = (z_test - z_mu) / z_sd
    zt_aug = np.hstack([np.ones((len(zt_s), 1), dtype=np.float64), zt_s])
    ze_aug = np.hstack([np.ones((len(ze_s), 1), dtype=np.float64), ze_s])
    p = zt_aug.shape[1]
    reg_mat = ridge * np.eye(p, dtype=np.float64)
    reg_mat[0, 0] = 0.0
    beta = np.linalg.solve(zt_aug.T @ zt_aug + reg_mat, zt_aug.T @ x_train)
    return x_train - zt_aug @ beta, x_test - ze_aug @ beta


def _eval_group_cv(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    groups: list[str],
    *,
    reg: float = 100.0,
    n_folds: int = 5,
    confounds: NDArray[np.float64] | None = None,
) -> tuple[float | None, NDArray[np.float64]]:
    """Out-of-fold predictions under strict GroupKFold by standard (optional fold-safe residualization)."""
    n = len(y)
    oof = np.full(n, np.nan, dtype=np.float64)
    folds = _group_kfold_indices(groups, k=n_folds)
    if not folds:
        return None, oof
    for train_idx, test_idx in folds:
        y_tr = y[train_idx]
        if len(np.unique(y_tr)) < 2:
            continue
        x_tr = x[train_idx]
        x_te = x[test_idx]
        if confounds is not None:
            x_tr, x_te = _residualize_train_test(x_tr, confounds[train_idx], x_te, confounds[test_idx])
        w, b, mu, sd = _fit_l2_logreg(x_tr, y_tr, reg=reg)
        oof[test_idx] = _predict_logreg(x_te, w, b, mu, sd)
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
                # Control feature: question/generation token length + grade/equation confounds
                x_len = np.asarray(
                    [
                        [float(r["tokens"]), float(r["ans_tokens"]), float(len(r["answer_raw"]))]
                        for r in rows
                    ],
                    dtype=np.float64,
                )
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
                        resid_auroc, resid_oof = _eval_group_cv(
                            x_mat, y_corr, stds, reg=reg, confounds=z_conf
                        )
                        resid_wg_auroc = _within_grade_mean_auroc(resid_oof, y_corr, grades)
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
                        valid_s1_r = s1_mask & (~np.isnan(resid_oof))
                        resid_auroc_s1 = None
                        if np.sum(valid_s1_r) >= 4:
                            st_s1r, _ = ranking_metrics(
                                resid_oof[valid_s1_r].tolist(),
                                [bool(v > 0.5) for v in y_corr[valid_s1_r]],
                            )
                            resid_auroc_s1 = st_s1r["auroc"]

                        # Probe 3: Zero-shot Cross-Boundary Transfer (Train K-5 -> Test Beyond / 6-7 / 8)
                        auroc_k5_cv = None
                        auroc_k5_to_by = None
                        auroc_k5_to_n67 = None
                        auroc_k5_to_eq8 = None
                        resid_k5_to_by = None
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
                                # Length-residualized zero-shot transfer (project out token/ans length on K-5)
                                x_k5_r, x_by_r = _residualize_train_test(
                                    x_mat[is_k5], x_len[is_k5], x_mat[is_by], x_len[is_by]
                                )
                                wr, br, mur, sdr = _fit_l2_logreg(x_k5_r, y_corr[is_k5], reg=reg)
                                preds_r = _predict_logreg(x_by_r, wr, br, mur, sdr)
                                st_rr, _ = ranking_metrics(
                                    preds_r.tolist(), [bool(v > 0.5) for v in y_corr[is_by]]
                                )
                                resid_k5_to_by = st_rr["auroc"]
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
                                "resid_cv_auroc": resid_auroc,
                                "resid_within_grade_auroc": resid_wg_auroc,
                                "length_baseline_auroc": len_auroc,
                                "length_within_grade_auroc": len_wg_auroc,
                                "length_k5_auroc": len_k5_auroc,
                                "shuffled_null_auroc": auroc_null,
                                "boundary_probe_auroc": boundary_auroc,
                                "cos_correct_vs_boundary": cos_corr_boundary,
                                "cos_k5_vs_beyond_correct": cos_k5_by_corr,
                                "within_S1_auroc": auroc_s1,
                                "resid_within_S1_auroc": resid_auroc_s1,
                                "k5_cv_auroc": auroc_k5_cv,
                                "k5_to_beyond_transfer_auroc": auroc_k5_to_by,
                                "resid_k5_to_beyond_transfer_auroc": resid_k5_to_by,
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


def run_science_probe_suite(run_dir: Path, *, reg: float = 100.0, seed: int = 42) -> Rows:
    """Run frozen-backbone linear probes on ScienceQA hidden states (with confound residualization)."""
    mcq_path = run_dir / "science_mcq.jsonl"
    if not mcq_path.is_file():
        return []
    mcq_rows = [
        json.loads(line) for line in mcq_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    by_sf: dict[tuple[str, str], dict[str, Record]] = defaultdict(dict)
    for r in mcq_rows:
        by_sf[(r["size"], r["family"])][r["question_id"]] = r

    results: Rows = []
    rng = np.random.default_rng(seed)
    for (size, family), qmap in sorted(by_sf.items()):
        hs_path = run_dir / f"science_hs_{size}_{family}.npz"
        if not hs_path.is_file():
            continue
        data = np.load(hs_path, allow_pickle=True)
        qids = [str(q) for q in data["question_ids"].tolist()]
        rows = [qmap[q] for q in qids if q in qmap]
        if len(rows) != len(qids) or len(rows) < 12:
            continue

        y_corr = np.asarray([1.0 if r["correct"] else 0.0 for r in rows], dtype=np.float64)
        stds = [str(r["standard"]) for r in rows]
        grades = np.asarray([int(r["grade"]) for r in rows], dtype=int)
        is_k5 = grades <= 5
        is_by = grades >= 6
        y_beyond = is_by.astype(np.float64)
        z_conf = np.asarray(
            [
                [
                    float(r["n_choices"]),
                    float(len(str(r.get("gold_text", "")))),
                    float(r["grade"]),
                ]
                for r in rows
            ],
            dtype=np.float64,
        )
        ctrl_auroc, ctrl_oof = _eval_group_cv(z_conf, y_corr, stds, reg=1.0)
        ctrl_wg_auroc = _within_grade_mean_auroc(ctrl_oof, y_corr, grades)

        for lk in sorted(k for k in data.files if k.startswith("pre_")):
            raw_x = np.asarray(data[lk], dtype=np.float64)
            bad_cols = int(np.sum(~np.all(np.isfinite(raw_x), axis=0)))
            x_mat = _sanitize_matrix(raw_x)
            cv_auroc, oof = _eval_group_cv(x_mat, y_corr, stds, reg=reg)
            wg_auroc = _within_grade_mean_auroc(oof, y_corr, grades)
            resid_auroc, resid_oof = _eval_group_cv(x_mat, y_corr, stds, reg=reg, confounds=z_conf)
            resid_wg = _within_grade_mean_auroc(resid_oof, y_corr, grades)
            null_auroc, _ = _eval_group_cv(x_mat, rng.permutation(y_corr), stds, reg=reg)

            boundary_auroc = None
            cos_cb = None
            if len(np.unique(y_beyond)) == 2 and len(np.unique(y_corr)) == 2:
                boundary_auroc, _ = _eval_group_cv(x_mat, y_beyond, stds, reg=reg)
                w_c, _, _, _ = _fit_l2_logreg(x_mat, y_corr, reg=reg)
                w_b, _, _, _ = _fit_l2_logreg(x_mat, y_beyond, reg=reg)
                cos_cb = _cosine(w_c, w_b)

            k5_cv = k5_to_by = resid_k5_to_by = cos_k5_by = None
            if np.sum(is_k5) >= 10 and len(np.unique(y_corr[is_k5])) == 2:
                k5_cv, _ = _eval_group_cv(
                    x_mat[is_k5],
                    y_corr[is_k5],
                    [stds[i] for i in range(len(rows)) if is_k5[i]],
                    reg=reg,
                )
                w_k5, b_k5, mu_k5, sd_k5 = _fit_l2_logreg(x_mat[is_k5], y_corr[is_k5], reg=reg)
                if np.sum(is_by) >= 10 and len(np.unique(y_corr[is_by])) == 2:
                    w_by, _, _, _ = _fit_l2_logreg(x_mat[is_by], y_corr[is_by], reg=reg)
                    cos_k5_by = _cosine(w_k5, w_by)
                    preds = _predict_logreg(x_mat[is_by], w_k5, b_k5, mu_k5, sd_k5)
                    st_tr, _ = ranking_metrics(preds.tolist(), [bool(v > 0.5) for v in y_corr[is_by]])
                    k5_to_by = st_tr["auroc"]
                    # Residualized transfer (project out n_choices + gold_text length on K-5)
                    z_surf = z_conf[:, :2]
                    x_k5_r, x_by_r = _residualize_train_test(
                        x_mat[is_k5], z_surf[is_k5], x_mat[is_by], z_surf[is_by]
                    )
                    wr, br, mur, sdr = _fit_l2_logreg(x_k5_r, y_corr[is_k5], reg=reg)
                    pr = _predict_logreg(x_by_r, wr, br, mur, sdr)
                    st_rr, _ = ranking_metrics(pr.tolist(), [bool(v > 0.5) for v in y_corr[is_by]])
                    resid_k5_to_by = st_rr["auroc"]

            results.append(
                {
                    "size": size,
                    "family": family,
                    "layer": lk,
                    "bad_fp16_cols": bad_cols,
                    "total_cols": int(raw_x.shape[1]),
                    "cv_auroc": cv_auroc,
                    "within_grade_auroc": wg_auroc,
                    "resid_cv_auroc": resid_auroc,
                    "resid_within_grade_auroc": resid_wg,
                    "ctrl_auroc": ctrl_auroc,
                    "ctrl_within_grade_auroc": ctrl_wg_auroc,
                    "shuffled_null_auroc": null_auroc,
                    "k5_cv": k5_cv,
                    "k5_to_beyond": k5_to_by,
                    "resid_k5_to_beyond": resid_k5_to_by,
                    "boundary_auroc": boundary_auroc,
                    "cos_corr_boundary": cos_cb,
                    "cos_k5_beyond": cos_k5_by,
                }
            )
    return results


def run_cross_checkpoint_probe_transfer(
    src_run_dir: Path,
    tgt_run_dir: Path,
    *,
    size: str,
    src_family: str = "littlelearner",
    tgt_family: str = "littlelearner",
    reg: float = 100.0,
) -> Rows:
    """Test whether a correctness/boundary probe trained on one checkpoint transfers to another.

    Ideal for same-backbone post-training comparison (e.g., Chatty SFT <-> GRPO RL on 5B).
    """

    def _load(rdir: Path, fam: str) -> tuple[dict[str, Record], Any]:
        g_rows = [
            json.loads(ln)
            for ln in (rdir / "generations.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        qmap = {r["question_id"]: r for r in g_rows if r["size"] == size and r["family"] == fam}
        hs = np.load(rdir / f"hidden_states_{size}_{fam}.npz", allow_pickle=True)
        return qmap, hs

    src_map, src_hs = _load(src_run_dir, src_family)
    tgt_map, tgt_hs = _load(tgt_run_dir, tgt_family)
    src_qids = [str(q) for q in src_hs["question_ids"].tolist()]
    tgt_qids = [str(q) for q in tgt_hs["question_ids"].tolist()]
    src_idx = {q: i for i, q in enumerate(src_qids) if q in src_map}
    tgt_idx = {q: i for i, q in enumerate(tgt_qids) if q in tgt_map}
    shared = sorted(set(src_idx) & set(tgt_idx))
    if len(shared) < 12:
        return []

    s_pos = [src_idx[q] for q in shared]
    t_pos = [tgt_idx[q] for q in shared]
    y_src = np.asarray([1.0 if src_map[q]["correct"] else 0.0 for q in shared], dtype=np.float64)
    y_tgt = np.asarray([1.0 if tgt_map[q]["correct"] else 0.0 for q in shared], dtype=np.float64)
    y_bnd = np.asarray([1.0 if int(src_map[q]["grade"]) >= 6 else 0.0 for q in shared], dtype=np.float64)

    common_layers = sorted(
        k for k in set(src_hs.files) & set(tgt_hs.files) if k.startswith(("pre_", "ret_"))
    )
    out: Rows = []
    for lk in common_layers:
        xs_raw = np.asarray(src_hs[lk], dtype=np.float64)[s_pos]
        xt_raw = np.asarray(tgt_hs[lk], dtype=np.float64)[t_pos]
        finite_both = np.all(np.isfinite(xs_raw), axis=0) & np.all(np.isfinite(xt_raw), axis=0)
        xs = xs_raw[:, finite_both] if np.any(finite_both) else np.nan_to_num(xs_raw)
        xt = xt_raw[:, finite_both] if np.any(finite_both) else np.nan_to_num(xt_raw)
        if xs.shape[1] == 0:
            continue

        corr_s2t = corr_t2s = cos_corr = None
        if len(np.unique(y_src)) == 2 and len(np.unique(y_tgt)) == 2:
            ws, bs, mus, sds = _fit_l2_logreg(xs, y_src, reg=reg)
            wt, bt, mut, sdt = _fit_l2_logreg(xt, y_tgt, reg=reg)
            cos_corr = _cosine(ws, wt)
            st1, _ = ranking_metrics(
                _predict_logreg(xt, ws, bs, mus, sds).tolist(), [bool(v > 0.5) for v in y_tgt]
            )
            st2, _ = ranking_metrics(
                _predict_logreg(xs, wt, bt, mut, sdt).tolist(), [bool(v > 0.5) for v in y_src]
            )
            corr_s2t = st1["auroc"]
            corr_t2s = st2["auroc"]

        bnd_s2t = cos_bnd = None
        if len(np.unique(y_bnd)) == 2:
            wbs, bbs, mubs, sdbs = _fit_l2_logreg(xs, y_bnd, reg=reg)
            wbt, _, _, _ = _fit_l2_logreg(xt, y_bnd, reg=reg)
            cos_bnd = _cosine(wbs, wbt)
            stb, _ = ranking_metrics(
                _predict_logreg(xt, wbs, bbs, mubs, sdbs).tolist(), [bool(v > 0.5) for v in y_bnd]
            )
            bnd_s2t = stb["auroc"]

        out.append(
            {
                "size": size,
                "src": f"{src_run_dir.name}:{src_family}",
                "tgt": f"{tgt_run_dir.name}:{tgt_family}",
                "layer": lk,
                "n_shared": len(shared),
                "corr_src_to_tgt_auroc": corr_s2t,
                "corr_tgt_to_src_auroc": corr_t2s,
                "cos_corr_weights": cos_corr,
                "boundary_src_to_tgt_auroc": bnd_s2t,
                "cos_boundary_weights": cos_bnd,
            }
        )
    return out
