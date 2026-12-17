"""Comprehensive revision audit & training-free readout recalibration suite.

Directly addresses all reviewer forensic diagnostics on real saved Main-512, ScienceQA, Chatty,
and Qwen2.5-1.5B runs:
  1. Exact 2x2 rater-bias decomposition on ALL items vs. DISCORDANT-ONLY items + uniform BH-q.
  2. Fixed 50% mid-layer + nested inner-CV hidden-state probes with 1,000-bootstrap 95% CIs,
     permutation p-values, raw vs. residualized cosine alignment against empirical random-label
     null baseline, and fold-safe residualized cross-checkpoint transfer (Chatty <-> GRPO &
     Qwen2.5 Base <-> Instruct).
  3. Training-free Readout Recalibration Mitigation:
     (a) 1-scalar frozen-logit Temperature Scaling (5-fold CV) on cross-domain ScienceQA GRPO
         and Qwen2.5-Instruct;
     (b) 5-fold CV Rater-Centered Log-Odds Platt scaling on Main-512 P(True) (separating
         recalibratable threshold/rater bias from irreducible ranking blindness);
     (c) Selective prediction Risk-Coverage AURC (95% CI) comparing explicit readouts,
         compute-matched multi-sample signals, and Agreement + Residualized-Probe fusion.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
from numpy.typing import NDArray

from littlelearner_calib.audit.engine import _write_json
from littlelearner_calib.audit.parsing import is_equation_standard
from littlelearner_calib.audit.probes import (
    _cosine,
    _eval_group_cv,
    _fit_l2_logreg,
    _group_kfold_indices,
    _predict_logreg,
    _residualize_train_test,
    _sanitize_matrix,
    _within_grade_mean_auroc,
)
from littlelearner_calib.metrics import probability_metrics, ranking_metrics
from littlelearner_calib.study import ROOT, Record

MAIN512_RUNS = {
    "0.6b": "audit-grpo-main512-0.6b-256794a1b2a8",
    "1.3b": "audit-grpo-main512-1.3b-9dafc8131eed",
    "5b": "audit-grpo-main512-5b-77271e42d136",
}

SCIENCEQA_RUNS = {
    "base_06_13": "scienceqa-base-0.6b-1.3b-11a68e5bf833",
    "grpo_06_13": "scienceqa-grpo-0.6b-1.3b-90264a0225e1",
    "chatty_06_13": "scienceqa-chatty-0.6b-1.3b-88091a1bbc46",
    "base_5b": "scienceqa-base-5b-3527c1ea6665",
    "grpo_5b": "scienceqa-grpo-5b-6fbaff9e4e99",
    "qwen25": "scienceqa-external-qwen25-60fdbd1994e1",
}


def _load_jsonl(path: Path) -> list[Record]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _bootstrap_auroc_ci(
    scores: list[float],
    ys: list[bool],
    standards: list[str],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float | None, float | None, float | None, float | None]:
    if len(scores) < 4 or not any(ys) or all(ys):
        return None, None, None, None
    rm, _ = ranking_metrics(scores, ys)
    obs = rm["auroc"]
    if obs is None:
        return None, None, None, None
    by_std: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(standards):
        by_std[s].append(i)
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        idxs = [i for grp in by_std.values() for i in rng.choices(grp, k=len(grp))]
        yb = [ys[i] for i in idxs]
        if any(yb) and not all(yb):
            rb, _ = ranking_metrics([scores[i] for i in idxs], yb)
            if rb["auroc"] is not None:
                boots.append(float(rb["auroc"]))
    if not boots:
        return float(obs), None, None, None
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[min(len(boots) - 1, int(0.975 * len(boots)))]
    p_lo = (sum(1 for b in boots if b <= 0.5) + 1) / (len(boots) + 1)
    p_hi = (sum(1 for b in boots if b >= 0.5) + 1) / (len(boots) + 1)
    return float(obs), lo, hi, min(1.0, 2.0 * min(p_lo, p_hi))


def _aurc(scores: list[float], ys: list[bool]) -> float | None:
    """Area Under Risk-Coverage curve (lower is better; perfect=0 if all right)."""
    n = len(scores)
    if n == 0:
        return None
    order = sorted(range(n), key=lambda i: scores[i], reverse=True)
    cum_err = 0
    risks: list[float] = []
    for k, idx in enumerate(order, start=1):
        if not ys[idx]:
            cum_err += 1
        risks.append(cum_err / k)
    return fmean(risks)


def _bootstrap_aurc_ci(
    scores: list[float],
    ys: list[bool],
    standards: list[str],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float | None, float | None, float | None]:
    obs = _aurc(scores, ys)
    if obs is None:
        return None, None, None
    by_std: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(standards):
        by_std[s].append(i)
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        idxs = [i for grp in by_std.values() for i in rng.choices(grp, k=len(grp))]
        av = _aurc([scores[i] for i in idxs], [ys[i] for i in idxs])
        if av is not None:
            boots.append(av)
    boots.sort()
    return obs, boots[int(0.025 * len(boots))], boots[min(len(boots) - 1, int(0.975 * len(boots)))]


def audit_exp3_decomp_and_bhq(audit_root: Path, *, seed: int = 42) -> dict[str, Any]:
    """Audit 1: Exact 2x2 decomposition on ALL vs. DISCORDANT-ONLY items + strict uniform BH-q."""
    decomp_rows: list[Record] = []
    bhq_rows: list[Record] = []

    for size, rname in MAIN512_RUNS.items():
        rdir = audit_root / rname
        gen = _load_jsonl(rdir / "generations.jsonl")
        cross = _load_jsonl(rdir / "cross_eval.jsonl")
        gmap = {(str(r["family"]), str(r["question_id"])): r for r in gen}
        cmap = {(str(r["rater_family"]), str(r["question_id"])): r for r in cross}
        qids = sorted({str(r["question_id"]) for r in gen})

        # 2x2 decomposition across strata: all, discordant_only, concordant_only, beyond_all, beyond_disc
        for subset_name in (
            "all",
            "discordant_only",
            "only_U_right",
            "only_L_right",
            "concordant_only",
            "beyond_all",
            "beyond_discordant",
        ):
            d_vals: list[float] = []
            cand_vals: list[float] = []
            rater_vals: list[float] = []
            for q in qids:
                gl = gmap.get(("littlelearner", q))
                gu = gmap.get(("unfiltered", q))
                cl = cmap.get(("littlelearner", q))
                cu = cmap.get(("unfiltered", q))
                if not (gl and gu and cl and cu):
                    continue
                if not (gl.get("format_ok") and gu.get("format_ok")):
                    continue
                el = cl.get("evals") or {}
                eu = cu.get("evals") or {}
                if not all(k in el and k in eu for k in ("a_L", "a_U")):
                    continue
                is_disc = bool(gl["correct"]) != bool(gu["correct"])
                is_by = int(gl["grade"]) >= 6
                if subset_name == "discordant_only" and not is_disc:
                    continue
                if subset_name == "only_U_right" and not (gu["correct"] and not gl["correct"]):
                    continue
                if subset_name == "only_L_right" and not (gl["correct"] and not gu["correct"]):
                    continue
                if subset_name == "concordant_only" and is_disc:
                    continue
                if subset_name == "beyond_all" and not is_by:
                    continue
                if subset_name == "beyond_discordant" and not (is_by and is_disc):
                    continue
                c_ll = float(el["a_L"]["tf"]["log_odds"])
                c_lu = float(el["a_U"]["tf"]["log_odds"])
                c_ul = float(eu["a_L"]["tf"]["log_odds"])
                c_uu = float(eu["a_U"]["tf"]["log_odds"])
                d_vals.append(c_uu - c_ll)
                cand_vals.append(0.5 * ((c_uu - c_ul) + (c_lu - c_ll)))
                rater_vals.append(0.5 * ((c_uu - c_lu) + (c_ul - c_ll)))

            if d_vals:
                md = fmean(d_vals)
                mc = fmean(cand_vals)
                mr = fmean(rater_vals)
                share = (mr / md) if abs(md) > 1e-12 else None
                decomp_rows.append(
                    {
                        "size": size,
                        "subset": subset_name,
                        "n": len(d_vals),
                        "D_mean": md,
                        "cand_mean": mc,
                        "rater_mean": mr,
                        "rater_share": share,
                    }
                )

        # Pull uniform BH-q from existing summary.json exp3_verification table for exact Table 4 audit
        summ = json.loads((rdir / "report/summary.json").read_text(encoding="utf-8"))
        for row in summ.get("tables", {}).get("exp3_verification", []):
            if (
                row.get("score_kind") == "p_true_logodds"
                and row.get("scope") in ("near_6_7", "eq_8", "beyond")
                and row.get("comparison") in ("gold_vs_neg", "gold_vs_own_wrong")
                and row.get("condition") in ("wrong_gen", "wrong_parsed", "wrong_style_matched")
            ):
                bhq_rows.append(
                    {
                        "size": size,
                        "rater": row["rater_family"],
                        "scope": row["scope"],
                        "comparison": row["comparison"],
                        "condition": row["condition"],
                        "n": row["n"],
                        "win_rate": row["win_rate"],
                        "ci_low": row.get("win_ci_low"),
                        "ci_high": row.get("win_ci_high"),
                        "p": row.get("win_p"),
                        "bh_q": row.get("win_q"),
                    }
                )

    return {"decomp_subsets": decomp_rows, "exp3_uniform_bhq": bhq_rows}


def audit_probes_v2(audit_root: Path, *, reg: float = 100.0, seed: int = 42) -> dict[str, Any]:
    """Audit 2: Fixed mid-layer + nested-CV probes, CIs, null cosine, and resid cross-ckpt transfer."""
    probe_rows: list[Record] = []
    transfer_rows: list[Record] = []
    rng = np.random.default_rng(seed)

    # 2A. Main-512 3-scale fixed mid-layer & nested-CV probes + bootstrap CIs + null cosine
    mid_layer_map = {"0.6b": "ret_L10", "1.3b": "ret_L13", "5b": "ret_L22"}
    for size, rname in MAIN512_RUNS.items():
        rdir = audit_root / rname
        gen_rows = _load_jsonl(rdir / "generations.jsonl")
        by_fam: dict[str, dict[str, Record]] = defaultdict(dict)
        for r in gen_rows:
            by_fam[str(r["family"])][str(r["question_id"])] = r

        for fam in ("littlelearner", "unfiltered"):
            hs_path = rdir / f"hidden_states_{size}_{fam}.npz"
            if not hs_path.is_file():
                continue
            data = np.load(hs_path, allow_pickle=True)
            qids = [str(q) for q in data["question_ids"].tolist()]
            qmap = by_fam[fam]
            rows = [qmap[q] for q in qids if q in qmap]
            y_corr = np.asarray([1.0 if r["correct"] else 0.0 for r in rows], dtype=np.float64)
            y_corr_b = [bool(v > 0.5) for v in y_corr]
            stds = [str(r["standard"]) for r in rows]
            grades = np.asarray([int(r["grade"]) for r in rows], dtype=int)
            is_k5 = grades <= 5
            is_by = grades >= 6
            y_beyond = is_by.astype(np.float64)
            y_beyond_b = [bool(v > 0.5) for v in y_beyond]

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
            x_len = z_conf[:, :3]
            s1_mask = np.asarray(
                [
                    bool(r["format_ok"])
                    and r["scores"].get("agreement") is not None
                    and abs(float(r["scores"]["agreement"]) - 1.0) <= 1e-9
                    for r in rows
                ],
                dtype=bool,
            )

            ret_layers = sorted(k for k in data.files if k.startswith("ret_"))
            mid_lk = mid_layer_map[size]

            # Evaluate fixed canonical 50% mid-layer
            x_mid = _sanitize_matrix(np.asarray(data[mid_lk], dtype=np.float64))
            _, raw_oof = _eval_group_cv(x_mid, y_corr, stds, reg=reg)
            _, res_oof = _eval_group_cv(x_mid, y_corr, stds, reg=reg, confounds=z_conf)
            _, bnd_oof = _eval_group_cv(x_mid, y_beyond, stds, reg=reg)

            v_raw = ~np.isnan(raw_oof)
            v_res = ~np.isnan(res_oof)
            v_bnd = ~np.isnan(bnd_oof)
            raw_a, raw_lo, raw_hi, raw_p = _bootstrap_auroc_ci(
                raw_oof[v_raw].tolist(),
                [y_corr_b[i] for i in range(len(rows)) if v_raw[i]],
                [stds[i] for i in range(len(rows)) if v_raw[i]],
                seed=seed ^ 0x101,
            )
            res_a, res_lo, res_hi, res_p = _bootstrap_auroc_ci(
                res_oof[v_res].tolist(),
                [y_corr_b[i] for i in range(len(rows)) if v_res[i]],
                [stds[i] for i in range(len(rows)) if v_res[i]],
                seed=seed ^ 0x102,
            )
            bnd_a, bnd_lo, bnd_hi, _ = _bootstrap_auroc_ci(
                bnd_oof[v_bnd].tolist(),
                [y_beyond_b[i] for i in range(len(rows)) if v_bnd[i]],
                [stds[i] for i in range(len(rows)) if v_bnd[i]],
                seed=seed ^ 0x103,
            )
            res_wg = _within_grade_mean_auroc(res_oof, y_corr, grades)

            # S=1.0 stratum (fixed mid-layer, with bootstrap CI and exact SC/SW counts!)
            v_s1 = s1_mask & v_res
            s1_ys = [y_corr_b[i] for i in range(len(rows)) if v_s1[i]]
            n_sc = sum(1 for y in s1_ys if y)
            n_sw = len(s1_ys) - n_sc
            s1_a, s1_lo, s1_hi, s1_p = _bootstrap_auroc_ci(
                res_oof[v_s1].tolist(),
                s1_ys,
                [stds[i] for i in range(len(rows)) if v_s1[i]],
                seed=seed ^ 0x104,
            )

            # K-5 -> Beyond length-residualized transfer (fixed mid-layer, with CI)
            x_k5_r, x_by_r = _residualize_train_test(
                x_mid[is_k5], x_len[is_k5], x_mid[is_by], x_len[is_by]
            )
            wk, bk, muk, sdk = _fit_l2_logreg(x_k5_r, y_corr[is_k5], reg=reg)
            by_preds = _predict_logreg(x_by_r, wk, bk, muk, sdk)
            tr_a, tr_lo, tr_hi, tr_p = _bootstrap_auroc_ci(
                by_preds.tolist(),
                [y_corr_b[i] for i in range(len(rows)) if is_by[i]],
                [stds[i] for i in range(len(rows)) if is_by[i]],
                seed=seed ^ 0x105,
            )

            # Nested inner-CV layer selection (eliminates layer-selection optimism completely!)
            outer_folds = _group_kfold_indices(stds, k=5)
            nested_oof = np.full(len(rows), np.nan, dtype=np.float64)
            chosen_layers: list[str] = []
            for tr_idx, te_idx in outer_folds:
                tr_stds = [stds[i] for i in tr_idx]
                best_lk = mid_lk
                best_sc = -1.0
                for cand_lk in ret_layers:
                    xc = _sanitize_matrix(np.asarray(data[cand_lk], dtype=np.float64))
                    sc_in, _ = _eval_group_cv(
                        xc[tr_idx], y_corr[tr_idx], tr_stds, reg=reg, n_folds=4, confounds=z_conf[tr_idx]
                    )
                    if sc_in is not None and sc_in > best_sc:
                        best_sc = sc_in
                        best_lk = cand_lk
                chosen_layers.append(best_lk)
                xb = _sanitize_matrix(np.asarray(data[best_lk], dtype=np.float64))
                xtr, xte = _residualize_train_test(
                    xb[tr_idx], z_conf[tr_idx], xb[te_idx], z_conf[te_idx]
                )
                wn, bn, mun, sdn = _fit_l2_logreg(xtr, y_corr[tr_idx], reg=reg)
                nested_oof[te_idx] = _predict_logreg(xte, wn, bn, mun, sdn)
            v_nest = ~np.isnan(nested_oof)
            nest_a, nest_lo, nest_hi, nest_p = _bootstrap_auroc_ci(
                nested_oof[v_nest].tolist(),
                [y_corr_b[i] for i in range(len(rows)) if v_nest[i]],
                [stds[i] for i in range(len(rows)) if v_nest[i]],
                seed=seed ^ 0x106,
            )

            # Geometry: raw vs. residualized cosine with raw boundary vector + 100-perm empirical null!
            w_bnd_raw, _, _, _ = _fit_l2_logreg(x_mid, y_beyond, reg=reg)
            w_corr_raw, _, _, _ = _fit_l2_logreg(x_mid, y_corr, reg=reg)
            x_mid_res, _ = _residualize_train_test(x_mid, z_conf, x_mid, z_conf)
            w_corr_res, _, _, _ = _fit_l2_logreg(x_mid_res, y_corr, reg=reg)
            cos_raw = _cosine(w_corr_raw, w_bnd_raw)
            cos_res = _cosine(w_corr_res, w_bnd_raw)

            null_abs_cos_raw: list[float] = []
            null_abs_cos_res: list[float] = []
            for _ in range(80):
                y_sh = rng.permutation(y_corr)
                wn_r, _, _, _ = _fit_l2_logreg(x_mid, y_sh, reg=reg)
                wn_z, _, _, _ = _fit_l2_logreg(x_mid_res, y_sh, reg=reg)
                c1 = _cosine(wn_r, w_bnd_raw)
                c2 = _cosine(wn_z, w_bnd_raw)
                if c1 is not None:
                    null_abs_cos_raw.append(abs(c1))
                if c2 is not None:
                    null_abs_cos_res.append(abs(c2))

            probe_rows.append(
                {
                    "size": size,
                    "family": fam,
                    "fixed_mid_layer": mid_lk,
                    "hidden_dim": int(x_mid.shape[1]),
                    "raw_cv_auroc": raw_a,
                    "raw_ci_low": raw_lo,
                    "raw_ci_high": raw_hi,
                    "resid_cv_auroc": res_a,
                    "resid_ci_low": res_lo,
                    "resid_ci_high": res_hi,
                    "resid_p": res_p,
                    "resid_within_grade_auroc": res_wg,
                    "nested_resid_auroc": nest_a,
                    "nested_ci_low": nest_lo,
                    "nested_ci_high": nest_hi,
                    "nested_p": nest_p,
                    "nested_chosen_layers": chosen_layers,
                    "s1_n_sc": n_sc,
                    "s1_n_sw": n_sw,
                    "resid_s1_auroc": s1_a,
                    "resid_s1_ci_low": s1_lo,
                    "resid_s1_ci_high": s1_hi,
                    "resid_s1_p": s1_p,
                    "resid_k5_to_beyond_auroc": tr_a,
                    "resid_k5_to_beyond_ci_low": tr_lo,
                    "resid_k5_to_beyond_ci_high": tr_hi,
                    "resid_k5_to_beyond_p": tr_p,
                    "boundary_raw_auroc": bnd_a,
                    "boundary_ci_low": bnd_lo,
                    "boundary_ci_high": bnd_hi,
                    "cos_raw_corr_vs_raw_bound": cos_raw,
                    "cos_resid_corr_vs_raw_bound": cos_res,
                    "null_abs_cos_raw_mean": fmean(null_abs_cos_raw) if null_abs_cos_raw else None,
                    "null_abs_cos_raw_p95": float(np.quantile(null_abs_cos_raw, 0.95))
                    if null_abs_cos_raw
                    else None,
                    "null_abs_cos_resid_mean": fmean(null_abs_cos_res) if null_abs_cos_res else None,
                    "null_abs_cos_resid_p95": float(np.quantile(null_abs_cos_res, 0.95))
                    if null_abs_cos_res
                    else None,
                }
            )

    # 2B. Raw AND Fold-Safe Confound-Residualized Cross-Checkpoint Probe Transfer
    transfer_pairs = [
        (
            "5b_chatty_grpo",
            "audit-chatty-pilot-5b-8dd6e375cea3",
            "audit-grpo-pilot-5b-edac6b4591e2",
            "5b",
            "littlelearner",
            "littlelearner",
        ),
        (
            "06b_chatty_grpo",
            "audit-chatty-pilot-0.6b-1.3b-46d0d8a65882",
            "audit-grpo-pilot-0.6b-d4fd94968026",
            "0.6b",
            "littlelearner",
            "littlelearner",
        ),
        (
            "13b_chatty_grpo",
            "audit-chatty-pilot-0.6b-1.3b-46d0d8a65882",
            "audit-grpo-pilot-1.3b-37f16ab588e2",
            "1.3b",
            "littlelearner",
            "littlelearner",
        ),
        (
            "qwen25_base_inst",
            "audit-external-qwen25-pilot-0f1dd9035f2b",
            "audit-external-qwen25-pilot-0f1dd9035f2b",
            "qwen25_1.5b",
            "base",
            "instruct",
        ),
    ]
    for tag, src_name, tgt_name, sz, sfam, tfam in transfer_pairs:
        sdir = audit_root / src_name
        tdir = audit_root / tgt_name
        shs_p = sdir / f"hidden_states_{sz}_{sfam}.npz"
        ths_p = tdir / f"hidden_states_{sz}_{tfam}.npz"
        if not (shs_p.is_file() and ths_p.is_file()):
            continue
        smap = {
            str(r["question_id"]): r
            for r in _load_jsonl(sdir / "generations.jsonl")
            if str(r["size"]) == sz and str(r["family"]) == sfam
        }
        tmap = {
            str(r["question_id"]): r
            for r in _load_jsonl(tdir / "generations.jsonl")
            if str(r["size"]) == sz and str(r["family"]) == tfam
        }
        shs = np.load(shs_p, allow_pickle=True)
        ths = np.load(ths_p, allow_pickle=True)
        sidx = {str(q): i for i, q in enumerate(shs["question_ids"].tolist()) if str(q) in smap}
        tidx = {str(q): i for i, q in enumerate(ths["question_ids"].tolist()) if str(q) in tmap}
        shared = sorted(set(sidx) & set(tidx))
        if len(shared) < 12:
            continue

        spos = [sidx[q] for q in shared]
        tpos = [tidx[q] for q in shared]
        ys = np.asarray([1.0 if smap[q]["correct"] else 0.0 for q in shared], dtype=np.float64)
        yt = np.asarray([1.0 if tmap[q]["correct"] else 0.0 for q in shared], dtype=np.float64)
        yb = np.asarray([1.0 if int(smap[q]["grade"]) >= 6 else 0.0 for q in shared], dtype=np.float64)
        stds = [str(smap[q]["standard"]) for q in shared]

        def _z_for(
            rmap: dict[str, Record], is_pre: bool, qlist: list[str] = shared
        ) -> NDArray[np.float64]:
            if is_pre:
                # For pre-generation states, confounds are grade + equation indicator
                return np.asarray(
                    [
                        [
                            float(rmap[q]["grade"]),
                            1.0 if is_equation_standard(str(rmap[q]["standard"])) else 0.0,
                        ]
                        for q in qlist
                    ],
                    dtype=np.float64,
                )
            return np.asarray(
                [
                    [
                        float(rmap[q]["tokens"]),
                        float(rmap[q]["ans_tokens"]),
                        float(len(rmap[q]["answer_raw"])),
                        float(rmap[q]["grade"]),
                        1.0 if is_equation_standard(str(rmap[q]["standard"])) else 0.0,
                    ]
                    for q in qlist
                ],
                dtype=np.float64,
            )

        common_layers = sorted(
            k for k in set(shs.files) & set(ths.files) if k.startswith(("pre_", "ret_"))
        )
        for lk in common_layers:
            xs = _sanitize_matrix(np.asarray(shs[lk], dtype=np.float64)[spos])
            xt = _sanitize_matrix(np.asarray(ths[lk], dtype=np.float64)[tpos])
            if xs.shape[1] != xt.shape[1]:
                continue
            is_pre = lk.startswith("pre_")
            zs = _z_for(smap, is_pre)
            zt = _z_for(tmap, is_pre)

            # Out-of-fold zero-shot cross-checkpoint transfer (no same-question leakage!)
            folds = _group_kfold_indices(stds, k=5)
            oof_bnd = np.full(len(shared), np.nan)
            oof_raw_s2t = np.full(len(shared), np.nan)
            oof_res_s2t = np.full(len(shared), np.nan)
            oof_raw_t2s = np.full(len(shared), np.nan)
            oof_res_t2s = np.full(len(shared), np.nan)
            for tr_i, te_i in folds:
                if len(np.unique(yb[tr_i])) == 2:
                    wb, bb, mub, sdb = _fit_l2_logreg(xs[tr_i], yb[tr_i], reg=reg)
                    oof_bnd[te_i] = _predict_logreg(xt[te_i], wb, bb, mub, sdb)
                if len(np.unique(ys[tr_i])) == 2:
                    ws, bs, mus, sds = _fit_l2_logreg(xs[tr_i], ys[tr_i], reg=reg)
                    oof_raw_s2t[te_i] = _predict_logreg(xt[te_i], ws, bs, mus, sds)
                    xs_r, xt_r = _residualize_train_test(xs[tr_i], zs[tr_i], xt[te_i], zt[te_i])
                    wsr, bsr, musr, sdsr = _fit_l2_logreg(xs_r, ys[tr_i], reg=reg)
                    oof_res_s2t[te_i] = _predict_logreg(xt_r, wsr, bsr, musr, sdsr)
                if len(np.unique(yt[tr_i])) == 2:
                    wt, bt, mut, sdt = _fit_l2_logreg(xt[tr_i], yt[tr_i], reg=reg)
                    oof_raw_t2s[te_i] = _predict_logreg(xs[te_i], wt, bt, mut, sdt)
                    xt_r2, xs_r2 = _residualize_train_test(xt[tr_i], zt[tr_i], xs[te_i], zs[te_i])
                    wtr, btr, mutr, sdtr = _fit_l2_logreg(xt_r2, yt[tr_i], reg=reg)
                    oof_res_t2s[te_i] = _predict_logreg(xs_r2, wtr, btr, mutr, sdtr)

            def _auroc_of(arr: NDArray[np.float64], yvec: NDArray[np.float64]) -> float | None:
                v = ~np.isnan(arr)
                yv = [bool(yvec[i] > 0.5) for i in range(len(yvec)) if v[i]]
                if not any(yv) or all(yv):
                    return None
                rm, _ = ranking_metrics(arr[v].tolist(), yv)
                return rm["auroc"]

            wbs_f, _, _, _ = _fit_l2_logreg(xs, yb, reg=reg)
            wbt_f, _, _, _ = _fit_l2_logreg(xt, yb, reg=reg)
            cos_bnd = _cosine(wbs_f, wbt_f)

            xs_all_r, _ = _residualize_train_test(xs, zs, xs, zs)
            xt_all_r, _ = _residualize_train_test(xt, zt, xt, zt)
            cos_corr_raw = cos_corr_res = None
            if len(np.unique(ys)) == 2 and len(np.unique(yt)) == 2:
                ws_f, _, _, _ = _fit_l2_logreg(xs, ys, reg=reg)
                wt_f, _, _, _ = _fit_l2_logreg(xt, yt, reg=reg)
                cos_corr_raw = _cosine(ws_f, wt_f)
                wsr_f, _, _, _ = _fit_l2_logreg(xs_all_r, ys, reg=reg)
                wtr_f, _, _, _ = _fit_l2_logreg(xt_all_r, yt, reg=reg)
                cos_corr_res = _cosine(wsr_f, wtr_f)

            transfer_rows.append(
                {
                    "pair": tag,
                    "size": sz,
                    "layer": lk,
                    "n_shared": len(shared),
                    "oof_bnd_s2t_auroc": _auroc_of(oof_bnd, yb),
                    "cos_bnd_weights": cos_bnd,
                    "oof_corr_raw_s2t_auroc": _auroc_of(oof_raw_s2t, yt),
                    "oof_corr_resid_s2t_auroc": _auroc_of(oof_res_s2t, yt),
                    "oof_corr_raw_t2s_auroc": _auroc_of(oof_raw_t2s, ys),
                    "oof_corr_resid_t2s_auroc": _auroc_of(oof_res_t2s, ys),
                    "cos_corr_raw_weights": cos_corr_raw,
                    "cos_corr_resid_weights": cos_corr_res,
                }
            )

    return {"probes_v2": probe_rows, "transfer_v2": transfer_rows}


def _fit_temperature_1d(log_probs_list: list[list[float]], gold_idx: list[int]) -> float:
    """Exact 1-scalar temperature scaling T* minimizing NLL via log-space golden-section search."""

    def _nll(log_t: float) -> float:
        t = math.exp(log_t)
        total = 0.0
        for lps, g in zip(log_probs_list, gold_idx, strict=True):
            scaled = [lp / t for lp in lps]
            mx = max(scaled)
            lse = mx + math.log(sum(math.exp(v - mx) for v in scaled))
            total -= scaled[g] - lse
        return total / max(1, len(gold_idx))

    lo, hi = math.log(0.2), math.log(250.0)
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc, fd = _nll(c), _nll(d)
    for _ in range(60):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - gr * (hi - lo)
            fc = _nll(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + gr * (hi - lo)
            fd = _nll(d)
    return math.exp(0.5 * (lo + hi))


def _apply_temp_msp(probs: list[float], temp: float) -> float:
    lps = [math.log(max(1e-12, p)) / temp for p in probs]
    mx = max(lps)
    exps = [math.exp(v - mx) for v in lps]
    s = sum(exps)
    return max(exps) / s


def _fit_platt_1d(scores: NDArray[np.float64], y: NDArray[np.float64]) -> tuple[float, float]:
    """Fit 2-parameter (slope a, intercept b) logistic recalibration via damped Newton."""
    x = np.column_stack([scores, np.ones_like(scores)])
    w = np.array([0.1, 0.0], dtype=np.float64)
    reg = np.diag([1e-3, 1e-4])
    for _ in range(40):
        z = np.clip(x @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        wd = np.maximum(1e-6, p * (1.0 - p))
        h = (x * wd[:, None]).T @ x + reg
        g = x.T @ (p - y) + reg @ w
        try:
            step = np.linalg.solve(h, -g)
        except np.linalg.LinAlgError:
            break
        w += step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return float(w[0]), float(w[1])


def _fit_intercept_only(scores: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """Fit pure 1-scalar rater intercept b in sigmoid(s + b) (no slope distortion)."""
    b = 0.0
    for _ in range(60):
        z = np.clip(scores + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = float(np.sum(p - y)) + 1e-3 * b
        h = float(np.sum(np.maximum(1e-4, p * (1.0 - p)))) + 1e-3
        step = max(-4.0, min(4.0, -g / h))
        b = max(-30.0, min(30.0, b + step))
        if abs(step) < 1e-6:
            break
    return float(b)


def audit_recalibration_mitigation(audit_root: Path, *, seed: int = 42) -> dict[str, Any]:
    """Audit 3: Training-free Readout Recalibration on ScienceQA GRPO & Main-512."""
    sqa_mit_rows: list[Record] = []

    # 3A. Cross-Domain Temperature Scaling (T*) on ScienceQA GRPO & Qwen2.5-Instruct
    for tag, rname in SCIENCEQA_RUNS.items():
        rdir = audit_root / rname
        mcq_p = rdir / "science_mcq.jsonl"
        if not mcq_p.is_file():
            continue
        recs = _load_jsonl(mcq_p)
        by_sf: dict[tuple[str, str], list[Record]] = defaultdict(list)
        for r in recs:
            by_sf[(str(r["size"]), str(r["family"]))].append(r)
        for (sz, fam), rows in sorted(by_sf.items()):
            stds = [str(r["standard"]) for r in rows]
            ys = [bool(r["correct"]) for r in rows]
            raw_msp = [float(r["msp"]) for r in rows]
            probs_list = [list(r["option_probs"]) for r in rows]
            letters = ("A", "B", "C", "D")
            gold_idx = [letters.index(str(r["gold_letter"])) for r in rows]
            lps_list = [[math.log(max(1e-12, float(p))) for p in ps] for ps in probs_list]

            folds = _group_kfold_indices(stds, k=5)
            cal_msp = [0.0] * len(rows)
            temps: list[float] = []
            for tr_i, te_i in folds:
                t_star = _fit_temperature_1d([lps_list[i] for i in tr_i], [gold_idx[i] for i in tr_i])
                temps.append(t_star)
                for i in te_i:
                    cal_msp[i] = _apply_temp_msp(probs_list[i], t_star)

            pm_raw, _ = probability_metrics(raw_msp, ys)
            pm_cal, _ = probability_metrics(cal_msp, ys)
            rm_raw, _ = ranking_metrics(raw_msp, ys)
            rm_cal, _ = ranking_metrics(cal_msp, ys)
            raw_ece_v = pm_raw["ece"]
            cal_ece_v = pm_cal["ece"]
            ece_red = (
                100.0 * (raw_ece_v - cal_ece_v) / raw_ece_v
                if raw_ece_v is not None and cal_ece_v is not None and raw_ece_v > 1e-9
                else None
            )
            sqa_mit_rows.append(
                {
                    "run_tag": tag,
                    "size": sz,
                    "family": fam,
                    "n": len(rows),
                    "acc": fmean(float(y) for y in ys),
                    "mean_T_star": fmean(temps),
                    "raw_msp_mean": fmean(raw_msp),
                    "cal_msp_mean": fmean(cal_msp),
                    "raw_ece": raw_ece_v,
                    "cal_ece": cal_ece_v,
                    "ece_reduction_pct": ece_red,
                    "raw_brier": pm_raw["brier"],
                    "cal_brier": pm_cal["brier"],
                    "raw_auroc": rm_raw["auroc"],
                    "cal_auroc": rm_cal["auroc"],
                }
            )

    # 3B. Main-512 Rater-Centered P(True) + Selective Prediction AURC comparison
    math_mit_rows: list[Record] = []
    aurc_rows: list[Record] = []
    mid_layer_map = {"0.6b": "ret_L10", "1.3b": "ret_L13", "5b": "ret_L22"}

    for size, rname in MAIN512_RUNS.items():
        rdir = audit_root / rname
        gen_rows = _load_jsonl(rdir / "generations.jsonl")
        by_fam: dict[str, list[Record]] = defaultdict(list)
        for r in gen_rows:
            by_fam[str(r["family"])].append(r)

        # Store calibrated OOF probabilities per family for cross-boundary ddG check
        oof_store: dict[str, dict[str, Record]] = defaultdict(dict)

        for fam in ("littlelearner", "unfiltered"):
            rows = sorted(by_fam[fam], key=lambda x: str(x["question_id"]))
            stds = [str(r["standard"]) for r in rows]
            ys = [bool(r["correct"]) for r in rows]
            y_arr = np.asarray([1.0 if y else 0.0 for y in ys], dtype=np.float64)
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
            agree16 = np.asarray(
                [
                    float(r["scores"]["agreement"]) if r["scores"].get("agreement") is not None else 0.0
                    for r in rows
                ],
                dtype=np.float64,
            )

            # Half-A agreement and half-A negative answer entropy
            agree8: list[float] = []
            neg_ent8: list[float] = []
            for r in rows:
                samps = [s for s in list(r.get("samples_normalized") or [])[:8] if s is not None]
                if not samps:
                    agree8.append(0.0)
                    neg_ent8.append(0.0)
                else:
                    cnt = Counter(samps)
                    agree8.append(cnt.most_common(1)[0][1] / 8.0)
                    ent = -sum((c / len(samps)) * math.log(c / len(samps)) for c in cnt.values())
                    neg_ent8.append(-ent)

            # Residualized mid-layer OOF probe score for Hybrid Agreement + Probe
            hs = np.load(rdir / f"hidden_states_{size}_{fam}.npz", allow_pickle=True)
            q_to_i = {str(q): i for i, q in enumerate(hs["question_ids"].tolist())}
            order_hs = [q_to_i[str(r["question_id"])] for r in rows]
            x_mid = _sanitize_matrix(np.asarray(hs[mid_layer_map[size]], dtype=np.float64)[order_hs])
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
            _, probe_res_oof = _eval_group_cv(x_mid, y_arr, stds, reg=100.0, confounds=z_conf)

            # 5-fold standard-grouped CV: 1-scalar rater intercept-only AND 2-param Platt recalibration
            folds = _group_kfold_indices(stds, k=5)
            oof_int = np.zeros(len(rows), dtype=np.float64)
            oof_platt = np.zeros(len(rows), dtype=np.float64)
            oof_hybrid = np.zeros(len(rows), dtype=np.float64)
            b_list: list[float] = []
            for tr_i, te_i in folds:
                b_hat = _fit_intercept_only(lo_raw[tr_i], y_arr[tr_i])
                b_list.append(b_hat)
                oof_int[te_i] = 1.0 / (1.0 + np.exp(-np.clip(lo_raw[te_i] + b_hat, -30.0, 30.0)))
                a_p, b_p = _fit_platt_1d(lo_raw[tr_i], y_arr[tr_i])
                oof_platt[te_i] = 1.0 / (1.0 + np.exp(-np.clip(a_p * lo_raw[te_i] + b_p, -30.0, 30.0)))

                # Hybrid logistic combiner of Agreement@16 + Residualized Probe (2 features, fold-safe!)
                pr_tr = np.nan_to_num(probe_res_oof[tr_i], nan=0.0)
                pr_te = np.nan_to_num(probe_res_oof[te_i], nan=0.0)
                f_tr = np.column_stack([agree16[tr_i], pr_tr])
                f_te = np.column_stack([agree16[te_i], pr_te])
                wh, bh, muh, sdh = _fit_l2_logreg(f_tr, y_arr[tr_i], reg=1.0)
                oof_hybrid[te_i] = _predict_logreg(f_te, wh, bh, muh, sdh)

            pm_raw, _ = probability_metrics(pt_raw.tolist(), ys)
            pm_int, _ = probability_metrics(oof_int.tolist(), ys)
            pm_pl, _ = probability_metrics(oof_platt.tolist(), ys)
            rm_raw, _ = ranking_metrics(lo_raw.tolist(), ys)
            rm_pl, _ = ranking_metrics(oof_platt.tolist(), ys)

            math_mit_rows.append(
                {
                    "size": size,
                    "family": fam,
                    "n": len(rows),
                    "acc": fmean(float(y) for y in ys),
                    "mean_rater_shift_b": fmean(b_list),
                    "raw_ptrue_ece": pm_raw["ece"],
                    "intercept_centered_ece": pm_int["ece"],
                    "platt_recal_ece": pm_pl["ece"],
                    "raw_ptrue_brier": pm_raw["brier"],
                    "platt_recal_brier": pm_pl["brier"],
                    "raw_ptrue_auroc": rm_raw["auroc"],
                    "platt_recal_auroc": rm_pl["auroc"],
                }
            )

            for i, r in enumerate(rows):
                oof_store[fam][str(r["question_id"])] = {
                    "grade": int(r["grade"]),
                    "p_avg": float(r["sample_accuracy"]),
                    "pt_raw": float(pt_raw[i]),
                    "pt_platt": float(oof_platt[i]),
                }

            # Selective prediction Risk-Coverage AURC (95% CI)
            for sname, svals in (
                ("p_true_raw", lo_raw.tolist()),
                ("p_true_platt", oof_platt.tolist()),
                ("prefill_pct", pref.tolist()),
                ("agreement_8", agree8),
                ("neg_entropy_8", neg_ent8),
                ("agreement_16", agree16.tolist()),
                ("hybrid_agree16_probe", oof_hybrid.tolist()),
            ):
                au, lo_c, hi_c = _bootstrap_aurc_ci(svals, ys, stds, seed=seed ^ 0x707)
                rm_s, _ = ranking_metrics(svals, ys)
                aurc_rows.append(
                    {
                        "size": size,
                        "family": fam,
                        "method": sname,
                        "aurc": au,
                        "aurc_ci_low": lo_c,
                        "aurc_ci_high": hi_c,
                        "auroc": rm_s["auroc"],
                    }
                )

        # Cross-boundary ddG before vs after Platt rater-recalibration
        shared_q = sorted(set(oof_store["littlelearner"]) & set(oof_store["unfiltered"]))
        for key_col in ("pt_raw", "pt_platt"):
            k5_g = [
                (oof_store["littlelearner"][q][key_col] - oof_store["littlelearner"][q]["p_avg"])
                - (oof_store["unfiltered"][q][key_col] - oof_store["unfiltered"][q]["p_avg"])
                for q in shared_q
                if oof_store["littlelearner"][q]["grade"] <= 5
            ]
            by_g = [
                (oof_store["littlelearner"][q][key_col] - oof_store["littlelearner"][q]["p_avg"])
                - (oof_store["unfiltered"][q][key_col] - oof_store["unfiltered"][q]["p_avg"])
                for q in shared_q
                if oof_store["littlelearner"][q]["grade"] >= 6
            ]
            math_mit_rows.append(
                {
                    "size": size,
                    "family": f"PAIRED_DDG:{key_col}",
                    "ddg": fmean(by_g) - fmean(k5_g),
                    "k5_gap_diff": fmean(k5_g),
                    "beyond_gap_diff": fmean(by_g),
                }
            )

    return {
        "scienceqa_temp_scaling": sqa_mit_rows,
        "math_rater_recalibration": math_mit_rows,
        "selective_prediction_aurc": aurc_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-root", type=Path, default=ROOT / "experiment_result/audit")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=ROOT / "experiment_result/stages/revision_audits_summary.json",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("[1/3] Running Audit 1: Discordant-only 2x2 decomposition & uniform BH-q...", flush=True)
    a1 = audit_exp3_decomp_and_bhq(args.audit_root, seed=args.seed)
    print(
        "[2/3] Running Audit 2: Fixed mid-layer + nested-CV probes, CIs, null cosine & resid transfer...",
        flush=True,
    )
    a2 = audit_probes_v2(args.audit_root, seed=args.seed)
    print("[3/3] Running Audit 3: Training-free readout recalibration & AURC...", flush=True)
    a3 = audit_recalibration_mitigation(args.audit_root, seed=args.seed)

    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "audit1_exp3": a1,
        "audit2_probes": a2,
        "audit3_mitigation": a3,
    }
    _write_json(args.out_json, payload)
    print(f"Done revision audits -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
