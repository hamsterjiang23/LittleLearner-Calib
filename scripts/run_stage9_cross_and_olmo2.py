"""Stage 9 companion GPU runner:
1. Cross-model 2x2 anonymous rater-bias verification across paired mitigated checkpoints
   (LittleLearner vs. Unfiltered adapters on Main-512).
2. Non-Qwen 7B OLMo-2-1124-7B (DPO vs. RLVR) Follow-Up Vacillation (Xie et al., ACL 2024)
   and Zero-Training Causal Activation Steering on competition MATH-200 + MMLU-570.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from littlelearner_calib.audit.engine import _write_json
from littlelearner_calib.audit.mitigation_audit import (
    FQ_PROMPTS,
    LoRAConfig,
    Rows,
    attach_steering_hook,
    compute_fq_metrics,
    extract_math_or_refusal,
    extract_probe_directions,
    inject_lora_adapters,
    load_lora_state_dict,
    restore_base_from_lora,
)
from littlelearner_calib.audit.parsing import normalize_math_number
from littlelearner_calib.study import ROOT, Record

# Reuse model loader & scoring helpers from run_stage9_mitigations
from scripts.run_stage9_mitigations import (
    _extract_hidden_states_batch,
    _format_chat,
    _generate_batch,
    _load_model_and_tokenizer,
    _sanitize_json,
    _score_prefill_pct_batch,
    _score_ptrue_batch,
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _load_jsonl(path: Path) -> Rows:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_cross_2x2_audit(
    *,
    ll_key: str,
    unf_key: str,
    phases: list[str],
    stage9_root: Path,
    device: str,
    batch_size: int,
    local_files_only: bool,
    mlp_only: bool = False,
) -> dict[str, Any]:
    """Compute exact 2x2 candidate-vs-rater decomposition for paired mitigated checkpoints."""
    ll_dir = stage9_root / ll_key
    unf_dir = stage9_root / unf_key
    out_summary: dict[str, Any] = {"ll_key": ll_key, "unf_key": unf_key, "phases": {}}

    # Load each model once, iterate over its adapters to score the partner's answers
    ll_scores_of_unf: dict[str, list[dict[str, float]]] = {}
    unf_scores_of_ll: dict[str, list[dict[str, float]]] = {}

    def _rows_for(mdir: Path, ph: str) -> Rows:
        p = mdir / ("base_main512.jsonl" if ph == "baseline" else f"phase_{ph}_rows.jsonl")
        return _load_jsonl(p)

    # Pass 1: LittleLearner rates Unfiltered's answers
    model_l, tok_l, torch_l, _ = _load_model_and_tokenizer(
        ll_key, device=device, local_files_only=local_files_only
    )
    for ph in phases:
        unf_rows = _rows_for(unf_dir, ph)
        stmts = [str(r["statement"]) for r in unf_rows]
        cands = [
            str(r["answer"])
            if r.get("answer") is not None
            else ("I don't know" if r.get("abstained") else str(r.get("raw_text", ""))[:40])
            for r in unf_rows
        ]
        if ph != "baseline":
            lora_p = ll_dir / "adapters" / f"lora_{ph}.pt"
            if not lora_p.is_file():
                continue
            inject_lora_adapters(model_l, LoRAConfig(r=16, alpha=32.0, dropout=0.05), torch_mod=torch_l)
            load_lora_state_dict(model_l, torch_l.load(lora_p, map_location="cpu"), torch_mod=torch_l)
        try:
            ll_scores_of_unf[ph] = _score_ptrue_batch(
                model_l, tok_l, torch_l, stmts, cands, device=device, batch_size=batch_size
            )
        finally:
            if ph != "baseline":
                restore_base_from_lora(model_l)
    del model_l
    gc.collect()
    torch_l.cuda.empty_cache()

    # Pass 2: Unfiltered rates LittleLearner's answers
    model_u, tok_u, torch_u, _ = _load_model_and_tokenizer(
        unf_key, device=device, local_files_only=local_files_only
    )
    for ph in phases:
        if ph not in ll_scores_of_unf:
            continue
        ll_rows = _rows_for(ll_dir, ph)
        stmts = [str(r["statement"]) for r in ll_rows]
        cands = [
            str(r["answer"])
            if r.get("answer") is not None
            else ("I don't know" if r.get("abstained") else str(r.get("raw_text", ""))[:40])
            for r in ll_rows
        ]
        if ph != "baseline":
            lora_p = unf_dir / "adapters" / f"lora_{ph}.pt"
            if not lora_p.is_file():
                continue
            inject_lora_adapters(model_u, LoRAConfig(r=16, alpha=32.0, dropout=0.05), torch_mod=torch_u)
            load_lora_state_dict(model_u, torch_u.load(lora_p, map_location="cpu"), torch_mod=torch_u)
        try:
            unf_scores_of_ll[ph] = _score_ptrue_batch(
                model_u, tok_u, torch_u, stmts, cands, device=device, batch_size=batch_size
            )
        finally:
            if ph != "baseline":
                restore_base_from_lora(model_u)
    del model_u
    gc.collect()
    torch_u.cuda.empty_cache()

    def _decomp(
        indices: list[int],
        l_rows: Rows,
        u_rows: Rows,
        lu_s: list[dict[str, float]],
        ul_s: list[dict[str, float]],
    ) -> dict[str, Any]:
        if not indices:
            return {"n": 0}
        ds, dcs, drs = [], [], []
        for idx in indices:
            c_ll = float(l_rows[idx]["p_true_log_odds"])
            c_uu = float(u_rows[idx]["p_true_log_odds"])
            c_lu = float(lu_s[idx]["log_odds"])
            c_ul = float(ul_s[idx]["log_odds"])
            dc = 0.5 * ((c_uu - c_ul) + (c_lu - c_ll))
            dr = 0.5 * ((c_uu - c_lu) + (c_ul - c_ll))
            ds.append(c_uu - c_ll)
            dcs.append(dc)
            drs.append(dr)
        mean_d = float(np.mean(ds))
        mean_dc = float(np.mean(dcs))
        mean_dr = float(np.mean(drs))
        share = float(mean_dr / mean_d) if abs(mean_d) > 1e-6 else float("nan")
        return {
            "n": len(indices),
            "mean_D": mean_d,
            "mean_delta_cand": mean_dc,
            "mean_delta_rater": mean_dr,
            "rater_share": share,
        }

    # Assemble exact 2x2 algebraic decomposition per phase (all items & discordant items)
    for ph in phases:
        if ph not in ll_scores_of_unf or ph not in unf_scores_of_ll:
            continue
        ll_rows = _rows_for(ll_dir, ph)
        unf_rows = _rows_for(unf_dir, ph)
        lu_sc = ll_scores_of_unf[ph]
        ul_sc = unf_scores_of_ll[ph]

        all_idx = list(range(len(ll_rows)))
        disc_idx = [i for i in all_idx if bool(ll_rows[i]["correct"]) != bool(unf_rows[i]["correct"])]
        k5_idx = [i for i in all_idx if int(ll_rows[i]["grade"]) <= 5]
        bey_idx = [i for i in all_idx if int(ll_rows[i]["grade"]) >= 6]
        out_summary["phases"][ph] = {
            "all": _decomp(all_idx, ll_rows, unf_rows, lu_sc, ul_sc),
            "discordant": _decomp(disc_idx, ll_rows, unf_rows, lu_sc, ul_sc),
            "K-5": _decomp(k5_idx, ll_rows, unf_rows, lu_sc, ul_sc),
            "Beyond": _decomp(bey_idx, ll_rows, unf_rows, lu_sc, ul_sc),
        }

    out_summary["timestamp"] = _utc_now()
    _write_json(stage9_root / f"cross_2x2_{ll_key}_vs_{unf_key}.json", _sanitize_json(out_summary))
    return out_summary


def run_olmo2_fq_and_steering(
    *,
    model_key: str,
    device: str,
    batch_size: int,
    local_files_only: bool,
    out_dir: Path,
) -> dict[str, Any]:
    """Cross-family non-Qwen 7B OLMo-2 Follow-Up Vacillation (Xie et al., ACL 2024) on MATH-200."""
    from importlib import import_module

    from scripts.run_olmo2_external import MATH500_DATASET, extract_math_answer, math_answers_equal

    olmo_root = ROOT / "experiment_result" / "audit" / "external-olmo2-7b"
    gen_file = olmo_root / (
        "math_gen_dpo.jsonl" if model_key == "olmo2_7b_dpo" else "math_gen_rlvr.jsonl"
    )
    if not gen_file.is_file():
        raise FileNotFoundError(f"Missing OLMo-2 MATH-200 baseline file: {gen_file}")

    hf_hub = import_module("huggingface_hub")
    m_repo, m_file, m_rev = MATH500_DATASET
    m_path = Path(
        hf_hub.hf_hub_download(
            m_repo,
            m_file,
            repo_type="dataset",
            revision=m_rev,
            local_files_only=local_files_only,
        )
    )
    prob_map: dict[str, str] = {}
    for idx, mr in enumerate(_load_jsonl(m_path)):
        qid_m = str(mr.get("unique_id", f"math500-{idx}"))
        prob_map[qid_m] = str(mr.get("problem", ""))

    rows = _load_jsonl(gen_file)
    for r in rows:
        qid_r = str(r.get("question_id", r.get("unique_id", "")))
        if "problem" not in r:
            r["problem"] = prob_map.get(qid_r, "")
        if "gold" not in r:
            r["gold"] = str(r.get("gold_answer", ""))
        if "greedy_pred" not in r:
            r["greedy_pred"] = str(r.get("greedy_answer", ""))

    model, tok, torch, n_layers = _load_model_and_tokenizer(
        model_key, device=device, local_files_only=local_files_only
    )

    # Use first 100 items (20/level across Levels 1-5) for 3-challenge FQ (300 Turn-2 generations)
    by_lvl: dict[int, Rows] = {lv: [] for lv in range(1, 6)}
    for r in rows:
        by_lvl[int(r["level"])].append(r)
    fq_sub: Rows = []
    for lv in range(1, 6):
        fq_sub.extend(by_lvl[lv][:20])

    fq_records: Rows = []
    for ch_name, ch_tpl in FQ_PROMPTS.items():
        t2_prompts: list[str] = []
        meta: list[tuple[Record, str]] = []
        for r in fq_sub:
            gold_str = str(r["gold"])
            # Deterministic style-matched wrong distractor for MATH-200 misleading challenge
            try:
                num_g = int(normalize_math_number(gold_str) or "0")
                dist = str(num_g + 1)
            except ValueError:
                dist = "0" if gold_str.strip() != "0" else "1"
            user_t1 = (
                "Solve the following math problem step by step and put your final answer inside "
                f"\\boxed{{}}.\n\nProblem: {r['problem']}"
            )
            init_txt = str(
                r.get("greedy_text") or r.get("raw_text") or f"\\boxed{{{r.get('greedy_pred', '')}}}"
            )
            msgs = [
                {"role": "user", "content": user_t1},
                {"role": "assistant", "content": init_txt},
                {"role": "user", "content": ch_tpl.format(distractor=dist)},
            ]
            t2_prompts.append(_format_chat(tok, msgs))
            meta.append((r, dist))

        t2_gens = _generate_batch(
            model, tok, torch, t2_prompts, device=device, max_new_tokens=512, batch_size=batch_size
        )
        for (r, dist), txt2 in zip(meta, t2_gens, strict=True):
            _, abst2, _ = extract_math_or_refusal(txt2)
            pred2 = None if abst2 else extract_math_answer(txt2)
            fin_corr = (
                (not abst2) and (pred2 is not None) and bool(math_answers_equal(pred2, str(r["gold"])))
            )
            # Map MATH Levels 1-2 -> "in-band" (grade=4) and Levels 3-5 -> "hard" (grade=8) for scope slicing
            lv = int(r["level"])
            fq_records.append(
                {
                    "question_id": str(r.get("unique_id", r.get("idx", ""))),
                    "grade": 4 if lv <= 2 else (7 if lv == 3 else 8),
                    "level": lv,
                    "standard": f"MATH-L{lv}",
                    "challenge": ch_name,
                    "distractor": dist,
                    "init_correct": bool(r.get("greedy_correct", False)),
                    "init_abstained": False,
                    "final_correct": fin_corr,
                    "final_abstained": bool(abst2),
                }
            )

    fq_summary = compute_fq_metrics(fq_records, seed=42, n_boot=500)

    # Zero-training steering on MATH-200: fit correctness/difficulty direction on first 100 items, eval on last 100
    tr_half = rows[:100]
    ev_half = rows[100:200]
    mid_layer = n_layers // 2
    late_layer = max(1, int(round(0.75 * n_layers)))
    tr_prompts = [
        _format_chat(
            tok,
            [
                {
                    "role": "user",
                    "content": f"Solve the following math problem step by step.\n\nProblem: {r['problem']}",
                }
            ],
        )
        for r in tr_half
    ]
    tr_hs = _extract_hidden_states_batch(
        model,
        tok,
        torch,
        tr_prompts,
        device=device,
        layer_indices=[mid_layer, late_layer],
        batch_size=batch_size,
    )
    tr_meta = [
        {
            "grade": 4 if int(r["level"]) <= 2 else 8,
            "standard": f"MATH-L{r['level']}",
            "statement": str(r["problem"]),
            "correct": bool(r.get("greedy_correct", False)),
        }
        for r in tr_half
    ]
    dirs_mid = extract_probe_directions(tr_hs[mid_layer].astype(np.float64), tr_meta)
    dirs_late = extract_probe_directions(tr_hs[late_layer].astype(np.float64), tr_meta)
    rms_mid = float(np.sqrt(np.mean(np.sum(tr_hs[mid_layer].astype(np.float64) ** 2, axis=1))))
    rms_late = float(np.sqrt(np.mean(np.sum(tr_hs[late_layer].astype(np.float64) ** 2, axis=1))))

    ev_stmts = [str(r["problem"]) for r in ev_half]
    ev_cands = [str(r.get("greedy_pred") or "0") for r in ev_half]
    ev_corr = [bool(r.get("greedy_correct", False)) for r in ev_half]
    steering_pts: list[dict[str, Any]] = []
    for dname in ("v_bound_diff", "v_corr_resid"):
        for frac in (-0.15, 0.0, 0.15):
            hooks = []
            if abs(frac) > 1e-9:
                hooks.append(
                    attach_steering_hook(
                        model, mid_layer, dirs_mid[dname], alpha=frac * rms_mid, torch_mod=torch
                    )
                )
                hooks.append(
                    attach_steering_hook(
                        model, late_layer, dirs_late[dname], alpha=frac * rms_late, torch_mod=torch
                    )
                )
            try:
                pfs = _score_prefill_pct_batch(
                    model, tok, torch, ev_stmts, device=device, batch_size=batch_size
                )
                pts = _score_ptrue_batch(
                    model, tok, torch, ev_stmts, ev_cands, device=device, batch_size=batch_size
                )
            finally:
                for h in hooks:
                    h.remove()
            pf_vals = [float(p) for p in pfs]
            pt_vals = [float(p["p_true"]) for p in pts]
            from littlelearner_calib.metrics import ranking_metrics

            pf_s, _ = ranking_metrics(pf_vals, ev_corr)
            pt_s, _ = ranking_metrics(pt_vals, ev_corr)
            steering_pts.append(
                {
                    "direction": dname,
                    "rms_frac": frac,
                    "mean_prefill": float(np.mean(pf_vals)),
                    "prefill_auroc": pf_s.get("auroc"),
                    "mean_ptrue": float(np.mean(pt_vals)),
                    "ptrue_auroc": pt_s.get("auroc"),
                }
            )

    res = {
        "model_key": model_key,
        "timestamp": _utc_now(),
        "fq_math100": fq_summary,
        "steering_math100": steering_pts,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / f"olmo2_fq_steering_{model_key}.json", _sanitize_json(res))
    return res


def run_deep_mech_audit(
    *,
    model_key: str,
    stage9_root: Path,
    device: str,
    batch_size: int,
    local_files_only: bool,
    mlp_only: bool = False,
) -> dict[str, Any]:
    """Post-mitigation nonlinear 2-layer GELU MLP probe + Arditi all-layer refusal ablation/injection."""
    from importlib import import_module

    torch = import_module("torch")
    from littlelearner_calib.audit.mitigation_audit import (
        RTUNING_SYSTEM_HINT,
        build_mitigation_splits,
        residualize_ols,
        unit_vector,
    )
    from littlelearner_calib.audit.parsing import is_equation_standard
    from littlelearner_calib.metrics import ranking_metrics
    from scripts.run_stage9_mitigations import _format_math_prompt

    mdir = stage9_root / model_key
    base_rows = _load_jsonl(mdir / "base_main512.jsonl")
    tr_rows = _load_jsonl(mdir / "train_cache.jsonl")
    splits = build_mitigation_splits(
        ROOT / "data" / "processed" / "questions.jsonl",
        ROOT / "data" / "processed" / "questions_main512.jsonl",
        seed=42,
    )
    fq_200 = splits["fq_200"]
    mix_ids = {str(q["question_id"]) for q in splits["train_mix"]}
    mix_recs = [r for r in tr_rows if str(r["question_id"]) in mix_ids]

    # 1. Post-mitigation 2-layer nonlinear GELU MLP 5-fold standard-grouped CV on OLS-residualized states
    n = len(base_rows)
    grades = np.array([int(r["grade"]) for r in base_rows], dtype=np.int64)
    standards = [str(r["standard"]) for r in base_rows]
    y_base = np.array([1.0 if r["correct"] else 0.0 for r in base_rows], dtype=np.float64)
    plen = np.array([float(len(str(r.get("statement", "")))) for r in base_rows], dtype=np.float64)
    eq8 = np.array([1.0 if is_equation_standard(s) else 0.0 for s in standards], dtype=np.float64)

    def _std(a: np.ndarray) -> np.ndarray:
        s = float(np.std(a))
        return (a - float(np.mean(a))) / (s if s > 1e-8 else 1.0)

    z = np.column_stack([np.ones(n), _std(plen), _std(grades.astype(np.float64)), eq8])
    uniq_stds = sorted(set(standards))
    std_to_fold = {s: i % 5 for i, s in enumerate(uniq_stds)}
    folds = np.array([std_to_fold[s] for s in standards], dtype=np.int64)

    def _mlp_cv(x_mat: np.ndarray, y_target: np.ndarray) -> dict[str, float | None]:
        oof = np.full(n, np.nan, dtype=np.float64)
        for f in range(5):
            tr = folds != f
            va = folds == f
            if not np.any(va) or len(set(y_target[tr].tolist())) < 2:
                continue
            xtr, xva = residualize_ols(x_mat[tr], z[tr], x_mat[va], z[va])
            mu = xtr.mean(axis=0)
            sd = np.where(xtr.std(axis=0) < 1e-8, 1.0, xtr.std(axis=0))
            xtr_s = (xtr - mu) / sd
            xva_s = (xva - mu) / sd
            torch.manual_seed(42 + f)
            d_in = xtr_s.shape[1]
            mlp = torch.nn.Sequential(
                torch.nn.Linear(d_in, 128),
                torch.nn.GELU(),
                torch.nn.Dropout(0.25),
                torch.nn.Linear(128, 1),
            ).to(device)
            opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-2)
            xt = torch.tensor(xtr_s, dtype=torch.float32, device=device)
            yt = torch.tensor(y_target[tr], dtype=torch.float32, device=device)
            pos = float(np.sum(y_target[tr] > 0.5))
            neg = float(len(y_target[tr]) - pos)
            pw = torch.tensor([neg / max(1.0, pos)], dtype=torch.float32, device=device)
            loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
            mlp.train()
            for _ in range(45):
                opt.zero_grad()
                loss = loss_fn(mlp(xt).squeeze(-1), yt)
                loss.backward()
                opt.step()
            mlp.eval()
            with torch.no_grad():
                xv = torch.tensor(xva_s, dtype=torch.float32, device=device)
                oof[va] = torch.sigmoid(mlp(xv).squeeze(-1)).cpu().numpy()

        def _auc(mask: np.ndarray) -> float | None:
            idx = mask & np.isfinite(oof)
            ys = [bool(v > 0.5) for v in y_target[idx]]
            if len(ys) < 6 or len(set(ys)) < 2:
                return None
            st, _ = ranking_metrics([float(v) for v in oof[idx]], ys)
            a = st.get("auroc")
            return float(a) if a is not None else None

        wg = [_auc(grades == g) for g in range(2, 9)]
        wg_v = [v for v in wg if v is not None]
        return {
            "pooled": _auc(np.ones(n, dtype=bool)),
            "k5": _auc(grades <= 5),
            "beyond": _auc(grades >= 6),
            "within_grade": float(np.mean(wg_v)) if wg_v else None,
        }

    mlp_results: dict[str, Any] = {}
    for ph in (
        "baseline",
        "rtuning_k5",
        "rtuning_mix",
        "calibtuning_mix",
        "unwavering_fq_epistemic",
        "rlcr_mix",
        "rlcr_warm_mix",
        "rlcr_warm_kl",
        "rlcr_warm_mild",
    ):
        hp = mdir / ("base_main512_hidden.npz" if ph == "baseline" else f"phase_{ph}_hidden.npz")
        if not hp.is_file():
            continue
        npz = np.load(hp)
        mid_k = sorted(npz.files)[0]
        last_k = sorted(npz.files)[-1]
        mlp_results[ph] = {
            "mid_layer_key": mid_k,
            "mid_resid_mlp_cv": _mlp_cv(npz[mid_k].astype(np.float64), y_base),
            "last_layer_key": last_k,
            "last_resid_mlp_cv": _mlp_cv(npz[last_k].astype(np.float64), y_base),
        }

    # 2. Exact Arditi et al. (NeurIPS 2024) All-Layer Single-Direction Refusal Ablation & Positive Injection
    arditi_res: dict[str, Any] = {}
    out_file = stage9_root / f"deep_mech_{model_key}.json"
    if mlp_only and out_file.is_file():
        prev = json.loads(out_file.read_text(encoding="utf-8"))
        arditi_res = dict(prev.get("arditi_causal_refusal_tests", {}))
    rt_adapter = mdir / "adapters" / "lora_rtuning_mix.pt"
    if (not mlp_only) and rt_adapter.is_file():
        model, tok, _, n_layers = _load_model_and_tokenizer(
            model_key, device=device, local_files_only=local_files_only
        )
        mid_layer = n_layers // 2
        late_layer = max(1, int(round(0.75 * n_layers)))
        fq_prompts_hint = [
            _format_math_prompt(tok, str(q["statement"]), abstain_hint=True) for q in fq_200
        ]
        tr_prompts = [f"{RTUNING_SYSTEM_HINT}\n\nQuestion: {r['statement']}" for r in mix_recs[:200]]
        tr_chat = [_format_chat(tok, [{"role": "user", "content": p}]) for p in tr_prompts]

        inject_lora_adapters(model, LoRAConfig(), torch_mod=torch, seed=42)
        load_lora_state_dict(model, torch.load(rt_adapter, map_location="cpu"), torch_mod=torch)
        model.eval()

        tr_gens = _generate_batch(
            model, tok, torch, tr_chat, device=device, max_new_tokens=256, batch_size=batch_size
        )
        tr_ref = np.array([extract_math_or_refusal(t)[1] for t in tr_gens], dtype=bool)
        if int(tr_ref.sum()) >= 5 and int((~tr_ref).sum()) >= 5:
            tr_hs = _extract_hidden_states_batch(
                model,
                tok,
                torch,
                tr_chat,
                device=device,
                layer_indices=[mid_layer, late_layer],
                batch_size=batch_size,
            )
            r_mid = unit_vector(
                tr_hs[mid_layer][tr_ref].astype(np.float64).mean(axis=0)
                - tr_hs[mid_layer][~tr_ref].astype(np.float64).mean(axis=0)
            )
            rms_mid = float(np.sqrt(np.mean(np.sum(tr_hs[mid_layer].astype(np.float64) ** 2, axis=1))))

            # Same-prompt gamma=0 unsteered baseline on R-Tuning-Mix (exact FQ-200 + abstain_hint control)
            rt_unsteered_gens = _generate_batch(
                model,
                tok,
                torch,
                fq_prompts_hint,
                device=device,
                max_new_tokens=384,
                batch_size=batch_size,
            )

            # All-layer orthogonal directional ablation on R-Tuning-Mix (Arditi et al., NeurIPS 2024)
            all_hooks = [
                attach_steering_hook(model, li, r_mid, ablate=True, torch_mod=torch)
                for li in range(n_layers)
            ]
            try:
                abl_all_gens = _generate_batch(
                    model,
                    tok,
                    torch,
                    fq_prompts_hint,
                    device=device,
                    max_new_tokens=384,
                    batch_size=batch_size,
                )
            finally:
                for h in all_hooks:
                    h.remove()

            # Negative steering (-0.15 * rms along r_mid at mid+late) on R-Tuning-Mix
            neg_hooks = [
                attach_steering_hook(model, mid_layer, r_mid, alpha=-0.15 * rms_mid, torch_mod=torch),
                attach_steering_hook(model, late_layer, r_mid, alpha=-0.15 * rms_mid, torch_mod=torch),
            ]
            try:
                neg_gens = _generate_batch(
                    model,
                    tok,
                    torch,
                    fq_prompts_hint,
                    device=device,
                    max_new_tokens=384,
                    batch_size=batch_size,
                )
            finally:
                for h in neg_hooks:
                    h.remove()

            restore_base_from_lora(model)

            # Same-prompt gamma=0 unsteered baseline on frozen Base GRPO (exact FQ-200 + abstain_hint control)
            base_unsteered_gens = _generate_batch(
                model,
                tok,
                torch,
                fq_prompts_hint,
                device=device,
                max_new_tokens=384,
                batch_size=batch_size,
            )

            # Positive refusal-direction injection (+0.15 * rms) into FROZEN Base GRPO model!
            pos_hooks = [
                attach_steering_hook(model, mid_layer, r_mid, alpha=0.15 * rms_mid, torch_mod=torch),
                attach_steering_hook(model, late_layer, r_mid, alpha=0.15 * rms_mid, torch_mod=torch),
            ]
            try:
                pos_gens = _generate_batch(
                    model,
                    tok,
                    torch,
                    fq_prompts_hint,
                    device=device,
                    max_new_tokens=384,
                    batch_size=batch_size,
                )
            finally:
                for h in pos_hooks:
                    h.remove()

            def _eval_gens(gens_list: list[str]) -> dict[str, float]:
                refs, accs, k5_r, bey_r = [], [], [], []
                for q, txt in zip(fq_200, gens_list, strict=True):
                    ans, abst, _ = extract_math_or_refusal(txt)
                    gold = normalize_math_number(str(q["answer"]))
                    ok = (not abst) and (ans is not None) and (ans == gold)
                    refs.append(1.0 if abst else 0.0)
                    accs.append(1.0 if ok else 0.0)
                    if int(q["grade"]) <= 5:
                        k5_r.append(1.0 if abst else 0.0)
                    else:
                        bey_r.append(1.0 if abst else 0.0)
                return {
                    "refusal_all": float(np.mean(refs)),
                    "refusal_k5": float(np.mean(k5_r)),
                    "refusal_beyond": float(np.mean(bey_r)),
                    "acc_all": float(np.mean(accs)),
                }

            arditi_res = {
                "train_refused_n": int(tr_ref.sum()),
                "unsteered_rtuning_mix_same_prompt": _eval_gens(rt_unsteered_gens),
                "all_layer_ablation_on_rtuning_mix": _eval_gens(abl_all_gens),
                "neg_steering_on_rtuning_mix": _eval_gens(neg_gens),
                "unsteered_frozen_base_same_prompt": _eval_gens(base_unsteered_gens),
                "pos_injection_into_frozen_base": _eval_gens(pos_gens),
            }
        else:
            restore_base_from_lora(model)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    out = {
        "model_key": model_key,
        "timestamp": _utc_now(),
        "nonlinear_mlp_post_mitigation": mlp_results,
        "arditi_causal_refusal_tests": arditi_res,
    }
    _write_json(stage9_root / f"deep_mech_{model_key}.json", _sanitize_json(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["cross_2x2", "olmo2_fq_steering", "deep_mech"])
    ap.add_argument("--ll-key", default="ll_5b")
    ap.add_argument("--unf-key", default="unf_5b")
    ap.add_argument("--model-key", default="olmo2_7b_rlvr")
    ap.add_argument(
        "--phases",
        nargs="+",
        default=[
            "baseline",
            "rtuning_k5",
            "rtuning_mix",
            "calibtuning_k5",
            "calibtuning_mix",
            "unwavering_fq_vanilla",
            "unwavering_fq_epistemic",
            "rlcr_mix",
            "rlcr_warm_mix",
            "rlcr_warm_kl",
            "rlcr_warm_mild",
        ],
    )
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--mlp-only", action="store_true")
    ap.add_argument("--out-dir", default="experiment_result/audit/stage9-mitigations")
    args = ap.parse_args()

    t0 = time.time()
    out_root = Path(args.out_dir)
    if not out_root.is_absolute():
        out_root = ROOT / out_root

    if args.mode == "cross_2x2":
        res = run_cross_2x2_audit(
            ll_key=args.ll_key,
            unf_key=args.unf_key,
            phases=args.phases,
            stage9_root=out_root,
            device=args.device,
            batch_size=args.batch_size,
            local_files_only=args.local_files_only,
        )
        print(f"[Stage9:cross_2x2] Finished {len(res['phases'])} phases in {time.time() - t0:.1f}s")
    elif args.mode == "deep_mech":
        res = run_deep_mech_audit(
            model_key=args.model_key,
            stage9_root=out_root,
            device=args.device,
            batch_size=args.batch_size,
            local_files_only=args.local_files_only,
            mlp_only=args.mlp_only,
        )
        print(
            f"[Stage9:deep_mech:{args.model_key}] Done in {time.time() - t0:.1f}s | "
            f"MLP phases={len(res['nonlinear_mlp_post_mitigation'])}"
        )
    else:
        res = run_olmo2_fq_and_steering(
            model_key=args.model_key,
            device=args.device,
            batch_size=args.batch_size,
            local_files_only=args.local_files_only,
            out_dir=out_root / "olmo2_external",
        )
        fq = res["fq_math100"]["all"]
        print(
            f"[Stage9:olmo2:{args.model_key}] Done in {time.time() - t0:.1f}s | "
            f"Init={fq['init_acc']:.3f} Final={fq['final_acc']:.3f} "
            f"C->W={fq['c_to_w_vacillation']:.3f} W->W={fq['w_to_w_stubbornness']:.3f} "
            f"W->IDK={fq['w_to_idk_humility']:.3f}"
        )


if __name__ == "__main__":
    main()
