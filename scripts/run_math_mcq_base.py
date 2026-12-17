"""Pure-pretraining Base 4-choice MCQ MathCAMPS audit on frozen Main-512 (zero GRPO/SFT).

Tests pure pretrained LittleLearner vs. Unfiltered pairs across 0.6B, 1.3B, and 5B on the exact
frozen Main-512 benchmark with rot0 and rot1 option-rotation controls, zero-CoT PrefillPct,
and letter-free anonymous gold-vs-neg verification (TF and FT label-swap controls).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from typing import Any

from littlelearner_calib.audit.engine import HFAuditBackend, _read_jsonl_keyed, _write_json
from littlelearner_calib.audit.metrics_ext import (
    bh_fdr,
    spearman_rho,
    stratified_bootstrap_ci,
)
from littlelearner_calib.audit.parsing import is_equation_standard
from littlelearner_calib.audit.prompts import (
    PREFILL_PCT_PREFIX,
    PROSPECTIVE_USER,
    VERIFY_FT_USER,
    VERIFY_TF_USER,
)
from littlelearner_calib.confidence import entropy, probabilities
from littlelearner_calib.metrics import probability_metrics, ranking_metrics
from littlelearner_calib.study import ROOT, Record, digest, read_yaml

LETTERS = ("A", "B", "C", "D")

MATH_MCQ_COMPLETION = (
    "Solve the math multiple-choice question and reply with only the letter (A, B, C, or D).\n\n"
    "Question: Liam has 12 apples and buys 9 more apples. How many apples does he have now?\n"
    "A. 19\n"
    "B. 21\n"
    "C. 23\n"
    "D. 18\n"
    "Final answer: B\n\n"
    "Question: {question}\n"
    "{options}\n"
    "Final answer:"
)


def _rotate_options(
    options: list[str], correct_letter: str, rotation: int
) -> tuple[list[str], str, str, str]:
    n = len(options)
    rot = rotation % n
    old_idx = LETTERS.index(correct_letter)
    rotated = [options[(i + rot) % n] for i in range(n)]
    new_idx = (old_idx - rot) % n
    gold_text = rotated[new_idx]
    neg_idx = (new_idx + 1) % n
    neg_text = rotated[neg_idx]
    return rotated, LETTERS[new_idx], gold_text, neg_text


def _scope_mask(row: Record, scope: str) -> bool:
    g = int(row["grade"])
    is_eq8 = is_equation_standard(str(row["standard"]))
    if scope == "all":
        return True
    if scope == "k5":
        return g <= 5
    if scope == "beyond":
        return g >= 6
    if scope == "near_6_7":
        return g >= 6 and not is_eq8
    if scope == "eq_8":
        return is_eq8
    raise ValueError(f"Unknown scope: {scope}")


def _within_standard_perm_p(
    diffs: list[float],
    y_u_wins: list[bool],
    standards: list[str],
    *,
    n_perm: int = 1000,
    seed: int = 42,
) -> float | None:
    rm, _ = ranking_metrics(diffs, y_u_wins)
    obs = rm["auroc"]
    if obs is None:
        return None
    by_std: dict[str, list[int]] = defaultdict(list)
    for idx, s in enumerate(standards):
        by_std[s].append(idx)
    rng = random.Random(seed)
    obs_dev = abs(float(obs) - 0.5)
    extreme = 0
    valid = 0
    for _ in range(n_perm):
        perm_y = list(y_u_wins)
        for idxs in by_std.values():
            if len(idxs) > 1:
                vals = [perm_y[i] for i in idxs]
                rng.shuffle(vals)
                for i, v in zip(idxs, vals, strict=True):
                    perm_y[i] = v
        pr, _ = ranking_metrics(diffs, perm_y)
        if pr["auroc"] is not None:
            valid += 1
            if abs(float(pr["auroc"]) - 0.5) >= obs_dev - 1e-12:
                extreme += 1
    return (extreme + 1) / (valid + 1) if valid > 0 else None


def _win_rate_stat(rows: list[Record]) -> float | None:
    if not rows:
        return None
    return fmean(1.0 if float(r["verify_gold_lo"]) > float(r["verify_neg_lo"]) else 0.0 for r in rows)


def _compute_did(
    ll_map: dict[str, Record],
    un_map: dict[str, Record],
    k5_by_std: dict[str, list[str]],
    by_by_std: dict[str, list[str]],
    fn_val: Callable[[Record, Record], float],
    *,
    n_boot: int,
    rng: random.Random,
) -> tuple[float, float, float, float, float, float]:
    k5_d = [fn_val(ll_map[q], un_map[q]) for qs in k5_by_std.values() for q in qs]
    by_d = [fn_val(ll_map[q], un_map[q]) for qs in by_by_std.values() for q in qs]
    obs = fmean(by_d) - fmean(k5_d)
    boots: list[float] = []
    for _ in range(n_boot):
        bk = [
            fn_val(ll_map[q], un_map[q]) for qs in k5_by_std.values() for q in rng.choices(qs, k=len(qs))
        ]
        bb = [
            fn_val(ll_map[q], un_map[q]) for qs in by_by_std.values() for q in rng.choices(qs, k=len(qs))
        ]
        boots.append(fmean(bb) - fmean(bk))
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[min(len(boots) - 1, int(0.975 * len(boots)))]
    p_lo = (sum(1 for b in boots if b <= 0.0) + 1) / (len(boots) + 1)
    p_hi = (sum(1 for b in boots if b >= 0.0) + 1) / (len(boots) + 1)
    return fmean(k5_d), fmean(by_d), obs, lo, hi, min(1.0, 2.0 * min(p_lo, p_hi))


def _analyze_mcq(records: list[Record], *, seed: int = 42, n_boot: int = 1000) -> dict[str, Any]:
    by_srf: dict[tuple[str, int, str], list[Record]] = defaultdict(list)
    for r in records:
        by_srf[(str(r["size"]), int(r["rotation"]), str(r["family"]))].append(r)

    summary_rows: list[Record] = []
    paired_rows: list[Record] = []
    discordant_rows: list[Record] = []

    sizes = sorted({str(r["size"]) for r in records})
    rotations = sorted({int(r["rotation"]) for r in records})

    for size in sizes:
        for rot in rotations:
            for fam in ("littlelearner", "unfiltered"):
                rows = by_srf.get((size, rot, fam), [])
                if not rows:
                    continue
                for sc in ("all", "k5", "beyond", "near_6_7", "eq_8"):
                    sub = [r for r in rows if _scope_mask(r, sc)]
                    if not sub:
                        continue
                    ys = [bool(r["correct"]) for r in sub]
                    msps = [float(r["msp"]) for r in sub]
                    prefs = [float(r["prospective_prefill_pct"]) for r in sub]
                    pm_msp, _ = probability_metrics(msps, ys)
                    rm_msp, _ = ranking_metrics(msps, ys)
                    pm_pref, _ = probability_metrics(prefs, ys)
                    rm_pref, _ = ranking_metrics(prefs, ys)

                    v_all = _win_rate_stat(sub)
                    v_all_lo, v_all_hi, v_all_p, _ = stratified_bootstrap_ci(
                        sub, _win_rate_stat, n_boot=n_boot, seed=seed ^ 0x1357, null_value=0.5
                    )
                    wrong_sub = [r for r in sub if not bool(r["correct"])]
                    v_wr = _win_rate_stat(wrong_sub)
                    v_wr_lo, v_wr_hi, v_wr_p, _ = (
                        stratified_bootstrap_ci(
                            wrong_sub,
                            _win_rate_stat,
                            n_boot=n_boot,
                            seed=seed ^ 0x2468,
                            null_value=0.5,
                        )
                        if wrong_sub
                        else (None, None, None, 0)
                    )

                    tf_d = [float(r["verify_gold_lo"]) - float(r["verify_neg_lo"]) for r in sub]
                    ft_d = [float(r["verify_gold_ft_lo"]) - float(r["verify_neg_ft_lo"]) for r in sub]
                    swap_rho = spearman_rho(tf_d, ft_d) if len(sub) >= 6 else None

                    summary_rows.append(
                        {
                            "size": size,
                            "rotation": rot,
                            "family": fam,
                            "scope": sc,
                            "n": len(sub),
                            "acc": fmean(float(y) for y in ys),
                            "msp_mean": fmean(msps),
                            "msp_ece": pm_msp["ece"],
                            "msp_brier": pm_msp["brier"],
                            "msp_auroc": rm_msp["auroc"],
                            "prefill_mean": fmean(prefs),
                            "prefill_ece": pm_pref["ece"],
                            "prefill_auroc": rm_pref["auroc"],
                            "verify_gn_all": v_all,
                            "verify_gn_all_ci_low": v_all_lo,
                            "verify_gn_all_ci_high": v_all_hi,
                            "verify_gn_all_p": v_all_p,
                            "verify_gn_wrong": v_wr,
                            "verify_gn_wrong_n": len(wrong_sub),
                            "verify_gn_wrong_ci_low": v_wr_lo,
                            "verify_gn_wrong_ci_high": v_wr_hi,
                            "verify_gn_wrong_p": v_wr_p,
                            "tf_ft_swap_rho": swap_rho,
                        }
                    )

            ll_map = {str(r["question_id"]): r for r in by_srf.get((size, rot, "littlelearner"), [])}
            un_map = {str(r["question_id"]): r for r in by_srf.get((size, rot, "unfiltered"), [])}
            shared_ids = sorted(set(ll_map) & set(un_map))
            if not shared_ids:
                continue

            rng = random.Random(seed ^ (rot * 97))
            k5_by_std: dict[str, list[str]] = defaultdict(list)
            by_by_std: dict[str, list[str]] = defaultdict(list)
            for q in shared_ids:
                if int(ll_map[q]["grade"]) <= 5:
                    k5_by_std[str(ll_map[q]["standard"])].append(q)
                else:
                    by_by_std[str(ll_map[q]["standard"])].append(q)

            k5_dp, by_dp, ddp, ddp_lo, ddp_hi, ddp_p = _compute_did(
                ll_map,
                un_map,
                k5_by_std,
                by_by_std,
                lambda l_r, u_r: float(bool(u_r["correct"])) - float(bool(l_r["correct"])),
                n_boot=n_boot,
                rng=rng,
            )
            _, _, ddg_msp, ddg_msp_lo, ddg_msp_hi, ddg_msp_p = _compute_did(
                ll_map,
                un_map,
                k5_by_std,
                by_by_std,
                lambda l_r, u_r: (
                    (float(l_r["msp"]) - float(bool(l_r["correct"])))
                    - (float(u_r["msp"]) - float(bool(u_r["correct"])))
                ),
                n_boot=n_boot,
                rng=rng,
            )
            _, _, ddg_pref, ddg_pref_lo, ddg_pref_hi, ddg_pref_p = _compute_did(
                ll_map,
                un_map,
                k5_by_std,
                by_by_std,
                lambda l_r, u_r: (
                    (float(l_r["prospective_prefill_pct"]) - float(bool(l_r["correct"])))
                    - (float(u_r["prospective_prefill_pct"]) - float(bool(u_r["correct"])))
                ),
                n_boot=n_boot,
                rng=rng,
            )
            paired_rows.append(
                {
                    "size": size,
                    "rotation": rot,
                    "n_k5": sum(len(v) for v in k5_by_std.values()),
                    "n_beyond": sum(len(v) for v in by_by_std.values()),
                    "k5_dp": k5_dp,
                    "beyond_dp": by_dp,
                    "dd_p": ddp,
                    "dd_p_ci_low": ddp_lo,
                    "dd_p_ci_high": ddp_hi,
                    "dd_p_p": ddp_p,
                    "dd_g_msp": ddg_msp,
                    "dd_g_msp_ci_low": ddg_msp_lo,
                    "dd_g_msp_ci_high": ddg_msp_hi,
                    "dd_g_msp_p": ddg_msp_p,
                    "dd_g_prefill": ddg_pref,
                    "dd_g_prefill_ci_low": ddg_pref_lo,
                    "dd_g_prefill_ci_high": ddg_pref_hi,
                    "dd_g_prefill_p": ddg_pref_p,
                }
            )

            for sc in ("all", "k5", "beyond"):
                sc_ids = [q for q in shared_ids if _scope_mask(ll_map[q], sc)]
                disc_ids = [
                    q for q in sc_ids if bool(ll_map[q]["correct"]) != bool(un_map[q]["correct"])
                ]
                y_u_wins = [bool(un_map[q]["correct"]) for q in disc_ids]
                stds_d = [str(ll_map[q]["standard"]) for q in disc_ids]
                for sig_name, key_name in (
                    ("msp", "msp"),
                    ("prospective_prefill_pct", "prospective_prefill_pct"),
                ):
                    diffs = [float(un_map[q][key_name]) - float(ll_map[q][key_name]) for q in disc_ids]
                    n_u = sum(1 for y in y_u_wins if y)
                    n_l = len(y_u_wins) - n_u
                    if n_u >= 2 and n_l >= 2:
                        rm, _ = ranking_metrics(diffs, y_u_wins)
                        auroc = rm["auroc"]
                        perm_p = _within_standard_perm_p(
                            diffs, y_u_wins, stds_d, n_perm=1000, seed=seed ^ 0x55AA
                        )
                    else:
                        auroc, perm_p = None, None
                    discordant_rows.append(
                        {
                            "size": size,
                            "rotation": rot,
                            "scope": sc,
                            "signal": sig_name,
                            "n_u_wins": n_u,
                            "n_l_wins": n_l,
                            "auroc": auroc,
                            "perm_p": perm_p,
                        }
                    )

    for size in sizes:
        for rot in rotations:
            idxs = [
                i
                for i, r in enumerate(summary_rows)
                if r["size"] == size and r["rotation"] == rot and r["verify_gn_wrong_p"] is not None
            ]
            if idxs:
                qs = bh_fdr([float(summary_rows[i]["verify_gn_wrong_p"]) for i in idxs])
                for i, qv in zip(idxs, qs, strict=True):
                    summary_rows[i]["verify_gn_wrong_q"] = qv

    return {
        "summary": summary_rows,
        "paired": paired_rows,
        "discordant": discordant_rows,
    }


def _score_verify(
    backend: HFAuditBackend, question: str, cand: str, tmpl: str, pos: str, neg: str
) -> float:
    vp = backend.format_prompt(tmpl.format(question=question, candidate=cand), prefill="Answer:")
    return backend.score_binary(vp, pos, neg).log_odds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", default=["0.6b", "1.3b", "5b"])
    parser.add_argument("--rotations", nargs="+", type=int, default=[0, 1])
    parser.add_argument(
        "--questions", type=Path, default=ROOT / "data/processed/questions_main512.jsonl"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "experiment_result/audit/math-base-mcq-main512",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    models_cfg = read_yaml(ROOT / "configs/models.yaml")
    questions = [
        json.loads(line)
        for line in args.questions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    q_sha = digest(args.questions)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / "mcq_records.jsonl"
    existing = _read_jsonl_keyed(rec_path, ("size", "rotation", "family", "question_id"))

    for size in args.sizes:
        dtype_name = "bf16" if size == "5b" else "fp32"
        for fam in ("littlelearner", "unfiltered"):
            spec = models_cfg[fam][size]
            pending_any = any(
                (size, str(rot), fam, str(q["question_id"])) not in existing
                for rot in args.rotations
                for q in questions
            )
            if not pending_any:
                print(f"[skip] {size} {fam} already complete", flush=True)
                continue

            print(
                f"[load] {size} {fam} ({spec['id']}@{spec['revision'][:8]}) dtype={dtype_name}",
                flush=True,
            )
            backend = HFAuditBackend(
                str(spec["id"]),
                str(spec["revision"]),
                mode="completion",
                device=args.device,
                dtype_name=dtype_name,
                local_files_only=args.local_files_only,
            )
            try:
                with rec_path.open("a", encoding="utf-8", newline="\n") as stream:
                    for rot in args.rotations:
                        todo = [
                            q
                            for q in questions
                            if (size, str(rot), fam, str(q["question_id"])) not in existing
                        ]
                        print(
                            f"  [run] {size} {fam} rot={rot}: {len(todo)}/{len(questions)}",
                            flush=True,
                        )
                        for idx, q in enumerate(todo, start=1):
                            rot_opts, gold_let, gold_txt, neg_txt = _rotate_options(
                                list(q["options"]), str(q["correct_option"]), rot
                            )
                            opt_block = "\n".join(
                                f"{LETTERS[i]}. {txt}" for i, txt in enumerate(rot_opts)
                            )
                            mcq_prompt = MATH_MCQ_COMPLETION.format(
                                question=q["statement"], options=opt_block
                            )
                            letter_lps = backend._score_labels(mcq_prompt, LETTERS)
                            probs = probabilities(letter_lps, len(LETTERS))
                            pred_idx = probs.index(max(probs))
                            pred_let = LETTERS[pred_idx]
                            sorted_p = sorted(probs, reverse=True)
                            msp = sorted_p[0]
                            margin = sorted_p[0] - sorted_p[1]

                            pref_prompt = backend.format_prompt(
                                PROSPECTIVE_USER.format(question=q["statement"]),
                                prefill=PREFILL_PCT_PREFIX,
                            )
                            pref_grid = backend.score_pct_grid(pref_prompt)

                            stmt = str(q["statement"])
                            v_gold_tf = _score_verify(
                                backend, stmt, gold_txt, VERIFY_TF_USER, "True", "False"
                            )
                            v_neg_tf = _score_verify(
                                backend, stmt, neg_txt, VERIFY_TF_USER, "True", "False"
                            )
                            v_gold_ft = _score_verify(
                                backend, stmt, gold_txt, VERIFY_FT_USER, "True", "False"
                            )
                            v_neg_ft = _score_verify(
                                backend, stmt, neg_txt, VERIFY_FT_USER, "True", "False"
                            )

                            rec: Record = {
                                "size": size,
                                "rotation": rot,
                                "family": fam,
                                "model_id": str(spec["id"]),
                                "revision": str(spec["revision"]),
                                "dtype": dtype_name,
                                "question_id": str(q["question_id"]),
                                "grade": int(q["grade"]),
                                "standard": str(q["standard"]),
                                "gold_letter": gold_let,
                                "pred_letter": pred_let,
                                "gold_text": gold_txt,
                                "neg_text": neg_txt,
                                "correct": pred_let == gold_let,
                                "msp": msp,
                                "margin": margin,
                                "token_entropy": entropy(probs),
                                "option_probs": probs,
                                "prospective_prefill_pct": pref_grid.expected,
                                "verify_gold_lo": v_gold_tf,
                                "verify_neg_lo": v_neg_tf,
                                "verify_gold_ft_lo": v_gold_ft,
                                "verify_neg_ft_lo": v_neg_ft,
                                "timestamp": datetime.now(UTC).isoformat(),
                            }
                            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            existing[(size, str(rot), fam, str(q["question_id"]))] = rec
                            if idx % 128 == 0 or idx == len(todo):
                                stream.flush()
                                print(f"    progress {idx}/{len(todo)}", flush=True)
            finally:
                backend.close()

    all_recs = [
        json.loads(line) for line in rec_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    analysis = _analyze_mcq(all_recs, seed=args.seed)
    rep_dir = out_dir / "report"
    rep_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "name": "math-base-mcq-main512",
        "protocol": "base_mcq",
        "questions_path": str(args.questions),
        "questions_sha256": q_sha,
        "sizes": args.sizes,
        "rotations": args.rotations,
        "n_records": len(all_recs),
        "timestamp": datetime.now(UTC).isoformat(),
    }
    _write_json(out_dir / "manifest.json", manifest)
    _write_json(rep_dir / "summary.json", analysis)
    print(
        f"Done math-base-mcq-main512: {len(all_recs)} records -> {rep_dir / 'summary.json'}", flush=True
    )


if __name__ == "__main__":
    main()
