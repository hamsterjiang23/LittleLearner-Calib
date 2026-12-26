"""Compute-matched multi-sample P(True)@K/2 & Disjoint Answer-Entropy audit on frozen Main-512.

Eliminates the compute-unmatched critique in Experiment 2 by evaluating all baselines at the exact
same disjoint K/2 = 8 rollout budget on Main-512 across 0.6B, 1.3B, and 5B GRPO pairs:
  1. Disjoint greedy agreement@8 (half A; fraction of draws matching the greedy answer)
  1b. Disjoint modal share@8 (half A; share of the most frequent draw, ablation)
  2. Disjoint Neg-Answer-Entropy@8 (-H(p_A), exact numeric semantic entropy on half A)
  3. Compute-Matched Mean-P(True)@8 (frequency-weighted mean P(True) and log-odds over half A)
  4. Compute-Matched Majority-P(True)@8 (P(True) log-odds on half-A majority answer)
  5. Single-pass P(True), PrefillPct, and Answer Log-Prob (for direct comparison)
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from littlelearner_calib.audit.engine import HFAuditBackend, _read_jsonl_keyed, _write_json
from littlelearner_calib.audit.prompts import VERIFY_TF_USER
from littlelearner_calib.metrics import ranking_metrics
from littlelearner_calib.study import ROOT, Record, read_yaml

MAIN512_RUNS = {
    "0.6b": "audit-grpo-main512-0.6b-256794a1b2a8",
    "1.3b": "audit-grpo-main512-1.3b-9dafc8131eed",
    "5b": "audit-grpo-main512-5b-77271e42d136",
}


def _half_a_stats(
    samples: list[str | None], greedy: str | None
) -> tuple[float, float, float, str | None, dict[str, int]]:
    """Half-A statistics.

    Returns (greedy_agreement, modal_share, neg_entropy, majority_answer, counts).
    ``greedy_agreement`` matches the paper definition S_m(x): the fraction of the K/2
    stochastic draws that reproduce the greedy answer a_m(x). ``modal_share`` (the share of
    the most frequent draw, used as "Con@8" before v8.2) is kept as a separate ablation.
    """
    k = len(samples)
    half = k // 2
    half_a = [s for s in samples[:half] if s is not None]
    if not half_a:
        return 0.0, 0.0, 0.0, None, {}
    counts = Counter(half_a)
    maj_ans, maj_cnt = counts.most_common(1)[0]
    modal = maj_cnt / half
    greedy_agree = (
        sum(1 for s in samples[:half] if s is not None and s == greedy) / half
        if greedy is not None
        else 0.0
    )
    n_valid = len(half_a)
    ent = 0.0
    for c in counts.values():
        p = c / n_valid
        if p > 0:
            ent -= p * math.log(p)
    return greedy_agree, modal, -ent, maj_ans, dict(counts)


def _half_acc(samples: list[str | None], gold: str, start: int, end: int) -> float:
    sub = samples[start:end]
    if not sub:
        return 0.0
    return sum(1 for s in sub if s is not None and s == gold) / len(sub)


def _balanced_accuracy_zero(diffs: list[float], y_u: list[bool]) -> float | None:
    pos = [d for d, y in zip(diffs, y_u, strict=True) if y]
    neg = [d for d, y in zip(diffs, y_u, strict=True) if not y]
    if not pos or not neg:
        return None
    tpr = sum(1.0 if d > 1e-12 else (0.5 if abs(d) <= 1e-12 else 0.0) for d in pos) / len(pos)
    tnr = sum(1.0 if d < -1e-12 else (0.5 if abs(d) <= 1e-12 else 0.0) for d in neg) / len(neg)
    return 0.5 * (tpr + tnr)


def _within_standard_perm_p(
    diffs: list[float],
    y_u: list[bool],
    standards: list[str],
    *,
    n_perm: int = 1000,
    seed: int = 42,
) -> float | None:
    rm, _ = ranking_metrics(diffs, y_u)
    obs = rm["auroc"]
    if obs is None:
        return None
    by_std: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(standards):
        by_std[s].append(i)
    rng = random.Random(seed)
    obs_dev = abs(float(obs) - 0.5)
    extreme = 0
    valid = 0
    for _ in range(n_perm):
        perm_y = list(y_u)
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


def _split_sample_iv(
    dc_a: list[float],
    dp_a: list[float],
    dp_b: list[float],
    standards: list[str],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float | None]:
    def _est(idxs: list[int]) -> float | None:
        ca = np.asarray([dc_a[i] for i in idxs], dtype=float)
        pa = np.asarray([dp_a[i] for i in idxs], dtype=float)
        pb = np.asarray([dp_b[i] for i in idxs], dtype=float)
        if len(ca) < 4:
            return None
        cov_ab = float(np.cov(pa, pb, ddof=1)[0, 1])
        if abs(cov_ab) <= 1e-12:
            return None
        cov_cb = float(np.cov(ca, pb, ddof=1)[0, 1])
        return cov_cb / cov_ab

    all_idxs = list(range(len(dc_a)))
    obs = _est(all_idxs)
    if obs is None:
        return {"beta_iv": None, "ci_low": None, "ci_high": None}
    by_std: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(standards):
        by_std[s].append(i)
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        b_idx = [i for idxs in by_std.values() for i in rng.choices(idxs, k=len(idxs))]
        bv = _est(b_idx)
        if bv is not None and math.isfinite(bv):
            boots.append(bv)
    if not boots:
        return {"beta_iv": obs, "ci_low": None, "ci_high": None}
    boots.sort()
    return {
        "beta_iv": obs,
        "ci_low": boots[int(0.025 * len(boots))],
        "ci_high": boots[min(len(boots) - 1, int(0.975 * len(boots)))],
    }


def _analyze_compute_matched(
    gen_by_sf: dict[tuple[str, str], dict[str, Record]],
    score_map: dict[tuple[str, ...], Record],
    *,
    seed: int = 42,
    n_boot: int = 1000,
) -> dict[str, Any]:
    rows_out: list[Record] = []
    sizes = sorted({sz for sz, _ in gen_by_sf})

    for size in sizes:
        ll_map = gen_by_sf.get((size, "littlelearner"), {})
        un_map = gen_by_sf.get((size, "unfiltered"), {})
        shared = sorted(set(ll_map) & set(un_map))
        if not shared:
            continue

        per_q: dict[str, dict[str, dict[str, float | None]]] = {}
        for qid in shared:
            per_q[qid] = {}
            for fam, rmap in (("littlelearner", ll_map), ("unfiltered", un_map)):
                r = rmap[qid]
                samps = list(r.get("samples_normalized") or [])
                k = len(samps)
                half = k // 2
                gold = str(r["gold"])
                agree_a, modal_a, neg_ent_a, maj_a, cnt_a = _half_a_stats(
                    samps, None if r.get("answer") is None else str(r["answer"])
                )
                p_a = _half_acc(samps, gold, 0, half)
                p_b = _half_acc(samps, gold, half, k)

                mean_pt_a: float | None = None
                mean_lo_a: float | None = None
                maj_lo_a: float | None = None
                if cnt_a:
                    w_pt = 0.0
                    w_lo = 0.0
                    tot_w = 0
                    for cand, cnt in cnt_a.items():
                        rec = score_map.get((size, fam, qid, cand))
                        if rec is not None:
                            w_pt += cnt * float(rec["p_true"])
                            w_lo += cnt * float(rec["log_odds"])
                            tot_w += cnt
                    if tot_w > 0:
                        mean_pt_a = w_pt / tot_w
                        mean_lo_a = w_lo / tot_w
                    if maj_a is not None:
                        mrec = score_map.get((size, fam, qid, maj_a))
                        if mrec is not None:
                            maj_lo_a = float(mrec["log_odds"])

                scores = r.get("scores") or {}
                per_q[qid][fam] = {
                    "p_a": p_a,
                    "p_b": p_b,
                    "correct": 1.0 if bool(r["correct"]) else 0.0,
                    "agreement_half_a": agree_a,
                    "modal_share_half_a": modal_a,
                    "neg_entropy_half_a": neg_ent_a,
                    "mean_ptrue_half_a": mean_pt_a,
                    "mean_logodds_half_a": mean_lo_a,
                    "maj_logodds_half_a": maj_lo_a,
                    "single_ptrue_lo": scores.get("p_true_logodds"),
                    "single_prefill_pct": (r.get("prospective") or {}).get("prefill_pct"),
                }

        signals = (
            ("agreement_half_a", "K/2=8 rollouts"),
            ("modal_share_half_a", "K/2=8 rollouts"),
            ("neg_entropy_half_a", "K/2=8 rollouts"),
            ("mean_ptrue_half_a", "K/2=8 rollouts + P(True)"),
            ("mean_logodds_half_a", "K/2=8 rollouts + P(True)"),
            ("maj_logodds_half_a", "K/2=8 rollouts + P(True)"),
            ("single_ptrue_lo", "1-pass"),
            ("single_prefill_pct", "1-pass"),
        )

        for sc in ("all", "k5", "beyond"):
            sc_ids = [
                q
                for q in shared
                if sc == "all"
                or (sc == "k5" and int(ll_map[q]["grade"]) <= 5)
                or (sc == "beyond" and int(ll_map[q]["grade"]) >= 6)
            ]
            for sig, budget_label in signals:
                disc_ids = [
                    q
                    for q in sc_ids
                    if bool(ll_map[q]["correct"]) != bool(un_map[q]["correct"])
                    and per_q[q]["littlelearner"][sig] is not None
                    and per_q[q]["unfiltered"][sig] is not None
                ]
                diffs = [
                    float(per_q[q]["unfiltered"][sig]) - float(per_q[q]["littlelearner"][sig])  # type: ignore[arg-type]
                    for q in disc_ids
                ]
                y_u = [bool(un_map[q]["correct"]) for q in disc_ids]
                stds_d = [str(ll_map[q]["standard"]) for q in disc_ids]
                n_u = sum(1 for y in y_u if y)
                n_l = len(y_u) - n_u

                auroc = ci_lo = ci_hi = ba0 = perm_p = None
                if n_u >= 2 and n_l >= 2:
                    rm, _ = ranking_metrics(diffs, y_u)
                    auroc = rm["auroc"]
                    ba0 = _balanced_accuracy_zero(diffs, y_u)
                    perm_p = _within_standard_perm_p(diffs, y_u, stds_d, n_perm=1000, seed=seed ^ 0x3377)
                    by_std: dict[str, list[int]] = defaultdict(list)
                    for i, s in enumerate(stds_d):
                        by_std[s].append(i)
                    rng = random.Random(seed ^ 0x9911)
                    b_vals: list[float] = []
                    for _ in range(n_boot):
                        idx_b = [i for idxs in by_std.values() for i in rng.choices(idxs, k=len(idxs))]
                        yb = [y_u[i] for i in idx_b]
                        if any(yb) and not all(yb):
                            rb, _ = ranking_metrics([diffs[i] for i in idx_b], yb)
                            if rb["auroc"] is not None:
                                b_vals.append(float(rb["auroc"]))
                    if b_vals:
                        b_vals.sort()
                        ci_lo = b_vals[int(0.025 * len(b_vals))]
                        ci_hi = b_vals[min(len(b_vals) - 1, int(0.975 * len(b_vals)))]

                iv_ids = [
                    q
                    for q in sc_ids
                    if per_q[q]["littlelearner"][sig] is not None
                    and per_q[q]["unfiltered"][sig] is not None
                ]
                dc_a = [
                    float(per_q[q]["unfiltered"][sig]) - float(per_q[q]["littlelearner"][sig])  # type: ignore[arg-type]
                    for q in iv_ids
                ]
                dp_a = [
                    float(per_q[q]["unfiltered"]["p_a"]) - float(per_q[q]["littlelearner"]["p_a"])  # type: ignore[arg-type]
                    for q in iv_ids
                ]
                dp_b = [
                    float(per_q[q]["unfiltered"]["p_b"]) - float(per_q[q]["littlelearner"]["p_b"])  # type: ignore[arg-type]
                    for q in iv_ids
                ]
                stds_iv = [str(ll_map[q]["standard"]) for q in iv_ids]
                iv_res = _split_sample_iv(dc_a, dp_a, dp_b, stds_iv, n_boot=n_boot, seed=seed)

                wm_aurocs: dict[str, float | None] = {}
                for fam in ("littlelearner", "unfiltered"):
                    v_ids = [q for q in sc_ids if per_q[q][fam][sig] is not None]
                    ys = [bool(per_q[q][fam]["correct"]) for q in v_ids]
                    if any(ys) and not all(ys):
                        rm_w, _ = ranking_metrics(
                            [float(per_q[q][fam][sig]) for q in v_ids],  # type: ignore[arg-type]
                            ys,
                        )
                        wm_aurocs[fam] = rm_w["auroc"]
                    else:
                        wm_aurocs[fam] = None

                rows_out.append(
                    {
                        "size": size,
                        "scope": sc,
                        "signal": sig,
                        "budget": budget_label,
                        "n_u_wins": n_u,
                        "n_l_wins": n_l,
                        "disc_auroc": auroc,
                        "disc_ci_low": ci_lo,
                        "disc_ci_high": ci_hi,
                        "ba0": ba0,
                        "perm_p": perm_p,
                        "beta_iv": iv_res.get("beta_iv"),
                        "beta_iv_ci_low": iv_res.get("ci_low"),
                        "beta_iv_ci_high": iv_res.get("ci_high"),
                        "ll_within_auroc": wm_aurocs["littlelearner"],
                        "unf_within_auroc": wm_aurocs["unfiltered"],
                    }
                )

    return {"compute_matched": rows_out}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", default=["0.6b", "1.3b", "5b"])
    parser.add_argument("--audit-root", type=Path, default=ROOT / "experiment_result/audit")
    parser.add_argument(
        "--questions", type=Path, default=ROOT / "data/processed/questions_main512.jsonl"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "experiment_result/audit/ctrl-multisample-ptrue-main512",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    models_cfg = read_yaml(ROOT / "configs/models.yaml")
    q_stmt = {
        str(r["question_id"]): str(r["statement"])
        for r in (
            json.loads(line)
            for line in args.questions.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }

    gen_by_sf: dict[tuple[str, str], dict[str, Record]] = {}
    for size in args.sizes:
        rdir = args.audit_root / MAIN512_RUNS[size]
        for line in (rdir / "generations.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            gen_by_sf.setdefault((str(rec["size"]), str(rec["family"])), {})[str(rec["question_id"])] = (
                rec
            )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    score_path = out_dir / "multisample_ptrue.jsonl"
    existing = _read_jsonl_keyed(score_path, ("size", "family", "question_id", "candidate"))

    for size in args.sizes:
        dtype_name = "bf16" if size == "5b" else "fp32"
        for fam in ("littlelearner", "unfiltered"):
            gmap = gen_by_sf.get((size, fam), {})
            todo_pairs: list[tuple[str, str]] = []
            for qid, r in sorted(gmap.items()):
                samps = list(r.get("samples_normalized") or [])
                half = len(samps) // 2
                for cand in sorted({str(s) for s in samps[:half] if s is not None}):
                    if (size, fam, qid, cand) not in existing:
                        todo_pairs.append((qid, cand))

            if not todo_pairs:
                print(f"[skip] {size} {fam} multi-sample P(True) already complete", flush=True)
                continue

            spec = models_cfg["grpo"][fam][size]
            print(
                f"[load] {size} {fam} ({spec['id']}@{spec['revision'][:8]}): {len(todo_pairs)} unique half-A candidates",
                flush=True,
            )
            backend = HFAuditBackend(
                str(spec["id"]),
                str(spec["revision"]),
                mode="chat",
                device=args.device,
                dtype_name=dtype_name,
                local_files_only=args.local_files_only,
            )
            try:
                with score_path.open("a", encoding="utf-8", newline="\n") as stream:
                    for idx, (qid, cand) in enumerate(todo_pairs, start=1):
                        vp = backend.format_prompt(
                            VERIFY_TF_USER.format(question=q_stmt[qid], candidate=cand)
                        )
                        sc = backend.score_binary(vp, "True", "False")
                        rec: Record = {
                            "size": size,
                            "family": fam,
                            "question_id": qid,
                            "candidate": cand,
                            "p_true": sc.p_pos,
                            "log_odds": sc.log_odds,
                            "timestamp": datetime.now(UTC).isoformat(),
                        }
                        stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        existing[(size, fam, qid, cand)] = rec
                        if idx % 200 == 0 or idx == len(todo_pairs):
                            stream.flush()
                            print(f"    progress {idx}/{len(todo_pairs)}", flush=True)
            finally:
                backend.close()

    analysis = _analyze_compute_matched(gen_by_sf, existing, seed=args.seed)
    rep_dir = out_dir / "report"
    rep_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        out_dir / "manifest.json",
        {
            "name": "ctrl-multisample-ptrue-main512",
            "sizes": args.sizes,
            "n_scored_candidates": len(existing),
            "timestamp": datetime.now(UTC).isoformat(),
        },
    )
    _write_json(rep_dir / "summary.json", analysis)
    print(f"Done ctrl-multisample-ptrue-main512 -> {rep_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
