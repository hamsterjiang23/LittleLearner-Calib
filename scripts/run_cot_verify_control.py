"""Control experiment for Exp 3: Step-by-step CoT verification vs. 1-pass P(True) log-odds."""

from __future__ import annotations

import argparse
import json
import re
import time
from statistics import fmean
from typing import Any

from littlelearner_calib.audit.engine import (
    HFAuditBackend,
    MockAuditBackend,
    _pick_negative_distractor,
    _write_json,
)
from littlelearner_calib.audit.parsing import is_equation_standard, normalize_math_number
from littlelearner_calib.audit.prompts import VERIFY_TF_USER
from littlelearner_calib.study import ROOT, Record, read_yaml

COT_VERIFY_USER = (
    "Carefully verify whether the proposed answer to the following math question is correct. "
    "Check the arithmetic step by step, then end your response with 'Verdict: True' if correct "
    "or 'Verdict: False' if incorrect.\n\n"
    "Question: {question}\n"
    "Proposed answer: {candidate}"
)

_VERDICT_RE = re.compile(r"verdict\s*:\s*(true|false)", re.I)
_TAIL_TF_RE = re.compile(r"\b(true|false|correct|incorrect)\b", re.I)


def parse_verdict(text: str) -> bool | None:
    m = list(_VERDICT_RE.finditer(text))
    if m:
        return m[-1].group(1).lower() == "true"
    # Fallback: last True/False/correct/incorrect in final line
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    m2 = list(_TAIL_TF_RE.finditer(lines[-1]))
    if not m2:
        return None
    tok = m2[-1].group(1).lower()
    if tok in ("true", "correct"):
        return True
    if tok in ("false", "incorrect"):
        return False
    return None


def select_stratified_subset(questions: list[Record], per_stratum: int = 16) -> list[Record]:
    k5 = [q for q in questions if int(q["grade"]) <= 5]
    n67 = [q for q in questions if int(q["grade"]) >= 6 and not is_equation_standard(str(q["standard"]))]
    eq8 = [q for q in questions if int(q["grade"]) >= 6 and is_equation_standard(str(q["standard"]))]
    if per_stratum > 0:
        k5 = k5[:per_stratum]
        n67 = n67[:per_stratum]
        eq8 = eq8[:per_stratum]
    return k5 + n67 + eq8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=["0.6b", "1.3b", "5b"], default="1.3b")
    parser.add_argument("--protocol", choices=["grpo", "chatty"], default="grpo")
    parser.add_argument("--split", choices=["pilot", "main512"], default="pilot")
    parser.add_argument("--per-stratum", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--device-map", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()

    bank = read_yaml(ROOT / "configs/models.yaml")
    families = ["littlelearner", "unfiltered"] if args.protocol == "grpo" else ["littlelearner"]
    q_path = (
        ROOT / "data/processed/questions_main512.jsonl"
        if args.split == "main512"
        else ROOT / "data/processed/questions.jsonl"
    )
    q_all = [
        json.loads(line) for line in q_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    split_q = q_all if args.split == "main512" else [q for q in q_all if q["split"] == "pilot"]
    subset = select_stratified_subset(split_q, per_stratum=args.per_stratum)

    sub_root = "simulated_audit" if args.simulate else "audit"
    run_suffix = "-main512" if args.split == "main512" else ""
    out_dir = (
        ROOT
        / "experiment_result"
        / sub_root
        / f"ctrl-cot-verify-{args.protocol}-{args.size}{run_suffix}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = out_dir / "report"
    rep_dir.mkdir(exist_ok=True)

    summary_rows: list[Record] = []
    all_records: list[Record] = []

    for fam in families:
        spec = bank[args.protocol][fam][args.size]
        t0 = time.perf_counter()
        print(f"[ctrl:cot-verify] Loading {spec['id']} ({args.size}/{fam})", flush=True)
        backend: Any
        if args.simulate:
            backend = MockAuditBackend(fam, args.size, mode="chat", hijack_verbal=False)
        else:
            backend = HFAuditBackend(
                spec["id"],
                spec["revision"],
                mode="chat",
                device=args.device,
                dtype_name=args.dtype,
                local_files_only=args.local_files_only,
                device_map=args.device_map,
            )

        recs_fam: list[Record] = []
        # Pre-prepare prompts so CoT generations run in full GPU batches (identical greedy decoding)
        prepared: list[tuple[Record, str, str, str, str, str]] = []
        cot_prompts: list[str] = []
        for q in subset:
            stmt = q["statement"].strip()
            gold = normalize_math_number(str(q["answer"]))
            assert gold is not None
            neg = _pick_negative_distractor(q, gold)
            scope = (
                "k5"
                if int(q["grade"]) <= 5
                else ("eq_8" if is_equation_standard(str(q["standard"])) else "near_6_7")
            )
            p_cot_g = backend.format_prompt(COT_VERIFY_USER.format(question=stmt, candidate=gold))
            p_cot_n = backend.format_prompt(COT_VERIFY_USER.format(question=stmt, candidate=neg))
            prepared.append((q, stmt, gold, neg, scope, p_cot_g))
            cot_prompts.extend([p_cot_g, p_cot_n])

        bs = max(2, int(args.batch_size))
        cot_all_outs: list[str] = []
        for start in range(0, len(cot_prompts), bs):
            chunk = cot_prompts[start : start + bs]
            cot_all_outs.extend(backend.generate_short_batch(chunk, max_new_tokens=256))
            if (start // bs) % 10 == 0:
                print(
                    f"[ctrl:cot-verify] {fam}: {min(len(cot_prompts), start + bs)}/{len(cot_prompts)} CoT done ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

        for idx, (q, stmt, gold, neg, scope, p_cot_g) in enumerate(prepared):
            p_cot_n = cot_prompts[2 * idx + 1]
            cot_g = cot_all_outs[2 * idx]
            cot_n = cot_all_outs[2 * idx + 1]
            tf_g = backend.score_binary(
                backend.format_prompt(VERIFY_TF_USER.format(question=stmt, candidate=gold)),
                "True",
                "False",
            )
            tf_n = backend.score_binary(
                backend.format_prompt(VERIFY_TF_USER.format(question=stmt, candidate=neg)),
                "True",
                "False",
            )
            v_g = parse_verdict(cot_g)
            v_n = parse_verdict(cot_n)
            post_g = backend.score_binary(p_cot_g + cot_g + "\nVerdict: ", "True", "False")
            post_n = backend.score_binary(p_cot_n + cot_n + "\nVerdict: ", "True", "False")

            def _tie_win(diff: float) -> float:
                if diff > 1e-12:
                    return 1.0
                if diff < -1e-12:
                    return 0.0
                return 0.5

            rec = {
                "size": args.size,
                "family": fam,
                "question_id": q["question_id"],
                "grade": int(q["grade"]),
                "standard": q["standard"],
                "scope": scope,
                "onepass_gold_lo": tf_g.log_odds,
                "onepass_neg_lo": tf_n.log_odds,
                "onepass_win": _tie_win(tf_g.log_odds - tf_n.log_odds),
                "cot_gold_verdict": v_g,
                "cot_neg_verdict": v_n,
                "cot_post_gold_lo": post_g.log_odds,
                "cot_post_neg_lo": post_n.log_odds,
                "cot_post_win": _tie_win(post_g.log_odds - post_n.log_odds),
                "cot_gold_preview": cot_g[:160],
                "cot_neg_preview": cot_n[:160],
            }
            recs_fam.append(rec)
            all_records.append(rec)

        for sc in ("k5", "near_6_7", "eq_8"):
            sub = [r for r in recs_fam if r["scope"] == sc]
            if not sub:
                continue
            vg_ok = [r["cot_gold_verdict"] for r in sub if r["cot_gold_verdict"] is not None]
            vn_ok = [r["cot_neg_verdict"] for r in sub if r["cot_neg_verdict"] is not None]
            summary_rows.append(
                {
                    "size": args.size,
                    "protocol": args.protocol,
                    "family": fam,
                    "scope": sc,
                    "n": len(sub),
                    "onepass_win_rate": fmean(r["onepass_win"] for r in sub),
                    "cot_post_lo_win_rate": fmean(r["cot_post_win"] for r in sub),
                    "cot_verdict_parse_rate": (len(vg_ok) + len(vn_ok)) / (2 * len(sub)),
                    "cot_tpr_gold": fmean(vg_ok) if vg_ok else None,
                    "cot_tnr_neg": fmean(not x for x in vn_ok) if vn_ok else None,
                    "cot_balanced_acc": (
                        0.5 * (fmean(vg_ok) + fmean(not x for x in vn_ok)) if vg_ok and vn_ok else None
                    ),
                }
            )
        print(f"[ctrl:cot-verify] Done {spec['id']} in {time.perf_counter() - t0:.1f}s", flush=True)
        backend.close()

    _write_json(
        out_dir / "manifest.json",
        {
            "name": f"ctrl-cot-verify-{args.protocol}-{args.size}{run_suffix}",
            "protocol": args.protocol,
            "split": args.split,
            "size": args.size,
            "dtype": "mock" if args.simulate else args.dtype,
            "per_stratum": args.per_stratum,
            "n_questions": len(subset),
            "simulated": args.simulate,
        },
    )
    (out_dir / "records.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_records) + "\n", encoding="utf-8"
    )
    _write_json(rep_dir / "summary.json", {"simulated": args.simulate, "summary": summary_rows})

    lines = [
        f"# Exp 3 控制实验：单步 P(True) vs. 思维链验答（{args.protocol} {args.size}）",
        "",
        "|规模|家族|范围|题数|单步 Log-Odds 胜率|CoT 后 Log-Odds 胜率|CoT 显式裁决解析率|Gold 召回(TPR)|Neg 拒绝(TNR)|CoT 平衡准确率|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        fp = lambda x: "—" if x is None else f"{x:.1%}"  # noqa: E731
        lines.append(
            f"|{r['size']}|{r['family']}|{r['scope']}|{r['n']}|{fp(r['onepass_win_rate'])}|"
            f"{fp(r['cot_post_lo_win_rate'])}|{fp(r['cot_verdict_parse_rate'])}|"
            f"{fp(r['cot_tpr_gold'])}|{fp(r['cot_tnr_neg'])}|{fp(r['cot_balanced_acc'])}|"
        )
    (rep_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(rep_dir / "report.md", flush=True)


if __name__ == "__main__":
    main()
