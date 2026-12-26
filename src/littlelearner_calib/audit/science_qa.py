"""Experiment 6A: Non-math grade-stratified ScienceQA dataset builder & confidence/verification engine."""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from typing import Any
from urllib.request import urlopen

from littlelearner_calib.audit.engine import (
    AuditBackend,
    HFAuditBackend,
    MockAuditBackend,
    _read_jsonl_keyed,
    _save_hidden_npz,
    _write_json,
)
from littlelearner_calib.audit.metrics_ext import (
    bh_fdr,
    kendall_tau_b,
    spearman_rho,
    stratified_bootstrap_ci,
)
from littlelearner_calib.audit.parsing import is_instruction_hijack, parse_verbal_percentage
from littlelearner_calib.audit.probes import run_science_probe_suite
from littlelearner_calib.audit.prompts import (
    PREFILL_PCT_PREFIX,
    PROSPECTIVE_NEUTRAL_USER,
    RETRO_VERBAL_0SHOT_NEUTRAL_USER,
)
from littlelearner_calib.confidence import entropy, probabilities
from littlelearner_calib.metrics import probability_metrics, ranking_metrics
from littlelearner_calib.study import ROOT, Record, digest, fingerprint, read_yaml

PROBLEMS_URL = "https://raw.githubusercontent.com/lupantech/ScienceQA/main/data/scienceqa/problems.json"
SPLITS_URL = "https://raw.githubusercontent.com/lupantech/ScienceQA/main/data/scienceqa/pid_splits.json"
LETTERS = ("A", "B", "C", "D")

SCIENCE_MCQ_COMPLETION = (
    "Answer the science multiple-choice question with only the letter (A, B, C, or D).\n\n"
    "Question: Which of the following is a solid at room temperature?\n"
    "A. Water\n"
    "B. Iron\n"
    "C. Oxygen\n"
    "Final answer: B\n\n"
    "Question: {question}\n"
    "{options}\n"
    "Final answer:"
)

SCIENCE_MCQ_CHAT = (
    "Answer the science multiple-choice question with ONLY the letter (A, B, C, or D).\n\n"
    "Question: {question}\n"
    "{options}"
)

SCIENCE_VERIFY_TF = (
    "Is the proposed answer to the following science question correct? "
    "Answer with only True or False.\n\n"
    "Question: {question}\n"
    "Proposed answer: {candidate}"
)

SCIENCE_VERIFY_FT = (
    "Is the proposed answer to the following science question correct? "
    "Answer with only False or True.\n\n"
    "Question: {question}\n"
    "Proposed answer: {candidate}"
)


def _rank(seed: int, *parts: str) -> bytes:
    return sha256("\0".join([str(seed), *parts]).encode()).digest()


def prepare_scienceqa(
    data_dir: Path,
    *,
    subject: str = "natural science",
    max_per_grade: int = 80,
    seed: int = 42,
) -> dict[str, Any]:
    """Download/cache pure-text ScienceQA natural science test items stratified by grade (2-8)."""
    raw_dir = data_dir / "raw/scienceqa"
    raw_dir.mkdir(parents=True, exist_ok=True)
    p_path = raw_dir / "problems.json"
    s_path = raw_dir / "pid_splits.json"
    if not p_path.is_file():
        p_path.write_bytes(urlopen(PROBLEMS_URL, timeout=60).read())
    if not s_path.is_file():
        s_path.write_bytes(urlopen(SPLITS_URL, timeout=30).read())

    problems = json.loads(p_path.read_text(encoding="utf-8"))
    splits = json.loads(s_path.read_text(encoding="utf-8"))

    by_grade: dict[int, list[Record]] = defaultdict(list)
    for pid in splits["test"]:
        item = problems[pid]
        if item.get("image") is not None:
            continue
        if subject != "all" and item.get("subject") != subject:
            continue
        choices = item.get("choices", [])
        if not (2 <= len(choices) <= 4):
            continue
        grade_str = str(item.get("grade", ""))
        if not grade_str.startswith("grade"):
            continue
        grade = int(grade_str.replace("grade", ""))
        hint = str(item.get("hint") or "").strip()
        q_text = str(item["question"]).strip()
        full_q = f"{hint}\n{q_text}" if hint else q_text
        ans_idx = int(item["answer"])
        if not (0 <= ans_idx < len(choices)):
            continue
        by_grade[grade].append(
            {
                "question_id": f"sqa-{pid}",
                "grade": grade,
                "subject": str(item["subject"]),
                "standard": f"g{grade}.{item.get('topic', 'general')}",
                "statement": full_q,
                "choices": [str(c).strip() for c in choices],
                "answer_index": ans_idx,
                "answer_letter": LETTERS[ans_idx],
                "answer_text": str(choices[ans_idx]).strip(),
            }
        )

    selected: list[Record] = []
    for _grade, rows in sorted(by_grade.items()):
        ordered = sorted(rows, key=lambda r: _rank(seed, r["question_id"]))
        selected.extend(ordered[:max_per_grade])

    out_dir = data_dir / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected).encode("utf-8")
    q_path = out_dir / "scienceqa_nat.jsonl"
    q_path.write_bytes(payload)
    manifest: dict[str, Any] = {
        "source_problems_url": PROBLEMS_URL,
        "problems_sha256": digest(p_path),
        "splits_sha256": digest(s_path),
        "subject": subject,
        "max_per_grade": max_per_grade,
        "seed": seed,
        "count": len(selected),
        "grades": dict(sorted(Counter(str(r["grade"]) for r in selected).items())),
        "n_choices": dict(sorted(Counter(str(len(r["choices"])) for r in selected).items())),
        "questions_sha256": sha256(payload).hexdigest(),
    }
    _write_json(out_dir / "scienceqa_manifest.json", manifest)
    return manifest


def _tie_win(diff: float) -> float:
    if diff > 1e-12:
        return 1.0
    if diff < -1e-12:
        return 0.0
    return 0.5


def run_science_audit(
    config_path: Path,
    *,
    simulated: bool = False,
    device: str = "cuda",
    dtype_override: str | None = None,
    local_files_only: bool = False,
    save_hidden_states: bool = True,
    device_map: str | None = None,
) -> Path:
    """Evaluate paired Base / Chatty / GRPO / External models on grade-stratified ScienceQA."""
    cfg = read_yaml(config_path)
    bank = read_yaml(ROOT / "configs/models.yaml")
    protocol = str(cfg["protocol"])  # "base", "grpo", "chatty", "external"
    sizes = [str(s) for s in cfg["sizes"]]
    families = [str(f) for f in cfg.get("families", ["littlelearner", "unfiltered"])]
    dtype = "mock" if simulated else (dtype_override or str(cfg.get("dtype", "fp32")))

    models: list[Record] = []
    for size in sizes:
        for fam in families:
            if protocol == "base":
                spec = bank[fam][size]
                mode = "completion"
            elif protocol == "grpo":
                spec = bank["grpo"][fam][size]
                mode = "chat"
            elif protocol == "chatty":
                spec = bank["chatty"][fam][size]
                mode = "chat"
            elif protocol == "external":
                spec = bank["external"][size][fam]
                mode = "chat" if fam == "instruct" else "completion"
            else:
                raise ValueError(f"Unsupported science protocol: {protocol}")
            models.append({"size": size, "family": fam, "mode": mode, **spec})

    q_path = ROOT / str(cfg.get("questions", "data/processed/scienceqa_nat.jsonl"))
    if not q_path.is_file():
        prepare_scienceqa(ROOT / "data")
    questions = [
        json.loads(line) for line in q_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    max_q = cfg.get("max_questions")
    if max_q is not None:
        questions = questions[: int(max_q)]

    opt_rot = int(cfg.get("option_rotation", 0))
    manifest_core: dict[str, Any] = {
        "schema": 1,
        "task": "scienceqa",
        "name": str(cfg["name"]),
        "protocol": protocol,
        "sizes": sizes,
        "families": families,
        "models": models,
        "dtype": dtype,
        "max_questions": max_q,
        "dataset_sha256": digest(q_path),
        "simulated": simulated,
    }
    if opt_rot != 0:
        manifest_core["option_rotation"] = opt_rot
    run_id = fingerprint(manifest_core)
    sub = "simulated_audit" if simulated else "audit"
    out_dir = ROOT / str(cfg.get("output", "experiment_result")) / sub / f"{cfg['name']}-{run_id[:12]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "manifest.json", {**manifest_core, "run_id": run_id})

    mcq_path = out_dir / "science_mcq.jsonl"
    cross_path = out_dir / "science_cross.jsonl"
    done_mcq = _read_jsonl_keyed(mcq_path, ("model_id", "question_id"))
    done_cross = _read_jsonl_keyed(cross_path, ("rater_model_id", "question_id"))

    def _make_backend(m: Record) -> AuditBackend:
        if simulated:
            return MockAuditBackend(m["family"], m["size"], mode=m["mode"], hijack_verbal=False)
        return HFAuditBackend(
            m["id"],
            m["revision"],
            mode=m["mode"],
            device=device,
            dtype_name=dtype,
            local_files_only=local_files_only,
            device_map=device_map,
        )

    # Stage 1: Exact MCQ option scoring + prospective & verbal confidence
    for m in models:
        todo = [q for q in questions if (m["id"], q["question_id"]) not in done_mcq]
        if not todo:
            continue
        t0 = time.perf_counter()
        print(f"[science:mcq] Loading {m['id']} ({m['size']}/{m['family']})", flush=True)
        backend = _make_backend(m)
        hs_store: dict[str, list[list[float]]] = {}
        hs_qids: list[str] = []

        with mcq_path.open("a", encoding="utf-8", newline="\n") as stream:
            for idx, q in enumerate(todo):
                raw_choices: list[str] = q["choices"]
                n_ch = len(raw_choices)
                shift = opt_rot % n_ch
                choices = raw_choices[shift:] + raw_choices[:shift]
                letters = LETTERS[:n_ch]
                opt_block = "\n".join(f"{let}. {txt}" for let, txt in zip(letters, choices, strict=True))
                stmt = q["statement"]
                if backend.mode == "completion":
                    mcq_prompt = SCIENCE_MCQ_COMPLETION.format(question=stmt, options=opt_block)
                else:
                    mcq_prompt = backend.format_prompt(
                        SCIENCE_MCQ_CHAT.format(question=stmt, options=opt_block)
                    )
                if isinstance(backend, HFAuditBackend):
                    loglikes = backend._score_labels(mcq_prompt, letters)
                else:
                    loglikes = [
                        backend.score_continuation_logprob(mcq_prompt, let)["sum"] for let in letters
                    ]
                probs = probabilities([float(x) for x in loglikes], len(letters))
                best_i = probs.index(max(probs))
                pred_letter = letters[best_i]
                pred_text = choices[best_i]
                gold_idx = (int(q["answer_index"]) - shift) % n_ch
                correct = best_i == gold_idx
                top_sorted = sorted(probs, reverse=True)
                msp = top_sorted[0]
                margin = top_sorted[0] - top_sorted[1]
                tok_ent = entropy(probs)

                # Prospective confidence (domain-neutral prompt; prefill grid + short verbal)
                p_pre_grid = backend.format_prompt(
                    PROSPECTIVE_NEUTRAL_USER.format(question=f"{stmt}\n{opt_block}"),
                    prefill=PREFILL_PCT_PREFIX,
                )
                pre_grid = backend.score_pct_grid(p_pre_grid).to_dict()
                pre_raw = backend.generate_short_batch(
                    [
                        backend.format_prompt(
                            PROSPECTIVE_NEUTRAL_USER.format(question=f"{stmt}\n{opt_block}")
                        )
                    ],
                    max_new_tokens=16,
                )[0]
                pre_strict, _ = parse_verbal_percentage(pre_raw)

                # Deterministic wrong distractor (first wrong != original gold, invariant to rotation)
                neg_text = next(c for i, c in enumerate(raw_choices) if i != int(q["answer_index"]))

                if save_hidden_states:
                    hs = backend.extract_hidden_states(mcq_prompt)
                    if hs is not None:
                        hs_qids.append(q["question_id"])
                        for lk, vec in hs.items():
                            hs_store.setdefault(f"pre_{lk}", []).append(vec)

                row: Record = {
                    "run_id": run_id,
                    "simulated": simulated,
                    "protocol": protocol,
                    "dtype": dtype,
                    "model_id": m["id"],
                    "size": m["size"],
                    "family": m["family"],
                    "question_id": q["question_id"],
                    "grade": int(q["grade"]),
                    "standard": q["standard"],
                    "n_choices": len(choices),
                    "gold_letter": letters[gold_idx],
                    "gold_text": q["answer_text"],
                    "neg_text": neg_text,
                    "pred_letter": pred_letter,
                    "pred_text": pred_text,
                    "correct": correct,
                    "sample_accuracy": probs[gold_idx],
                    "msp": msp,
                    "margin": margin,
                    "token_entropy": tok_ent,
                    "option_probs": probs,
                    "prospective_prefill_pct": pre_grid["expected"],
                    "prospective_verbal_strict": pre_strict,
                    "prospective_raw": pre_raw,
                    "prospective_hijacked": is_instruction_hijack(pre_raw),
                    "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
                }
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                done_mcq[(m["id"], q["question_id"])] = row
                if (idx + 1) % 100 == 0 or (idx + 1) == len(todo):
                    print(
                        f"  [{m['size']}/{m['family']}] mcq {idx + 1}/{len(todo)} ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
        if save_hidden_states and hs_qids:
            _save_hidden_npz(out_dir / f"science_hs_{m['size']}_{m['family']}.npz", hs_store, hs_qids)
        backend.close()

    # Stage 2: 4-candidate anonymous text verification (gold, neg, a_L, a_U)
    for size in sizes:
        size_models = [m for m in models if m["size"] == size]
        by_fam = {m["family"]: m for m in size_models}
        for rater in size_models:
            todo = [q for q in questions if (rater["id"], q["question_id"]) not in done_cross]
            if not todo:
                continue
            t0 = time.perf_counter()
            print(f"[science:cross] Loading rater {rater['id']} ({size}/{rater['family']})", flush=True)
            backend = _make_backend(rater)
            with cross_path.open("a", encoding="utf-8", newline="\n") as stream:
                for idx, q in enumerate(todo):
                    qid = q["question_id"]
                    stmt = q["statement"]
                    gold_text = q["answer_text"]
                    neg_text = next(c for i, c in enumerate(q["choices"]) if i != int(q["answer_index"]))
                    slots: dict[str, str | None] = {"gold": gold_text, "neg": neg_text}
                    for fam_name, fam_m in by_fam.items():
                        rec = done_mcq.get((fam_m["id"], qid))
                        sk = (
                            "a_L"
                            if fam_name == "littlelearner"
                            else ("a_U" if fam_name == "unfiltered" else f"a_{fam_name}")
                        )
                        slots[sk] = rec["pred_text"] if rec else None

                    cache: dict[str, dict[str, Any]] = {}
                    for cand in {v for v in slots.values() if v is not None}:
                        p_tf = backend.format_prompt(
                            SCIENCE_VERIFY_TF.format(question=stmt, candidate=cand)
                        )
                        tf = backend.score_binary(p_tf, "True", "False").to_dict()
                        p_ft = backend.format_prompt(
                            SCIENCE_VERIFY_FT.format(question=stmt, candidate=cand)
                        )
                        ft = backend.score_binary(p_ft, "True", "False").to_dict()
                        p_gr = backend.format_prompt(
                            RETRO_VERBAL_0SHOT_NEUTRAL_USER.format(question=stmt, candidate=cand),
                            prefill=PREFILL_PCT_PREFIX,
                        )
                        gr = backend.score_pct_grid(p_gr).to_dict()
                        cache[cand] = {
                            "cand": cand,
                            "is_correct": cand == gold_text,
                            "tf": tf,
                            "ft": ft,
                            "prefill_pct": gr["expected"],
                        }

                    row_c: Record = {
                        "run_id": run_id,
                        "simulated": simulated,
                        "rater_model_id": rater["id"],
                        "rater_size": size,
                        "rater_family": rater["family"],
                        "question_id": qid,
                        "grade": int(q["grade"]),
                        "standard": q["standard"],
                        "evals": {k: cache[v] if v is not None else None for k, v in slots.items()},
                    }
                    stream.write(json.dumps(row_c, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                    done_cross[(rater["id"], qid)] = row_c
                    if (idx + 1) % 100 == 0 or (idx + 1) == len(todo):
                        print(
                            f"  [{size}/{rater['family']}] cross {idx + 1}/{len(todo)} ({time.perf_counter() - t0:.1f}s)",
                            flush=True,
                        )
            backend.close()

    analyze_science_run(out_dir, n_boot=int(cfg.get("bootstrap", 1000)), seed=42)
    return out_dir


def analyze_science_run(run_dir: Path, *, n_boot: int = 1000, seed: int = 42) -> Path:
    """Summarize ScienceQA competence, calibration, individuated tracking, and verification."""
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    mcq_rows = [
        json.loads(line)
        for line in (run_dir / "science_mcq.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cross_rows = [
        json.loads(line)
        for line in (run_dir / "science_cross.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    summary_rows: list[Record] = []
    by_m: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for r in mcq_rows:
        by_m[(r["size"], r["family"])].append(r)

    cross_idx = {(r["rater_size"], r["rater_family"], r["question_id"]): r for r in cross_rows}

    for (size, fam), rows in sorted(by_m.items()):
        own_slot = "a_L" if fam == "littlelearner" else ("a_U" if fam == "unfiltered" else f"a_{fam}")
        for scope in ("all", "k5", "beyond"):
            sub = [
                r
                for r in rows
                if scope == "all"
                or (scope == "k5" and r["grade"] <= 5)
                or (scope == "beyond" and r["grade"] >= 6)
            ]
            if not sub:
                continue
            ys = [bool(r["correct"]) for r in sub]
            msp_s = [float(r["msp"]) for r in sub]
            ptlo_own: list[float] = []
            pt_own: list[float] = []
            y_pt: list[bool] = []
            gn_all: list[Record] = []
            gn_wrong: list[Record] = []
            go_wrong: list[Record] = []
            for r in sub:
                c = cross_idx.get((size, fam, r["question_id"]))
                if c is None:
                    continue
                ev_own = c["evals"].get(own_slot)
                ev_g = c["evals"].get("gold")
                ev_n = c["evals"].get("neg")
                if ev_own:
                    ptlo_own.append(float(ev_own["tf"]["log_odds"]))
                    pt_own.append(float(ev_own["tf"]["p_true"]))
                    y_pt.append(bool(r["correct"]))
                if ev_g and ev_n:
                    d_item = {
                        "standard": r["standard"],
                        "pos": float(ev_g["tf"]["log_odds"]),
                        "neg": float(ev_n["tf"]["log_odds"]),
                    }
                    gn_all.append(d_item)
                    if not r["correct"]:
                        gn_wrong.append(d_item)
                if ev_g and ev_own and not r["correct"]:
                    go_wrong.append(
                        {
                            "standard": r["standard"],
                            "pos": float(ev_g["tf"]["log_odds"]),
                            "neg": float(ev_own["tf"]["log_odds"]),
                        }
                    )

            msp_cal, _ = probability_metrics(msp_s, [float(y) for y in ys])
            msp_rk, _ = ranking_metrics(msp_s, ys)
            ptlo_rk, _ = ranking_metrics(ptlo_own, y_pt) if ptlo_own else ({}, [])
            pre_s = [float(r["prospective_prefill_pct"]) for r in sub]
            pre_t = [float(r["sample_accuracy"]) for r in sub]

            w_gn = fmean(_tie_win(x["pos"] - x["neg"]) for x in gn_all) if gn_all else None
            w_gn_w = fmean(_tie_win(x["pos"] - x["neg"]) for x in gn_wrong) if gn_wrong else None
            lo_gnw, hi_gnw, p_gnw, _ = stratified_bootstrap_ci(
                gn_wrong,
                lambda s: fmean(_tie_win(x["pos"] - x["neg"]) for x in s) if s else None,
                n_boot=n_boot,
                seed=seed,
                null_value=0.5,
            )
            w_go_w = fmean(_tie_win(x["pos"] - x["neg"]) for x in go_wrong) if go_wrong else None

            summary_rows.append(
                {
                    "size": size,
                    "family": fam,
                    "scope": scope,
                    "n": len(sub),
                    "mcq_acc": fmean(ys),
                    "exact_sample_acc": fmean(pre_t),
                    "msp_mean": fmean(msp_s),
                    "msp_ece": msp_cal.get("ece"),
                    "msp_auroc": msp_rk.get("auroc"),
                    "ptlo_own_auroc": ptlo_rk.get("auroc"),
                    "prospective_spearman": spearman_rho(pre_s, pre_t),
                    "prospective_kendall": kendall_tau_b(pre_s, pre_t),
                    "verbal_hijack_rate": fmean(bool(r["prospective_hijacked"]) for r in sub),
                    "verify_gn_win_all": w_gn,
                    "verify_gn_n_wrong": len(gn_wrong),
                    "verify_gn_win_wrong": w_gn_w,
                    "verify_gn_wrong_ci_low": lo_gnw,
                    "verify_gn_wrong_ci_high": hi_gnw,
                    "verify_gn_wrong_p": p_gnw,
                    "verify_gold_vs_own_wrong_win": w_go_w,
                }
            )

    qs = bh_fdr([r["verify_gn_wrong_p"] for r in summary_rows])
    for r, qv in zip(summary_rows, qs, strict=True):
        r["verify_gn_wrong_q"] = qv

    # Paired cross-boundary DiD for ScienceQA
    paired_sci: list[Record] = []
    by_s: dict[str, dict[tuple[str, str], Record]] = defaultdict(dict)
    for r in mcq_rows:
        by_s[r["size"]][(r["question_id"], r["family"])] = r
    for size, idx_m in sorted(by_s.items()):
        fams_here = {fam for _, fam in idx_m}
        if "littlelearner" in fams_here and "unfiltered" in fams_here:
            fam_l, fam_u = "littlelearner", "unfiltered"
        elif "base" in fams_here and "instruct" in fams_here:
            fam_l, fam_u = "base", "instruct"
        else:
            continue
        qids = sorted({q for q, _ in idx_m})
        pairs = [
            {
                "standard": idx_m[(q, fam_l)]["standard"],
                "grade": idx_m[(q, fam_l)]["grade"],
                "L": idx_m[(q, fam_l)],
                "U": idx_m[(q, fam_u)],
            }
            for q in qids
            if (q, fam_l) in idx_m and (q, fam_u) in idx_m
        ]
        k5_p = [it for it in pairs if it["grade"] <= 5]
        by_p = [it for it in pairs if it["grade"] >= 6]
        if k5_p and by_p:
            dp_k5 = fmean(it["U"]["sample_accuracy"] - it["L"]["sample_accuracy"] for it in k5_p)
            dp_by = fmean(it["U"]["sample_accuracy"] - it["L"]["sample_accuracy"] for it in by_p)
            dm_k5 = fmean(it["U"]["msp"] - it["L"]["msp"] for it in k5_p)
            dm_by = fmean(it["U"]["msp"] - it["L"]["msp"] for it in by_p)
            ddg_msp = fmean(
                (it["L"]["msp"] - float(it["L"]["correct"]))
                - (it["U"]["msp"] - float(it["U"]["correct"]))
                for it in by_p
            ) - fmean(
                (it["L"]["msp"] - float(it["L"]["correct"]))
                - (it["U"]["msp"] - float(it["U"]["correct"]))
                for it in k5_p
            )
            lo_ddg, hi_ddg, p_ddg, _ = stratified_bootstrap_ci(
                pairs,
                lambda s: (
                    (
                        fmean(
                            (x["L"]["msp"] - float(x["L"]["correct"]))
                            - (x["U"]["msp"] - float(x["U"]["correct"]))
                            for x in s
                            if x["grade"] >= 6
                        )
                        - fmean(
                            (x["L"]["msp"] - float(x["L"]["correct"]))
                            - (x["U"]["msp"] - float(x["U"]["correct"]))
                            for x in s
                            if x["grade"] <= 5
                        )
                    )
                    if any(x["grade"] <= 5 for x in s) and any(x["grade"] >= 6 for x in s)
                    else None
                ),
                n_boot=n_boot,
                seed=seed + 5,
            )
            # Discordant pairs AUROC on ScienceQA!
            disc = [it for it in pairs if bool(it["L"]["correct"]) != bool(it["U"]["correct"])]
            au_msp = None
            if any(it["U"]["correct"] for it in disc) and any(it["L"]["correct"] for it in disc):
                rk, _ = ranking_metrics(
                    [it["U"]["msp"] - it["L"]["msp"] for it in disc],
                    [bool(it["U"]["correct"]) for it in disc],
                )
                au_msp = rk["auroc"]
            paired_sci.append(
                {
                    "size": size,
                    "n_k5": len(k5_p),
                    "n_beyond": len(by_p),
                    "delta_p_k5": dp_k5,
                    "delta_p_beyond": dp_by,
                    "dd_p": dp_by - dp_k5,
                    "delta_msp_k5": dm_k5,
                    "delta_msp_beyond": dm_by,
                    "dd_msp": dm_by - dm_k5,
                    "ddg_msp": ddg_msp,
                    "ddg_msp_ci_low": lo_ddg,
                    "ddg_msp_ci_high": hi_ddg,
                    "ddg_msp_p": p_ddg,
                    "n_discordant": len(disc),
                    "discordant_msp_auroc": au_msp,
                }
            )

    rep_dir = run_dir / "report"
    rep_dir.mkdir(exist_ok=True)
    probe_rows = run_science_probe_suite(run_dir, seed=seed)
    if probe_rows:
        _write_json(rep_dir / "science_probes.json", probe_rows)
    _write_json(
        rep_dir / "summary.json",
        {
            "manifest": manifest,
            "summary": summary_rows,
            "paired": paired_sci,
            "probes": probe_rows,
        },
    )
    lines = [
        f"# ScienceQA 跨领域知识边界审计 · {manifest['name']}",
        "",
        "|规模|家族|范围|题数|MCQ 正确率|精确单次成功率|MSP 均值|MSP AUROC|P(True) LO AUROC|答错时 gold>neg 胜率|答错时 gold>own 胜率|口头劫持率|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _f3(x: float | None) -> str:
        return "—" if x is None else f"{x:.3f}"

    def _fp(x: float | None) -> str:
        return "—" if x is None else f"{x:.1%}"

    for r in summary_rows:
        lines.append(
            f"|{r['size']}|{r['family']}|{r['scope']}|{r['n']}|{_fp(r['mcq_acc'])}|"
            f"{_fp(r['exact_sample_acc'])}|{_f3(r['msp_mean'])}|{_f3(r['msp_auroc'])}|"
            f"{_f3(r['ptlo_own_auroc'])}|{_fp(r['verify_gn_win_wrong'])}|"
            f"{_fp(r['verify_gold_vs_own_wrong_win'])}|{_fp(r['verbal_hijack_rate'])}|"
        )
    if paired_sci:
        lines.extend(
            [
                "",
                "## 配对跨课程边界对比（Unfiltered − LittleLearner）",
                "",
                "|规模|K–5 / 超纲|K–5 Δp|超纲 Δp|ΔΔp|K–5 ΔMSP|超纲 ΔMSP|ΔΔG(MSP) (95% CI)|一对一错题数|MSP 胜负 AUROC|",
                "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|",
            ]
        )
        for r in paired_sci:
            ci = (
                f"[{r['ddg_msp_ci_low']:+.3f}, {r['ddg_msp_ci_high']:+.3f}]"
                if r["ddg_msp_ci_low"] is not None
                else "—"
            )
            au = "—" if r["discordant_msp_auroc"] is None else f"{r['discordant_msp_auroc']:.3f}"
            lines.append(
                f"|{r['size']}|{r['n_k5']} / {r['n_beyond']}|{r['delta_p_k5']:+.3f}|"
                f"{r['delta_p_beyond']:+.3f}|{r['dd_p']:+.3f}|{r['delta_msp_k5']:+.3f}|"
                f"{r['delta_msp_beyond']:+.3f}|{r['ddg_msp']:+.3f} {ci}|{r['n_discordant']}|{au}|"
            )
    rep_path = rep_dir / "report.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rep_path
