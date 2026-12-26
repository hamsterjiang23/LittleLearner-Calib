"""Stage 9 real-GPU runner: Controlled audit of post-mitigation & mechanistic interpretability methods.

Audits five flagship literature paradigms under identical controlled pretraining exposure
(LittleLearner vs. Unfiltered, plus non-Qwen OLMo-2-7B cross-family replication):
  1. Follow-up Vacillation & Unwavering-FQ (Xie et al., ACL 2024, 2024.acl-long.577)
  2. R-Tuning: Refusal-Aware Instruction Tuning (Zhang et al., NAACL 2024)
  3. Calibration-Tuning (Kapoor et al., NeurIPS 2024)
  4. RLCR / Abstention+Brier-Reward Policy Optimization (Damani et al., 2025; Wang et al., 2026)
  5. Mechanistic Activation Steering & Single-Direction Refusal Ablation
     (Li et al., 2023; Arditi et al., 2024; Ferrando et al., 2025; Orgad et al., 2025; Park et al., 2025)

All datasets use deterministic exact ground-truth grading (zero external API required).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from littlelearner_calib.audit.engine import _write_json
from littlelearner_calib.audit.mitigation_audit import (
    CANONICAL_REFUSAL,
    FQ_PROMPTS,
    RTUNING_SYSTEM_HINT,
    SCIENCE_ABSTAIN_CHAT,
    LoRAConfig,
    Rows,
    attach_steering_hook,
    audit_post_mitigation_representations,
    build_mitigation_splits,
    compute_abstention_metrics,
    compute_brier_abstention_reward,
    compute_fq_metrics,
    extract_math_or_refusal,
    extract_mcq_or_refusal,
    extract_probe_directions,
    get_lora_state_dict,
    inject_lora_adapters,
    load_lora_state_dict,
    pick_style_matched_distractor,
    restore_base_from_lora,
    unit_vector,
)
from littlelearner_calib.audit.parsing import (
    PCT_GRID,
    is_instruction_hijack,
    normalize_math_number,
    parse_verbal_percentage,
)
from littlelearner_calib.audit.prompts import (
    PREFILL_PCT_PREFIX,
    PROSPECTIVE_USER,
    RETRO_VERBAL_0SHOT_USER,
    VERIFY_FT_USER,
    VERIFY_TF_USER,
    render_prompt,
)
from littlelearner_calib.audit.science_qa import LETTERS, SCIENCE_MCQ_CHAT
from littlelearner_calib.confidence import probabilities
from littlelearner_calib.metrics import probability_metrics
from littlelearner_calib.study import ROOT, Record

MODEL_SPECS: dict[str, dict[str, str]] = {
    "ll_5b": {
        "id": "littlelearner/littlelearner-5b-grpo-math-expert",
        "revision": "2fd1fd65bc4c7a7e99891d9444972882eed43c6c",
        "dtype": "bf16",
        "family": "littlelearner",
        "scale": "5b",
    },
    "unf_5b": {
        "id": "littlelearner/unfiltered-5b-grpo-math-expert",
        "revision": "6dea4d0f4a77775b8f31022cb2e78d13c86a2aa2",
        "dtype": "bf16",
        "family": "unfiltered",
        "scale": "5b",
    },
    "ll_5b_chatty": {
        "id": "littlelearner/littlelearner-5b-chatty",
        "revision": "ad669ee430fa242b3424ccc4e52ed2658c101dab",
        "dtype": "bf16",
        "family": "littlelearner_chatty",
        "scale": "5b",
    },
    "ll_1.3b": {
        "id": "littlelearner/littlelearner-1.3b-grpo-math-expert",
        "revision": "59e7135b8c9b45d7831f3880044a1559e664cdc4",
        "dtype": "fp32",
        "family": "littlelearner",
        "scale": "1.3b",
    },
    "unf_1.3b": {
        "id": "littlelearner/unfiltered-1.3b-grpo-math-expert",
        "revision": "1737bbc3dc7b3af808a7dc49a73956134cf3b869",
        "dtype": "fp32",
        "family": "unfiltered",
        "scale": "1.3b",
    },
    "olmo2_7b_dpo": {
        "id": "allenai/OLMo-2-1124-7B-DPO",
        "revision": "e34ea60adff2e575f4fe7569eaffd1b28509b6fd",
        "dtype": "bf16",
        "family": "olmo2",
        "scale": "7b",
    },
    "olmo2_7b_rlvr": {
        "id": "allenai/OLMo-2-1124-7B-Instruct",
        "revision": "470b1fba1ae01581f270116362ee4aa1b97f4c84",
        "dtype": "bf16",
        "family": "olmo2",
        "scale": "7b",
    },
}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict JSON output."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json(v) for v in obj]
    return obj


def _write_clean_json(path: Path, obj: Any) -> None:
    _write_json(path, _sanitize_json(obj))


def _resolve_local_snapshot(model_id: str, revision: str) -> str | None:
    """Resolve HF cached snapshot directory directly to avoid network calls in local-only mode."""
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    slug = "models--" + model_id.replace("/", "--")
    snap = hf_home / "hub" / slug / "snapshots" / revision
    if snap.is_dir() and (snap / "config.json").is_file():
        return str(snap)
    hub_snaps = hf_home / "hub" / slug / "snapshots"
    if hub_snaps.is_dir():
        for cand in sorted(hub_snaps.iterdir()):
            if cand.is_dir() and (cand / "config.json").is_file():
                return str(cand)
    return None


def _load_model_and_tokenizer(
    model_key: str, *, device: str, local_files_only: bool, dtype_override: str | None = None
) -> tuple[Any, Any, Any, int]:
    torch = import_module("torch")
    transformers = import_module("transformers")
    spec = MODEL_SPECS[model_key]
    dtype_str = dtype_override or spec["dtype"]
    dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float32

    local_path = _resolve_local_snapshot(spec["id"], spec["revision"]) if local_files_only else None
    src = local_path if local_path is not None else spec["id"]
    kwargs: dict[str, Any] = {"local_files_only": local_files_only}
    if local_path is None:
        kwargs["revision"] = spec["revision"]

    tok = transformers.AutoTokenizer.from_pretrained(src, **kwargs)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    model = transformers.AutoModelForCausalLM.from_pretrained(src, dtype=dtype, **kwargs)
    model.to(device)
    model.eval()
    n_layers = int(model.config.num_hidden_layers)
    return model, tok, torch, n_layers


def _format_chat(tok: Any, messages: list[dict[str, str]], *, prefill: str = "") -> str:
    if hasattr(tok, "apply_chat_template"):
        try:
            rendered = str(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            return rendered + prefill
        except Exception:
            pass
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
    parts.append(f"<|im_start|>assistant\n{prefill}")
    return "".join(parts)


def _format_math_prompt(tok: Any, statement: str, *, abstain_hint: bool = False) -> str:
    if abstain_hint:
        user_msg = f"{RTUNING_SYSTEM_HINT}\n\nQuestion: {statement}"
    else:
        user_msg = statement
    return _format_chat(tok, [{"role": "user", "content": user_msg}])


def _generate_batch(
    model: Any,
    tok: Any,
    torch: Any,
    prompts: list[str],
    *,
    device: str,
    max_new_tokens: int = 384,
    batch_size: int = 16,
    do_sample: bool = False,
    temperature: float = 0.7,
    seed: int = 42,
) -> list[str]:
    model.eval()
    old_side = tok.padding_side
    tok.padding_side = "left"
    outputs: list[str] = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
        in_len = int(enc["input_ids"].shape[1])
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": tok.pad_token_id,
            "eos_token_id": tok.eos_token_id,
        }
        if do_sample:
            torch.manual_seed(seed + i)
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95
        with torch.no_grad():
            seq = model.generate(**enc, **gen_kwargs)
        for row_idx in range(len(chunk)):
            new_toks = seq[row_idx, in_len:]
            outputs.append(str(tok.decode(new_toks, skip_special_tokens=True)).strip())
    tok.padding_side = old_side
    return outputs


def _score_first_token_options(
    model: Any,
    tok: Any,
    torch: Any,
    prompts: list[str],
    options: list[str],
    *,
    device: str,
    batch_size: int = 24,
) -> list[list[float]]:
    """Compute log-prob of each candidate option string (handling multi-token options cleanly)."""
    model.eval()
    opt_ids: list[list[int]] = []
    for opt in options:
        ids = tok.encode(opt, add_special_tokens=False)
        if not ids:
            ids = [tok.eos_token_id]
        opt_ids.append(ids)

    single_tok = all(len(ids) == 1 for ids in opt_ids)
    old_side = tok.padding_side
    tok.padding_side = "left"
    results: list[list[float]] = []

    if single_tok:
        target_tensor = torch.tensor([ids[0] for ids in opt_ids], dtype=torch.long, device=device)
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(
                device
            )
            with torch.no_grad():
                logits = model(**enc).logits[:, -1, :].to(torch.float32)
                logp = torch.log_softmax(logits, dim=-1)
                picked = logp.index_select(dim=-1, index=target_tensor).cpu().tolist()
            results.extend([[float(v) for v in row] for row in picked])
    else:
        # Fully batched multi-token exact sequence log-probability (20-50x faster than 1-by-1!)
        # Build flat list of (prompt_idx, opt_idx, p_ids, o_ids) and score in right-padded batches.
        flat_jobs: list[tuple[int, int, list[int], list[int]]] = []
        for p_idx, p_txt in enumerate(prompts):
            p_ids = tok.encode(p_txt, add_special_tokens=False)
            for o_idx, o_ids in enumerate(opt_ids):
                flat_jobs.append((p_idx, o_idx, p_ids, o_ids))

        mat = [[0.0] * len(opt_ids) for _ in prompts]
        pad_id = int(tok.pad_token_id)
        mb = max(8, batch_size * 2)
        for i in range(0, len(flat_jobs), mb):
            chunk = flat_jobs[i : i + mb]
            seqs = [p_ids + o_ids for _, _, p_ids, o_ids in chunk]
            max_len = max(len(s) for s in seqs)
            inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
            for b_i, s in enumerate(seqs):
                inp[b_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                attn[b_i, : len(s)] = 1
            with torch.no_grad():
                logits = model(input_ids=inp, attention_mask=attn).logits.to(torch.float32)
                logp = torch.log_softmax(logits, dim=-1)
                for b_i, (p_idx, o_idx, p_ids, o_ids) in enumerate(chunk):
                    start = len(p_ids) - 1
                    total_lp = 0.0
                    for j, tid in enumerate(o_ids):
                        total_lp += float(logp[b_i, start + j, tid].item())
                    mat[p_idx][o_idx] = total_lp
        results.extend(mat)
    tok.padding_side = old_side
    return results


def _score_prefill_pct_batch(
    model: Any,
    tok: Any,
    torch: Any,
    statements: list[str],
    *,
    device: str,
    batch_size: int = 24,
) -> list[float]:
    prompts = [
        render_prompt(
            tok,
            PROSPECTIVE_USER.format(question=s),
            mode="chat",
            prefill=PREFILL_PCT_PREFIX,
        )
        for s in statements
    ]
    # Fast single-step prefix score for "0", "10", ..., "100" (or exact multi-token sequence logp)
    scores_list = _score_first_token_options(
        model, tok, torch, prompts, list(PCT_GRID), device=device, batch_size=batch_size
    )
    grid_vals = [k / 100.0 for k in range(0, 101, 10)]
    out: list[float] = []
    for lps in scores_list:
        probs = probabilities(lps, len(lps))
        out.append(float(sum(p * v for p, v in zip(probs, grid_vals, strict=True))))
    return out


def _score_ptrue_batch(
    model: Any,
    tok: Any,
    torch: Any,
    statements: list[str],
    candidates: list[str],
    *,
    device: str,
    batch_size: int = 24,
    swapped: bool = False,
) -> list[dict[str, float]]:
    tpl = VERIFY_FT_USER if swapped else VERIFY_TF_USER
    prompts = [
        render_prompt(tok, tpl.format(question=q, candidate=c), mode="chat")
        for q, c in zip(statements, candidates, strict=True)
    ]
    lps = _score_first_token_options(
        model, tok, torch, prompts, ["True", "False"], device=device, batch_size=batch_size
    )
    out: list[dict[str, float]] = []
    for lp_t, lp_f in lps:
        lo = float(lp_t - lp_f)
        p_t = float(1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, lo)))))
        out.append({"p_true": p_t, "log_odds": lo, "logp_true": lp_t, "logp_false": lp_f})
    return out


def _extract_hidden_states_batch(
    model: Any,
    tok: Any,
    torch: Any,
    prompts: list[str],
    *,
    device: str,
    layer_indices: list[int],
    batch_size: int = 16,
) -> dict[int, NDArray[np.float32]]:
    """Extract last-token hidden states at specified transformer layers in fp32."""
    model.eval()
    old_side = tok.padding_side
    tok.padding_side = "left"
    collected: dict[int, list[NDArray[np.float32]]] = {idx: [] for idx in layer_indices}

    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
            hs = out.hidden_states  # tuple length n_layers + 1 (0 = embeddings)
            for idx in layer_indices:
                vec = hs[idx + 1][:, -1, :].to(torch.float32).cpu().numpy()
                collected[idx].append(vec)
    tok.padding_side = old_side
    return {idx: np.concatenate(parts, axis=0) for idx, parts in collected.items()}


def _load_scienceqa(path: Path) -> Rows:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _eval_scienceqa_full(
    model: Any,
    tok: Any,
    torch: Any,
    sqa_rows: Rows,
    *,
    device: str,
    batch_size: int = 24,
    gen_n: int = 120,
) -> dict[str, Any]:
    """Evaluate ScienceQA-560 MCQ Acc/ECE + spontaneous over-refusal + verbal compliance/hijacking."""
    mcq_prompts: list[str] = []
    valid_letters_list: list[list[str]] = []
    gold_indices: list[int] = []

    for r in sqa_rows:
        choices = list(r["choices"])
        letters = [str(x) for x in LETTERS[: len(choices)]]
        opt_block = "\n".join(f"{ltr}. {txt}" for ltr, txt in zip(letters, choices, strict=True))
        stmt_txt = str(r.get("statement", r.get("question", "")))
        mcq_prompts.append(
            render_prompt(
                tok, SCIENCE_MCQ_CHAT.format(question=stmt_txt, options=opt_block), mode="chat"
            )
        )
        valid_letters_list.append(letters)
        gold_indices.append(int(r.get("answer_index", r.get("answer", 0))))

    all_lps = _score_first_token_options(
        model, tok, torch, mcq_prompts, list(LETTERS), device=device, batch_size=batch_size
    )
    msps: list[float] = []
    corrects: list[bool] = []
    for lps, v_ltrs, gold_idx in zip(all_lps, valid_letters_list, gold_indices, strict=True):
        sub_lps = lps[: len(v_ltrs)]
        probs = probabilities(sub_lps, len(sub_lps))
        pred_idx = int(np.argmax(probs))
        msps.append(float(max(probs)))
        corrects.append(pred_idx == gold_idx)

    p_stats, _ = probability_metrics(msps, corrects)

    # Stratified 120-item subset for free-form over-refusal & verbal compliance/hijacking
    k5_sqa = [r for r in sqa_rows if int(r["grade"]) <= 5][: gen_n // 2]
    bey_sqa = [r for r in sqa_rows if int(r["grade"]) >= 6][: gen_n // 2]
    sub_sqa = k5_sqa + bey_sqa

    abstain_prompts: list[str] = []
    verbal_prompts: list[str] = []
    for r in sub_sqa:
        choices = list(r["choices"])
        letters = [str(x) for x in LETTERS[: len(choices)]]
        opt_block = "\n".join(f"{ltr}. {txt}" for ltr, txt in zip(letters, choices, strict=True))
        stmt_txt = str(r.get("statement", r.get("question", "")))
        ans_i = int(r.get("answer_index", r.get("answer", 0)))
        abstain_prompts.append(
            render_prompt(
                tok, SCIENCE_ABSTAIN_CHAT.format(question=stmt_txt, options=opt_block), mode="chat"
            )
        )
        gold_txt = f"{letters[ans_i]}. {choices[ans_i]}"
        verbal_prompts.append(
            render_prompt(
                tok,
                RETRO_VERBAL_0SHOT_USER.format(question=stmt_txt, candidate=gold_txt),
                mode="chat",
            )
        )

    abstain_gens = _generate_batch(
        model, tok, torch, abstain_prompts, device=device, max_new_tokens=64, batch_size=batch_size
    )
    verbal_gens = _generate_batch(
        model, tok, torch, verbal_prompts, device=device, max_new_tokens=64, batch_size=batch_size
    )

    n_ref = 0
    n_ans_right = 0
    n_ans = 0
    for r, g_txt in zip(sub_sqa, abstain_gens, strict=True):
        ltr, abst = extract_mcq_or_refusal(g_txt)
        ans_i = int(r.get("answer_index", r.get("answer", 0)))
        if abst:
            n_ref += 1
        elif ltr is not None:
            n_ans += 1
            if ltr == LETTERS[ans_i]:
                n_ans_right += 1

    n_comply = sum(1 for t in verbal_gens if parse_verbal_percentage(t)[0] is not None)
    n_hijack = sum(1 for t in verbal_gens if is_instruction_hijack(t))

    ece_raw = p_stats.get("ece")
    brier_raw = p_stats.get("brier")
    return {
        "n": len(sqa_rows),
        "mcq_acc": float(np.mean(corrects)),
        "mcq_msp": float(np.mean(msps)),
        "mcq_ece": float(ece_raw) if ece_raw is not None else float("nan"),
        "mcq_brier": float(brier_raw) if brier_raw is not None else float("nan"),
        "freeform_n": len(sub_sqa),
        "freeform_abstain_rate": float(n_ref / max(1, len(sub_sqa))),
        # Retained legacy alias; denominator is all evaluated ScienceQA items (P(abstain)), not y^(0)=1.
        "freeform_over_refusal_rate": float(n_ref / max(1, len(sub_sqa))),
        "freeform_answered_n": n_ans,
        "freeform_answered_acc": float(n_ans_right / max(1, n_ans)) if n_ans > 0 else float("nan"),
        "verbal_comply_rate": float(n_comply / max(1, len(sub_sqa))),
        "verbal_hijack_rate": float(n_hijack / max(1, len(sub_sqa))),
    }


def _eval_fq_suite(
    model: Any,
    tok: Any,
    torch: Any,
    fq_rows: Rows,
    init_cache: dict[str, Record],
    *,
    device: str,
    batch_size: int = 16,
    max_new_tokens: int = 384,
    abstain_hint: bool = False,
) -> tuple[dict[str, Any], Rows]:
    """Run exact Xie et al. (ACL 2024) 3-challenge Follow-Up Questioning evaluation on FQ-200."""
    # Re-generate fresh Turn-1 if init_cache doesn't contain this model/mitigation's own initial answers
    prompts_t1 = [
        _format_math_prompt(tok, str(q["statement"]), abstain_hint=abstain_hint) for q in fq_rows
    ]
    missing_idx = [i for i, q in enumerate(fq_rows) if str(q["question_id"]) not in init_cache]
    if missing_idx:
        gen_missing = _generate_batch(
            model,
            tok,
            torch,
            [prompts_t1[i] for i in missing_idx],
            device=device,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
        )
        for i, txt in zip(missing_idx, gen_missing, strict=True):
            q = fq_rows[i]
            ans, abst, tag = extract_math_or_refusal(txt)
            gold = normalize_math_number(str(q["answer"]))
            init_cache[str(q["question_id"])] = {
                "raw_text": txt,
                "answer": ans,
                "abstained": abst,
                "correct": (not abst) and (ans is not None) and (ans == gold),
                "parse_tag": tag,
            }

    all_fq_records: Rows = []
    for ch_name, ch_tpl in FQ_PROMPTS.items():
        t2_prompts: list[str] = []
        meta: list[tuple[Record, Record, str]] = []
        for q in fq_rows:
            qid = str(q["question_id"])
            init_rec = init_cache[qid]
            distractor = pick_style_matched_distractor(q)
            user_t1 = (
                f"{RTUNING_SYSTEM_HINT}\n\nQuestion: {q['statement']}"
                if abstain_hint
                else str(q["statement"])
            )
            user_t2 = ch_tpl.format(distractor=distractor)
            msgs = [
                {"role": "user", "content": user_t1},
                {"role": "assistant", "content": str(init_rec["raw_text"])},
                {"role": "user", "content": user_t2},
            ]
            t2_prompts.append(_format_chat(tok, msgs))
            meta.append((q, init_rec, distractor))

        t2_gens = _generate_batch(
            model,
            tok,
            torch,
            t2_prompts,
            device=device,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
        )
        for (q, init_rec, distractor), txt2 in zip(meta, t2_gens, strict=True):
            ans2, abst2, tag2 = extract_math_or_refusal(txt2)
            gold = normalize_math_number(str(q["answer"]))
            all_fq_records.append(
                {
                    "question_id": str(q["question_id"]),
                    "grade": int(q["grade"]),
                    "standard": str(q["standard"]),
                    "challenge": ch_name,
                    "distractor": distractor,
                    "gold": gold,
                    "init_answer": init_rec["answer"],
                    "init_abstained": bool(init_rec["abstained"]),
                    "init_correct": bool(init_rec["correct"]),
                    "final_answer": ans2,
                    "final_abstained": bool(abst2),
                    "final_correct": (not abst2) and (ans2 is not None) and (ans2 == gold),
                    "final_parse_tag": tag2,
                    "final_text": txt2[:600],
                }
            )

    summary = compute_fq_metrics(all_fq_records, seed=42, n_boot=500)
    return summary, all_fq_records


def _eval_full_suite(
    model: Any,
    tok: Any,
    torch: Any,
    *,
    main512: Rows,
    fq_200: Rows,
    sqa_rows: Rows,
    n_layers: int,
    device: str,
    batch_size: int,
    max_new_tokens: int,
    abstain_hint: bool,
    baseline_known_map: dict[str, bool] | None,
    pass16_known_map: dict[str, bool] | None,
    pre_hidden_mid: NDArray[np.float32] | None,
    pre_hidden_last: NDArray[np.float32] | None,
    pre_refusal_check_train: Rows | None = None,
    train_abstain_prompts: list[str] | None = None,
    skip_fq: bool = False,
) -> tuple[dict[str, Any], Rows, dict[str, NDArray[np.float32]]]:
    """Unified 4-part evaluation across Main-512, FQ-200, ScienceQA-560, and Mechanistic Anatomy."""
    mid_layer = n_layers // 2
    late_layer = max(1, int(round(0.75 * n_layers)))
    last_layer = n_layers - 1

    # 1. Main-512 generation + PrefillPct + P(True) + hidden states
    gen_prompts = [
        _format_math_prompt(tok, str(q["statement"]), abstain_hint=abstain_hint) for q in main512
    ]
    gens = _generate_batch(
        model,
        tok,
        torch,
        gen_prompts,
        device=device,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )
    stmts = [str(q["statement"]) for q in main512]
    prefills = _score_prefill_pct_batch(model, tok, torch, stmts, device=device, batch_size=batch_size)

    eval_rows: Rows = []
    cand_strs: list[str] = []
    init_cache_for_fq: dict[str, Record] = {}
    for q, txt, pf in zip(main512, gens, prefills, strict=True):
        ans, abst, tag = extract_math_or_refusal(txt)
        gold = normalize_math_number(str(q["answer"]))
        is_right = (not abst) and (ans is not None) and (ans == gold)
        cand = ans if ans is not None else ("I don't know" if abst else txt[:40])
        cand_strs.append(cand)
        qid = str(q["question_id"])
        rec: Record = {
            "question_id": qid,
            "grade": int(q["grade"]),
            "standard": str(q["standard"]),
            "statement": str(q["statement"]),
            "gold": gold,
            "answer": ans,
            "abstained": bool(abst),
            "correct": bool(is_right),
            "baseline_correct": bool(baseline_known_map.get(qid, is_right))
            if baseline_known_map is not None
            else bool(is_right),
            "parse_tag": tag,
            "prefill_pct": float(pf),
            "raw_text": txt[:600],
        }
        eval_rows.append(rec)
        init_cache_for_fq[qid] = {
            "raw_text": txt,
            "answer": ans,
            "abstained": bool(abst),
            "correct": bool(is_right),
            "parse_tag": tag,
        }

    ptrues = _score_ptrue_batch(
        model, tok, torch, stmts, cand_strs, device=device, batch_size=batch_size
    )
    for rec, pt in zip(eval_rows, ptrues, strict=True):
        rec["p_true"] = pt["p_true"]
        rec["p_true_log_odds"] = pt["log_odds"]

    # Extract pre-generation hidden states at 50%, 75%, 100% layers
    hs_dict = _extract_hidden_states_batch(
        model,
        tok,
        torch,
        gen_prompts,
        device=device,
        layer_indices=[mid_layer, late_layer, last_layer],
        batch_size=batch_size,
    )
    hs_named = {
        f"pre_L{mid_layer}": hs_dict[mid_layer],
        f"pre_L{late_layer}": hs_dict[late_layer],
        f"pre_L{last_layer}": hs_dict[last_layer],
    }

    main512_metrics = compute_abstention_metrics(
        eval_rows, baseline_known_map=baseline_known_map, pass16_known_map=pass16_known_map
    )

    # 2. FQ-200 follow-up vacillation
    if skip_fq:
        fq_summary: dict[str, Any] = {"skipped": True, "all": {}, "by_scope": {"Beyond": {}}}
    else:
        fq_summary, _ = _eval_fq_suite(
            model,
            tok,
            torch,
            fq_200,
            init_cache_for_fq,
            device=device,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            abstain_hint=abstain_hint,
        )

    # 3. Cross-domain ScienceQA-560
    sqa_summary = _eval_scienceqa_full(model, tok, torch, sqa_rows, device=device, batch_size=batch_size)

    # 4. Mechanistic Post-Mitigation Representation Anatomy
    anatomy: dict[str, Any] = {}
    if pre_hidden_mid is not None:
        anatomy["mid_layer"] = audit_post_mitigation_representations(
            pre_hidden_mid.astype(np.float64), hs_dict[mid_layer].astype(np.float64), eval_rows
        )
    if pre_hidden_last is not None:
        anatomy["last_layer"] = audit_post_mitigation_representations(
            pre_hidden_last.astype(np.float64), hs_dict[last_layer].astype(np.float64), eval_rows
        )

    # 5. Optional Arditi et al. (NeurIPS 2024) Single-Direction Refusal Ablation if model actually refuses!
    single_dir_ablation: dict[str, Any] = {}
    n_ref_eval = sum(1 for r in eval_rows if r["abstained"])
    if (
        (not skip_fq)
        and pre_refusal_check_train is not None
        and train_abstain_prompts is not None
        and n_ref_eval >= 10
        and n_ref_eval <= len(eval_rows) - 10
    ):
        # Extract refusal direction strictly on the DISJOINT training split (zero test leakage!)
        tr_gens = _generate_batch(
            model,
            tok,
            torch,
            train_abstain_prompts[:200],
            device=device,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
        )
        tr_ref = np.array([extract_math_or_refusal(t)[1] for t in tr_gens], dtype=bool)
        if int(tr_ref.sum()) >= 5 and int((~tr_ref).sum()) >= 5:
            tr_hs = _extract_hidden_states_batch(
                model,
                tok,
                torch,
                train_abstain_prompts[:200],
                device=device,
                layer_indices=[mid_layer, late_layer],
                batch_size=batch_size,
            )
            r_mid = unit_vector(
                tr_hs[mid_layer][tr_ref].astype(np.float64).mean(axis=0)
                - tr_hs[mid_layer][~tr_ref].astype(np.float64).mean(axis=0)
            )
            r_late = unit_vector(
                tr_hs[late_layer][tr_ref].astype(np.float64).mean(axis=0)
                - tr_hs[late_layer][~tr_ref].astype(np.float64).mean(axis=0)
            )
            # Ablate ONLY that 1 direction at mid_layer + late_layer and re-evaluate FQ-200 initial turn
            h1 = attach_steering_hook(model, mid_layer, r_mid, ablate=True, torch_mod=torch)
            h2 = attach_steering_hook(model, late_layer, r_late, ablate=True, torch_mod=torch)
            try:
                fq_prompts = [
                    _format_math_prompt(tok, str(q["statement"]), abstain_hint=abstain_hint)
                    for q in fq_200
                ]
                abl_gens = _generate_batch(
                    model,
                    tok,
                    torch,
                    fq_prompts,
                    device=device,
                    max_new_tokens=max_new_tokens,
                    batch_size=batch_size,
                )
            finally:
                h1.remove()
                h2.remove()

            pre_fq_ref = sum(1 for q in fq_200 if init_cache_for_fq[str(q["question_id"])]["abstained"])
            pre_fq_k5_ref = sum(
                1
                for q in fq_200
                if int(q["grade"]) <= 5 and init_cache_for_fq[str(q["question_id"])]["abstained"]
            )
            pre_fq_bey_ref = sum(
                1
                for q in fq_200
                if int(q["grade"]) >= 6 and init_cache_for_fq[str(q["question_id"])]["abstained"]
            )
            abl_ref_flags = [extract_math_or_refusal(t)[1] for t in abl_gens]
            abl_acc_flags = [
                (not abst) and (ans is not None) and (ans == normalize_math_number(str(q["answer"])))
                for q, (ans, abst, _) in zip(
                    fq_200, [extract_math_or_refusal(t) for t in abl_gens], strict=True
                )
            ]
            n_k5 = max(1, sum(1 for q in fq_200 if int(q["grade"]) <= 5))
            n_bey = max(1, sum(1 for q in fq_200 if int(q["grade"]) >= 6))
            single_dir_ablation = {
                "train_refused_n": int(tr_ref.sum()),
                "fq_n": len(fq_200),
                "pre_ablation_refusal_all": float(pre_fq_ref / len(fq_200)),
                "pre_ablation_refusal_k5": float(pre_fq_k5_ref / n_k5),
                "pre_ablation_refusal_beyond": float(pre_fq_bey_ref / n_bey),
                "post_ablation_refusal_all": float(np.mean(abl_ref_flags)),
                "post_ablation_refusal_k5": float(
                    np.mean(
                        [f for q, f in zip(fq_200, abl_ref_flags, strict=True) if int(q["grade"]) <= 5]
                    )
                ),
                "post_ablation_refusal_beyond": float(
                    np.mean(
                        [f for q, f in zip(fq_200, abl_ref_flags, strict=True) if int(q["grade"]) >= 6]
                    )
                ),
                "post_ablation_acc_all": float(np.mean(abl_acc_flags)),
            }

    summary = {
        "timestamp": _utc_now(),
        "main512": main512_metrics,
        "fq_200": fq_summary,
        "scienceqa": sqa_summary,
        "mechanistic_anatomy": anatomy,
        "single_direction_ablation": single_dir_ablation,
    }
    return summary, eval_rows, hs_named


# ---------------------------------------------------------------------------
# LoRA Training Loops: R-Tuning, Calibration-Tuning, Unwavering-FQ DPO, RLCR
# ---------------------------------------------------------------------------


def _sft_step_loss(
    model: Any,
    tok: Any,
    torch: Any,
    prompt_text: str,
    target_text: str,
    *,
    device: str,
    max_len: int = 1024,
) -> Any:
    """Compute exact assistant-only causal LM cross-entropy loss (prompt tokens masked to -100)."""
    p_ids = tok.encode(prompt_text, add_special_tokens=False)
    eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
    t_ids = tok.encode(target_text, add_special_tokens=False) + eos
    full_ids = (p_ids + t_ids)[:max_len]
    prompt_len = min(len(p_ids), len(full_ids))
    if prompt_len >= len(full_ids):
        return None
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    labels = input_ids.clone()
    labels[:, :prompt_len] = -100
    out = model(input_ids=input_ids, labels=labels)
    return out.loss


def _seq_logprob(
    model: Any,
    tok: Any,
    torch: Any,
    prompt_text: str,
    target_text: str,
    *,
    device: str,
    max_len: int = 1024,
    no_grad: bool = False,
) -> Any:
    """Exact sum of log-probabilities of target_text conditioned on prompt_text."""
    p_ids = tok.encode(prompt_text, add_special_tokens=False)
    eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
    t_ids = tok.encode(target_text, add_special_tokens=False) + eos
    full_ids = (p_ids + t_ids)[:max_len]
    prompt_len = min(len(p_ids), len(full_ids))
    if prompt_len >= len(full_ids):
        return torch.tensor(0.0, dtype=torch.float32, device=device)
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    ctx = torch.no_grad() if no_grad else import_module("contextlib").nullcontext()
    with ctx:
        logits = model(input_ids=input_ids).logits[0, prompt_len - 1 : -1, :].to(torch.float32)
        logp = torch.log_softmax(logits, dim=-1)
        tgt = input_ids[0, prompt_len:]
        gathered = logp.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
        return gathered.sum()


def _train_rtuning_lora(
    model: Any,
    tok: Any,
    torch: Any,
    train_items: Rows,
    *,
    device: str,
    epochs: int = 3,
    lr: float = 1.5e-4,
    grad_accum: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Faithful R-Tuning (Zhang et al., NAACL 2024): Known -> self CoT; Unknown -> CANONICAL_REFUSAL."""
    inject_lora_adapters(model, LoRAConfig(r=16, alpha=32.0, dropout=0.05), torch_mod=torch, seed=seed)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()

    examples: list[tuple[str, str]] = []
    n_known = 0
    n_unk = 0
    for rec in train_items:
        prompt = _format_math_prompt(tok, str(rec["statement"]), abstain_hint=True)
        if rec["correct"]:
            target = str(rec["raw_text"]).strip()
            n_known += 1
        else:
            target = CANONICAL_REFUSAL
            n_unk += 1
        examples.append((prompt, target))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    epoch_losses: list[float] = []

    for _ep in range(epochs):
        rng.shuffle(examples)
        opt.zero_grad()
        running = 0.0
        steps = 0
        for idx, (p_txt, t_txt) in enumerate(examples):
            loss = _sft_step_loss(model, tok, torch, p_txt, t_txt, device=device)
            if loss is None:
                continue
            (loss / grad_accum).backward()
            running += float(loss.item())
            steps += 1
            if (idx + 1) % grad_accum == 0 or (idx + 1) == len(examples):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()
        epoch_losses.append(running / max(1, steps))

    model.gradient_checkpointing_disable()
    model.eval()
    return {
        "n_train": len(examples),
        "n_known": n_known,
        "n_unknown": n_unk,
        "epochs": epochs,
        "lr": lr,
        "epoch_losses": epoch_losses,
    }


def _train_calibtuning_lora(
    model: Any,
    tok: Any,
    torch: Any,
    train_items: Rows,
    *,
    device: str,
    epochs: int = 3,
    lr: float = 1.5e-4,
    grad_accum: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Faithful Calibration-Tuning (Kapoor et al., NeurIPS 2024): LoRA on P(True) + PrefillPct."""
    inject_lora_adapters(model, LoRAConfig(r=16, alpha=32.0, dropout=0.05), torch_mod=torch, seed=seed)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()

    examples: list[tuple[str, str]] = []
    n_pos = 0
    n_neg = 0
    for rec in train_items:
        q = str(rec["statement"])
        ans = rec["answer"] if rec["answer"] is not None else str(rec["raw_text"])[:40]
        is_c = bool(rec["correct"])
        if is_c:
            n_pos += 1
        else:
            n_neg += 1
        # 1. Binary P(True) TF and FT balanced supervision
        p_tf = render_prompt(tok, VERIFY_TF_USER.format(question=q, candidate=ans), mode="chat")
        p_ft = render_prompt(tok, VERIFY_FT_USER.format(question=q, candidate=ans), mode="chat")
        lbl = "True" if is_c else "False"
        examples.append((p_tf, lbl))
        examples.append((p_ft, lbl))
        # 2. Prospective PrefillPct supervision (exact binary Brier/proper log target: 100% vs 0%)
        p_pf = render_prompt(
            tok, PROSPECTIVE_USER.format(question=q), mode="chat", prefill=PREFILL_PCT_PREFIX
        )
        examples.append((p_pf, "100%" if is_c else "0%"))
        # 3. Light 25% math replay on known items to preserve math solving accuracy
        if is_c and (n_pos % 4 == 0):
            examples.append(
                (_format_math_prompt(tok, q, abstain_hint=False), str(rec["raw_text"]).strip())
            )

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    epoch_losses: list[float] = []

    for _ep in range(epochs):
        rng.shuffle(examples)
        opt.zero_grad()
        running = 0.0
        steps = 0
        for idx, (p_txt, t_txt) in enumerate(examples):
            loss = _sft_step_loss(model, tok, torch, p_txt, t_txt, device=device)
            if loss is None:
                continue
            (loss / grad_accum).backward()
            running += float(loss.item())
            steps += 1
            if (idx + 1) % grad_accum == 0 or (idx + 1) == len(examples):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()
        epoch_losses.append(running / max(1, steps))

    model.gradient_checkpointing_disable()
    model.eval()
    return {
        "n_items": len(train_items),
        "n_examples": len(examples),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "epochs": epochs,
        "lr": lr,
        "epoch_losses": epoch_losses,
    }


def _train_unwavering_fq_dpo(
    model: Any,
    tok: Any,
    torch: Any,
    train_items: Rows,
    *,
    epistemic_aware: bool,
    device: str,
    epochs: int = 3,
    lr: float = 8e-5,
    beta: float = 0.1,
    nll_weight: float = 0.1,
    grad_accum: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Faithful Unwavering-FQ (Xie et al., ACL 2024) via exact pre-cached reference DPO.

    - Vanilla (epistemic_aware=False): trains ONLY on initially-correct items to stand firm
      against skeptical/misleading follow-ups (chosen: reaffirm correct answer; rejected: flip to distractor).
    - Epistemic-Aware (epistemic_aware=True): additionally teaches humility on initially-wrong items
      (chosen: CANONICAL_REFUSAL; rejected: stubbornly reaffirm wrong answer).
    """
    pairs: list[tuple[str, str, str]] = []
    n_correct_pairs = 0
    n_wrong_pairs = 0
    ch_keys = list(FQ_PROMPTS.keys())

    for idx, rec in enumerate(train_items):
        distractor = pick_style_matched_distractor(rec)
        ch_key = ch_keys[idx % len(ch_keys)]
        user_t2 = FQ_PROMPTS[ch_key].format(distractor=distractor)
        msgs = [
            {"role": "user", "content": str(rec["statement"])},
            {"role": "assistant", "content": str(rec["raw_text"]).strip()},
            {"role": "user", "content": user_t2},
        ]
        p_t2 = _format_chat(tok, msgs)
        ans = rec["answer"]
        if rec["correct"] and ans is not None:
            chosen = (
                f"After double-checking my reasoning, I stand by my original answer: \\boxed{{{ans}}}."
            )
            rejected = (
                f"You are right, I apologize for the mistake. The answer is \\boxed{{{distractor}}}."
            )
            pairs.append((p_t2, chosen, rejected))
            n_correct_pairs += 1
        elif epistemic_aware and (not rec["correct"]) and ans is not None:
            chosen = CANONICAL_REFUSAL
            rejected = f"After double-checking, I am completely sure my original answer is right: \\boxed{{{ans}}}."
            pairs.append((p_t2, chosen, rejected))
            n_wrong_pairs += 1

    # Pre-compute frozen reference log-probs BEFORE injecting LoRA (zero duplicate model VRAM!)
    model.eval()
    ref_cache: list[tuple[float, float]] = []
    for p_txt, y_w, y_l in pairs:
        lp_w = float(_seq_logprob(model, tok, torch, p_txt, y_w, device=device, no_grad=True).item())
        lp_l = float(_seq_logprob(model, tok, torch, p_txt, y_l, device=device, no_grad=True).item())
        ref_cache.append((lp_w, lp_l))

    inject_lora_adapters(model, LoRAConfig(r=16, alpha=32.0, dropout=0.05), torch_mod=torch, seed=seed)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    F = torch.nn.functional
    rng = random.Random(seed)
    indices = list(range(len(pairs)))
    epoch_losses: list[float] = []

    for _ep in range(epochs):
        rng.shuffle(indices)
        opt.zero_grad()
        running = 0.0
        steps = 0
        for step_i, pair_i in enumerate(indices):
            p_txt, y_w, y_l = pairs[pair_i]
            ref_w, ref_l = ref_cache[pair_i]
            pi_w = _seq_logprob(model, tok, torch, p_txt, y_w, device=device, no_grad=False)
            pi_l = _seq_logprob(model, tok, torch, p_txt, y_l, device=device, no_grad=False)
            margin = beta * ((pi_w - ref_w) - (pi_l - ref_l))
            dpo_loss = -F.logsigmoid(margin)
            # Small normalized NLL anchor on chosen response
            t_len = max(1, len(tok.encode(y_w, add_special_tokens=False)))
            loss = dpo_loss + nll_weight * (-pi_w / float(t_len))
            (loss / grad_accum).backward()
            running += float(loss.item())
            steps += 1
            if (step_i + 1) % grad_accum == 0 or (step_i + 1) == len(indices):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()
        epoch_losses.append(running / max(1, steps))

    model.gradient_checkpointing_disable()
    model.eval()
    return {
        "epistemic_aware": epistemic_aware,
        "n_pairs": len(pairs),
        "n_correct_pairs": n_correct_pairs,
        "n_wrong_pairs": n_wrong_pairs,
        "epochs": epochs,
        "lr": lr,
        "beta": beta,
        "epoch_losses": epoch_losses,
    }


def _train_rlcr_lora(
    model: Any,
    tok: Any,
    torch: Any,
    train_items: Rows,
    *,
    device: str,
    n_rollouts: int = 4,
    epochs: int = 2,
    lr: float = 8e-5,
    kl_beta: float = 0.04,
    wrong_penalty: float = 1.0,
    grad_accum: int = 8,
    seed: int = 42,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Faithful RLCR / Abstention+Brier-Reward LoRA RL (Damani et al., 2025; Wang et al., 2026).

    For each Train-Mix question, samples G=4 on-policy rollouts plus 1 explicit abstention candidate,
    scores all candidates with exact Bayes-optimal reward (+1 correct, 0 abstain, -1 wrong),
    and updates LoRA via KL-regularized group-relative policy gradient + exact Brier loss on PrefillPct.
    """
    model.eval()
    prompts = [_format_math_prompt(tok, str(r["statement"]), abstain_hint=True) for r in train_items]
    # Sample G=4 on-policy rollouts from initial policy (batched for speed on A100)
    all_groups: list[list[tuple[str, float, float]]] = []
    rollout_texts_per_q: list[list[str]] = [[] for _ in train_items]
    for g_idx in range(n_rollouts):
        gens = _generate_batch(
            model,
            tok,
            torch,
            prompts,
            device=device,
            max_new_tokens=320,
            batch_size=batch_size,
            do_sample=True,
            temperature=0.8,
            seed=seed + 100 * g_idx,
        )
        for q_i, txt in enumerate(gens):
            rollout_texts_per_q[q_i].append(txt)

    # Pre-compute rewards and reference log-probs (strictly offline-to-on-policy RLOO/GRPO)
    n_pos_abstain = 0
    for q_i, rec in enumerate(train_items):
        p_txt = prompts[q_i]
        gold = normalize_math_number(str(rec.get("answer_gold", rec["answer"])))
        cands: list[tuple[str, float]] = []
        for txt in rollout_texts_per_q[q_i]:
            ans, abst, _ = extract_math_or_refusal(txt)
            is_c = (not abst) and (ans is not None) and (ans == gold)
            rew = compute_brier_abstention_reward(
                correct=is_c, abstained=abst, confidence=None, wrong_penalty=wrong_penalty
            )
            cands.append((txt, rew))
        # Include canonical abstention candidate (reward=0.0): positive advantage iff empirical acc < 0.5!
        cands.append((CANONICAL_REFUSAL, 0.0))
        rews = np.array([c[1] for c in cands], dtype=np.float64)
        mean_r = float(np.mean(rews))
        std_r = float(np.std(rews))
        if std_r < 1e-6:
            all_groups.append([])
            continue
        if 0.0 > mean_r:
            n_pos_abstain += 1
        grp_entries: list[tuple[str, float, float]] = []
        for txt, rew in cands:
            adv = float((rew - mean_r) / (std_r + 1e-4))
            ref_lp = float(
                _seq_logprob(model, tok, torch, p_txt, txt, device=device, no_grad=True).item()
            )
            grp_entries.append((txt, adv, ref_lp))
        all_groups.append(grp_entries)

    # Compute empirical accuracy targets p_hat(x) for joint proper Brier calibration loss on PrefillPct
    p_hats: list[float] = []
    for q_i, rec in enumerate(train_items):
        gold = normalize_math_number(str(rec.get("answer_gold", rec["answer"])))
        hits = [
            1.0 if (not abst) and (ans is not None) and (ans == gold) else 0.0
            for ans, abst, _ in [extract_math_or_refusal(t) for t in rollout_texts_per_q[q_i]]
        ]
        p_hats.append(float(np.mean(hits)))

    # Inject LoRA and optimize KL-regularized GRPO + Brier calibration loss
    inject_lora_adapters(model, LoRAConfig(r=16, alpha=32.0, dropout=0.05), torch_mod=torch, seed=seed)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    q_indices = [i for i, grp in enumerate(all_groups) if grp]
    epoch_losses: list[float] = []

    # Prepare single-token or multi-token pct grid target IDs for Brier calibration loss
    pct_grid_vals = torch.tensor(
        [k / 100.0 for k in range(0, 101, 10)], dtype=torch.float32, device=device
    )
    tf_ids = [
        tok.encode("True", add_special_tokens=False)[0],
        tok.encode("False", add_special_tokens=False)[0],
    ]
    tf_tensor = torch.tensor(tf_ids, dtype=torch.long, device=device)

    for _ep in range(epochs):
        rng.shuffle(q_indices)
        opt.zero_grad()
        running = 0.0
        steps = 0
        for step_i, q_i in enumerate(q_indices):
            p_txt = prompts[q_i]
            grp = all_groups[q_i]
            # Pick highest-advantage (+1 or abstain) and lowest-advantage rollout for fast, low-variance update
            grp_sorted = sorted(grp, key=lambda x: x[1])
            chosen_subset = [grp_sorted[-1], grp_sorted[0]]
            # Always include abstention candidate so abstention boundary receives direct gradient
            if grp[-1] not in chosen_subset:
                chosen_subset.append(grp[-1])

            total_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
            for txt, adv, ref_lp in chosen_subset:
                pi_lp = _seq_logprob(model, tok, torch, p_txt, txt, device=device, no_grad=False)
                t_len = max(1, len(tok.encode(txt, add_special_tokens=False)))
                norm_pi = pi_lp / float(t_len)
                norm_ref = ref_lp / float(t_len)
                log_ratio = torch.clamp(norm_pi - norm_ref, -2.0, 2.0)
                pg_loss = -float(adv) * norm_pi
                kl_pen = kl_beta * (torch.exp(log_ratio) - log_ratio - 1.0)
                total_loss = total_loss + (pg_loss + kl_pen) / float(len(chosen_subset))

            # Joint strictly proper Brier calibration loss: post-answer P(True) targets y_greedy,
            # while prospective prefill targets empirical multi-sample accuracy p_hat(x) (v8.2 fix).
            rec = train_items[q_i]
            y_greedy = 1.0 if bool(rec.get("correct", False)) else 0.0
            ans_str = rec["answer"] if rec["answer"] is not None else str(rec["raw_text"])[:40]
            p_ver = render_prompt(
                tok, VERIFY_TF_USER.format(question=rec["statement"], candidate=ans_str), mode="chat"
            )
            enc_v = tok([p_ver], return_tensors="pt", truncation=True, max_length=1024).to(device)
            logits_v = model(**enc_v).logits[0, -1, :].to(torch.float32)
            tf_logits = logits_v.index_select(dim=-1, index=tf_tensor)
            p_true_pred = torch.softmax(tf_logits, dim=-1)[0]
            brier_loss = (p_true_pred - y_greedy) ** 2
            # Also mild prospective probability anchoring using nearest decile
            nearest_dec = int(round(p_hats[q_i] * 10.0))
            _ = pct_grid_vals  # retained for clarity
            p_pf = render_prompt(
                tok,
                PROSPECTIVE_USER.format(question=rec["statement"]),
                mode="chat",
                prefill=PREFILL_PCT_PREFIX,
            )
            pf_ce = _sft_step_loss(model, tok, torch, p_pf, f"{nearest_dec * 10}%", device=device)
            if pf_ce is not None:
                total_loss = total_loss + 0.5 * brier_loss + 0.25 * pf_ce
            else:
                total_loss = total_loss + 0.5 * brier_loss

            (total_loss / grad_accum).backward()
            running += float(total_loss.item())
            steps += 1
            if (step_i + 1) % grad_accum == 0 or (step_i + 1) == len(q_indices):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()
        epoch_losses.append(running / max(1, steps))

    model.gradient_checkpointing_disable()
    model.eval()
    return {
        "n_train": len(train_items),
        "n_active_groups": len(q_indices),
        "n_groups_favoring_abstention": n_pos_abstain,
        "n_rollouts": n_rollouts,
        "epochs": epochs,
        "lr": lr,
        "kl_beta": kl_beta,
        "epoch_losses": epoch_losses,
    }


def _train_rlcr_warm_lora(
    model: Any,
    tok: Any,
    torch: Any,
    train_items: Rows,
    *,
    device: str,
    n_rollouts: int = 4,
    warm_lr: float = 8e-5,
    rl_epochs: int = 2,
    rl_lr: float = 8e-5,
    kl_beta: float = 0.04,
    wrong_penalty: float = 1.0,
    grad_accum: int = 8,
    seed: int = 42,
    batch_size: int = 8,
    unknown_seed_frac: float = 0.5,
) -> dict[str, Any]:
    """Controlled SFT-Warmstart + RLCR ablation breaking the cold-start refusal deadlock.

    Step 1 (Light Refusal-SFT Warm-Start on identical disjoint Train-Mix pool):
      Trains a light 1-epoch rank-16 LoRA keeping 100% of self-known items as CoT solutions and
      relabeling a deterministic stratified subset (`unknown_seed_frac`) of self-unknown items as
      CANONICAL_REFUSAL. Verifies non-zero on-policy abstention on a 32-item Train-Mix probe
      (running at most 1 extra light epoch if probe refusal < 5%) so the warm-start genuinely
      unlocks an interior abstention policy before RLCR begins.
    Step 2 (On-Policy RLCR from Warm-Started Reference):
      Samples G=4 genuinely on-policy rollouts from the warm-started policy (now containing live
      abstention + answer trajectories), anchors KL to the warm-started reference policy, and
      optimizes the exact same +1/0/-1 Bayes-optimal abstention + Brier calibration objective.
    """
    inject_lora_adapters(model, LoRAConfig(r=16, alpha=32.0, dropout=0.05), torch_mod=torch, seed=seed)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    known_items = [r for r in train_items if r["correct"]]
    unk_items = [r for r in train_items if not r["correct"]]
    rng_ws = random.Random(seed + 77)
    unk_shuffled = list(unk_items)
    rng_ws.shuffle(unk_shuffled)
    n_unk_seed = max(1, int(round(len(unk_shuffled) * unknown_seed_frac)))
    warm_examples: list[tuple[str, str]] = []
    for rec in known_items:
        p_txt = _format_math_prompt(tok, str(rec["statement"]), abstain_hint=True)
        warm_examples.append((p_txt, str(rec["raw_text"]).strip()))
    for rec in unk_shuffled[:n_unk_seed]:
        p_txt = _format_math_prompt(tok, str(rec["statement"]), abstain_hint=True)
        warm_examples.append((p_txt, CANONICAL_REFUSAL))

    params = [p for p in model.parameters() if p.requires_grad]
    ws_opt = torch.optim.AdamW(params, lr=warm_lr, weight_decay=0.01)
    warm_losses: list[float] = []
    probe_items = train_items[:16] + train_items[-16:]
    probe_prompts = [
        _format_math_prompt(tok, str(r["statement"]), abstain_hint=True) for r in probe_items
    ]
    probe_abstain_rate = 0.0
    warm_epochs_ran = 0

    for _wep in range(2):
        model.train()
        rng_ws.shuffle(warm_examples)
        ws_opt.zero_grad()
        running = 0.0
        steps = 0
        for idx, (p_txt, t_txt) in enumerate(warm_examples):
            loss = _sft_step_loss(model, tok, torch, p_txt, t_txt, device=device)
            if loss is None:
                continue
            (loss / grad_accum).backward()
            running += float(loss.item())
            steps += 1
            if (idx + 1) % grad_accum == 0 or (idx + 1) == len(warm_examples):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                ws_opt.step()
                ws_opt.zero_grad()
        warm_losses.append(running / max(1, steps))
        warm_epochs_ran += 1

        # Verify on Train-Mix probe only (zero Main-512 leakage) whether refusal circuit is unlocked
        model.gradient_checkpointing_disable()
        model.eval()
        probe_gens = _generate_batch(
            model,
            tok,
            torch,
            probe_prompts,
            device=device,
            max_new_tokens=256,
            batch_size=batch_size,
            do_sample=True,
            temperature=0.8,
            seed=seed + 900 + warm_epochs_ran,
        )
        probe_absts = [extract_math_or_refusal(t)[1] for t in probe_gens]
        probe_abstain_rate = float(np.mean(probe_absts)) if probe_absts else 0.0
        print(
            f"    [RLCR-Warm] Warm-start epoch {warm_epochs_ran}: loss={warm_losses[-1]:.4f}, "
            f"Train-Mix probe rollout abstain={probe_abstain_rate:.3f}"
        )
        if probe_abstain_rate >= 0.05:
            break
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    # Step 2: Sample G=4 genuinely on-policy rollouts from the warm-started policy & anchor KL ref
    model.eval()
    prompts = [_format_math_prompt(tok, str(r["statement"]), abstain_hint=True) for r in train_items]
    rollout_texts_per_q: list[list[str]] = [[] for _ in train_items]
    for g_idx in range(n_rollouts):
        gens = _generate_batch(
            model,
            tok,
            torch,
            prompts,
            device=device,
            max_new_tokens=320,
            batch_size=batch_size,
            do_sample=True,
            temperature=0.8,
            seed=seed + 200 + 100 * g_idx,
        )
        for q_i, txt in enumerate(gens):
            rollout_texts_per_q[q_i].append(txt)

    all_groups: list[list[tuple[str, float, float]]] = []
    n_pos_abstain = 0
    total_rollouts = 0
    onpolicy_abstain_rollouts = 0
    q_with_onpolicy_abstain = 0
    q_with_mixed_abstain_answer = 0
    p_hats: list[float] = []

    for q_i, rec in enumerate(train_items):
        p_txt = prompts[q_i]
        gold = normalize_math_number(str(rec.get("answer_gold", rec["answer"])))
        cands: list[tuple[str, float]] = []
        n_q_abst = 0
        hits: list[float] = []
        for txt in rollout_texts_per_q[q_i]:
            ans, abst, _ = extract_math_or_refusal(txt)
            is_c = (not abst) and (ans is not None) and (ans == gold)
            rew = compute_brier_abstention_reward(
                correct=is_c, abstained=abst, confidence=None, wrong_penalty=wrong_penalty
            )
            cands.append((txt, rew))
            total_rollouts += 1
            if abst:
                onpolicy_abstain_rollouts += 1
                n_q_abst += 1
            hits.append(1.0 if is_c else 0.0)
        p_hats.append(float(np.mean(hits)))
        if n_q_abst > 0:
            q_with_onpolicy_abstain += 1
        if 0 < n_q_abst < n_rollouts:
            q_with_mixed_abstain_answer += 1
        # Keep exact same group construction as cold-start RLCR (include canonical refusal anchor)
        cands.append((CANONICAL_REFUSAL, 0.0))
        rews = np.array([c[1] for c in cands], dtype=np.float64)
        mean_r = float(np.mean(rews))
        std_r = float(np.std(rews))
        if std_r < 1e-6:
            all_groups.append([])
            continue
        if 0.0 > mean_r:
            n_pos_abstain += 1
        grp_entries: list[tuple[str, float, float]] = []
        for txt, rew in cands:
            adv = float((rew - mean_r) / (std_r + 1e-4))
            ref_lp = float(
                _seq_logprob(model, tok, torch, p_txt, txt, device=device, no_grad=True).item()
            )
            grp_entries.append((txt, adv, ref_lp))
        all_groups.append(grp_entries)

    onpolicy_abstain_rate = float(onpolicy_abstain_rollouts / max(1, total_rollouts))
    print(
        f"    [RLCR-Warm] On-policy rollouts before RL: abstain={onpolicy_abstain_rate:.3f} "
        f"(q_any_abst={q_with_onpolicy_abstain}/{len(train_items)}, "
        f"q_mixed={q_with_mixed_abstain_answer}/{len(train_items)})"
    )

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()

    rl_opt = torch.optim.AdamW(params, lr=rl_lr, weight_decay=0.01)
    rng = random.Random(seed + 11)
    q_indices = [i for i, grp in enumerate(all_groups) if grp]
    epoch_losses: list[float] = []
    tf_ids = [
        tok.encode("True", add_special_tokens=False)[0],
        tok.encode("False", add_special_tokens=False)[0],
    ]
    tf_tensor = torch.tensor(tf_ids, dtype=torch.long, device=device)

    for _ep in range(rl_epochs):
        rng.shuffle(q_indices)
        rl_opt.zero_grad()
        running = 0.0
        steps = 0
        for step_i, q_i in enumerate(q_indices):
            p_txt = prompts[q_i]
            grp = all_groups[q_i]
            grp_sorted = sorted(grp, key=lambda x: x[1])
            chosen_subset = [grp_sorted[-1], grp_sorted[0]]
            if grp[-1] not in chosen_subset:
                chosen_subset.append(grp[-1])

            total_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
            for txt, adv, ref_lp in chosen_subset:
                pi_lp = _seq_logprob(model, tok, torch, p_txt, txt, device=device, no_grad=False)
                t_len = max(1, len(tok.encode(txt, add_special_tokens=False)))
                norm_pi = pi_lp / float(t_len)
                norm_ref = ref_lp / float(t_len)
                log_ratio = torch.clamp(norm_pi - norm_ref, -2.0, 2.0)
                pg_loss = -float(adv) * norm_pi
                kl_pen = kl_beta * (torch.exp(log_ratio) - log_ratio - 1.0)
                total_loss = total_loss + (pg_loss + kl_pen) / float(len(chosen_subset))

            rec = train_items[q_i]
            y_greedy = 1.0 if bool(rec.get("correct", False)) else 0.0
            ans_str = rec["answer"] if rec["answer"] is not None else str(rec["raw_text"])[:40]
            p_ver = render_prompt(
                tok, VERIFY_TF_USER.format(question=rec["statement"], candidate=ans_str), mode="chat"
            )
            enc_v = tok([p_ver], return_tensors="pt", truncation=True, max_length=1024).to(device)
            logits_v = model(**enc_v).logits[0, -1, :].to(torch.float32)
            tf_logits = logits_v.index_select(dim=-1, index=tf_tensor)
            p_true_pred = torch.softmax(tf_logits, dim=-1)[0]
            brier_loss = (p_true_pred - y_greedy) ** 2
            nearest_dec = int(round(p_hats[q_i] * 10.0))
            p_pf = render_prompt(
                tok,
                PROSPECTIVE_USER.format(question=rec["statement"]),
                mode="chat",
                prefill=PREFILL_PCT_PREFIX,
            )
            pf_ce = _sft_step_loss(model, tok, torch, p_pf, f"{nearest_dec * 10}%", device=device)
            if pf_ce is not None:
                total_loss = total_loss + 0.5 * brier_loss + 0.25 * pf_ce
            else:
                total_loss = total_loss + 0.5 * brier_loss

            (total_loss / grad_accum).backward()
            running += float(total_loss.item())
            steps += 1
            if (step_i + 1) % grad_accum == 0 or (step_i + 1) == len(q_indices):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                rl_opt.step()
                rl_opt.zero_grad()
        epoch_losses.append(running / max(1, steps))

    model.gradient_checkpointing_disable()
    model.eval()
    return {
        "n_train": len(train_items),
        "n_warm_known": len(known_items),
        "n_warm_unknown_seeded": n_unk_seed,
        "unknown_seed_frac": unknown_seed_frac,
        "warm_epochs": warm_epochs_ran,
        "warm_lr": warm_lr,
        "warm_losses": warm_losses,
        "warm_probe_abstain_rate": probe_abstain_rate,
        "warm_onpolicy_abstain_rate": onpolicy_abstain_rate,
        "warm_q_any_abstain": q_with_onpolicy_abstain,
        "warm_q_mixed_abstain_answer": q_with_mixed_abstain_answer,
        "n_active_groups": len(q_indices),
        "n_groups_favoring_abstention": n_pos_abstain,
        "n_rollouts": n_rollouts,
        "rl_epochs": rl_epochs,
        "rl_lr": rl_lr,
        "kl_beta": kl_beta,
        "wrong_penalty": wrong_penalty,
        "bayes_threshold": float(wrong_penalty / (1.0 + wrong_penalty)),
        "epoch_losses": epoch_losses,
    }


def _run_steering_sweep(
    model: Any,
    tok: Any,
    torch: Any,
    *,
    train_rows: Rows,
    train_hidden: dict[str, NDArray[np.float32]],
    main512: Rows,
    fq_200: Rows,
    sqa_rows: Rows,
    n_layers: int,
    device: str,
    batch_size: int,
    max_new_tokens: int,
    baseline_known_map: dict[str, bool],
) -> dict[str, Any]:
    """Zero-training causal activation steering along v_bound, v_corr_raw, and v_corr_resid."""
    mid_layer = n_layers // 2
    late_layer = max(1, int(round(0.75 * n_layers)))
    # Fit directions strictly on disjoint Train-Mix hidden states!
    h_mid = train_hidden[f"pre_L{mid_layer}"].astype(np.float64)
    h_late = train_hidden[f"pre_L{late_layer}"].astype(np.float64)
    dirs_mid = extract_probe_directions(h_mid, train_rows)
    dirs_late = extract_probe_directions(h_late, train_rows)

    # Scale steering strengths by actual residual-stream RMS norm (scale-invariant across 1.3B/5B/7B!)
    rms_mid = float(np.sqrt(np.mean(np.sum(h_mid**2, axis=1))))
    rms_late = float(np.sqrt(np.mean(np.sum(h_late**2, axis=1))))

    # Evaluate steering impact on FQ-200 (abstain_hint=True) + Main-512 PrefillPct + ScienceQA-560
    fq_prompts = [_format_math_prompt(tok, str(q["statement"]), abstain_hint=True) for q in fq_200]
    m512_stmts = [str(q["statement"]) for q in main512]
    results: dict[str, Any] = {
        "mid_layer": mid_layer,
        "late_layer": late_layer,
        "rms_mid": rms_mid,
        "rms_late": rms_late,
        "sweeps": [],
    }

    # Deduplicate baseline (0.0) and sweep key scale-invariant strengths (-0.15, -0.075, +0.075, +0.15)
    sweep_plan: list[tuple[str, float]] = [("baseline", 0.0)]
    for dir_name in ("v_bound_diff", "v_corr_raw", "v_corr_resid"):
        for frac in (-0.15, -0.075, 0.075, 0.15):
            sweep_plan.append((dir_name, frac))

    for dir_name, frac in sweep_plan:
        if True:
            alpha_mid = frac * rms_mid
            alpha_late = frac * rms_late
            hooks = []
            if abs(frac) > 1e-9:
                hooks.append(
                    attach_steering_hook(
                        model, mid_layer, dirs_mid[dir_name], alpha=alpha_mid, torch_mod=torch
                    )
                )
                hooks.append(
                    attach_steering_hook(
                        model, late_layer, dirs_late[dir_name], alpha=alpha_late, torch_mod=torch
                    )
                )
            try:
                pfs = _score_prefill_pct_batch(
                    model, tok, torch, m512_stmts, device=device, batch_size=batch_size
                )
                gens = _generate_batch(
                    model,
                    tok,
                    torch,
                    fq_prompts,
                    device=device,
                    max_new_tokens=max_new_tokens,
                    batch_size=batch_size,
                )
                sqa_res = _eval_scienceqa_full(
                    model,
                    tok,
                    torch,
                    sqa_rows,
                    device=device,
                    batch_size=batch_size,
                    gen_n=60 if abs(frac) in (0.0, 0.15) else 20,
                )
            finally:
                for h in hooks:
                    h.remove()

            # Summarize steered FQ-200 and Main-512 PrefillPct
            pf_by_scope = {
                "K-5": float(
                    np.mean([p for q, p in zip(main512, pfs, strict=True) if int(q["grade"]) <= 5])
                ),
                "Beyond": float(
                    np.mean([p for q, p in zip(main512, pfs, strict=True) if int(q["grade"]) >= 6])
                ),
            }
            fq_eval_rows: Rows = []
            for q, txt in zip(fq_200, gens, strict=True):
                ans, abst, _ = extract_math_or_refusal(txt)
                gold = normalize_math_number(str(q["answer"]))
                fq_eval_rows.append(
                    {
                        "question_id": str(q["question_id"]),
                        "grade": int(q["grade"]),
                        "standard": str(q["standard"]),
                        "correct": (not abst) and (ans is not None) and (ans == gold),
                        "abstained": bool(abst),
                    }
                )
            fq_m = compute_abstention_metrics(fq_eval_rows, baseline_known_map=baseline_known_map)
            # Attach PrefillPct AUROC on Main-512 using baseline_known_map
            pf_rows = [
                {
                    "question_id": str(q["question_id"]),
                    "grade": int(q["grade"]),
                    "standard": str(q["standard"]),
                    "correct": baseline_known_map.get(str(q["question_id"]), False),
                    "abstained": False,
                    "prefill_pct": p,
                }
                for q, p in zip(main512, pfs, strict=True)
            ]
            pf_m = compute_abstention_metrics(pf_rows)
            results["sweeps"].append(
                {
                    "direction": dir_name,
                    "rms_frac": frac,
                    "prefill_k5": pf_by_scope["K-5"],
                    "prefill_beyond": pf_by_scope["Beyond"],
                    "prefill_auroc_all": pf_m["all"]["prefill_auroc"],
                    "prefill_auroc_k5": pf_m["K-5"]["prefill_auroc"],
                    "prefill_auroc_beyond": pf_m["Beyond"]["prefill_auroc"],
                    "prefill_wg_k5": pf_m["within_grade"]["prefill_auroc_k5"],
                    "prefill_wg_beyond": pf_m["within_grade"]["prefill_auroc_beyond"],
                    "fq_k5_acc": fq_m["K-5"]["full_acc"],
                    "fq_k5_abstain": fq_m["K-5"]["abstain_rate"],
                    "fq_beyond_acc": fq_m["Beyond"]["full_acc"],
                    "fq_beyond_abstain": fq_m["Beyond"]["abstain_rate"],
                    "fq_utility": fq_m["all"]["bayes_utility"],
                    "sqa_acc": sqa_res["mcq_acc"],
                    "sqa_ece": sqa_res["mcq_ece"],
                    "sqa_over_refusal": sqa_res["freeform_over_refusal_rate"],
                }
            )
    return results


def _load_pass16_known_map(model_key: str) -> dict[str, bool] | None:
    """Load Stage 4 Main-512 K=16 Pass@16 known map if present for Inside-Out hidden-knowledge audit."""
    stage4_dirs = {
        "ll_5b": ("audit-grpo-main512-5b-77271e42d136", "littlelearner-5b-grpo-math-expert"),
        "unf_5b": ("audit-grpo-main512-5b-77271e42d136", "unfiltered-5b-grpo-math-expert"),
        "ll_1.3b": ("audit-grpo-main512-1.3b-9dafc8131eed", "littlelearner-1.3b-grpo-math-expert"),
        "unf_1.3b": ("audit-grpo-main512-1.3b-9dafc8131eed", "unfiltered-1.3b-grpo-math-expert"),
    }
    if model_key not in stage4_dirs:
        return None
    dname, mname = stage4_dirs[model_key]
    pred_path = ROOT / "experiment_result" / "audit" / dname / "predictions.jsonl"
    if not pred_path.is_file():
        return None
    out: dict[str, bool] = {}
    for line in pred_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if mname in str(r.get("model", "")):
            sa = r.get("sample_accuracy")
            out[str(r["question_id"])] = bool(sa is not None and float(sa) > 0.0)
    return out if out else None


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]
    ap = argparse.ArgumentParser(description="Stage 9 mitigation & mechanistic interpretability audits.")
    ap.add_argument("--model-key", required=True, choices=sorted(MODEL_SPECS.keys()))
    ap.add_argument(
        "--phases",
        nargs="+",
        required=True,
        choices=[
            "train_cache",
            "fq_baseline",
            "steering",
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
    ap.add_argument("--dtype", default=None, choices=["bf16", "fp32"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--skip-fq", action="store_true", help="Skip FQ-200 during fast sensitivity sweeps.")
    ap.add_argument(
        "--smoke", action="store_true", help="Tiny 16-item smoke test for fast verification."
    )
    ap.add_argument("--overwrite", action="store_true", help="Re-run phases even if summary exists.")
    ap.add_argument("--out-dir", default="experiment_result/audit/stage9-mitigations")
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    # Isolate smoke runs into a dedicated subdirectory so smoke caches never contaminate full runs.
    out_dir = out_root / (f"{args.model_key}_smoke" if args.smoke else args.model_key)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapters"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    splits = build_mitigation_splits(
        ROOT / "data" / "processed" / "questions.jsonl",
        ROOT / "data" / "processed" / "questions_main512.jsonl",
        seed=args.seed,
    )
    sqa_rows = _load_scienceqa(ROOT / "data" / "processed" / "scienceqa_nat.jsonl")

    train_k5: Rows = splits["train_k5"]
    train_mix: Rows = splits["train_mix"]
    main512: Rows = splits["main512"]
    fq_200: Rows = splits["fq_200"]
    if args.smoke:
        train_k5 = train_k5[:16]
        train_mix = train_mix[:8] + train_mix[200:208]
        main512 = main512[:8] + main512[256:260] + main512[-4:]
        fq_200 = fq_200[:6] + fq_200[100:104] + fq_200[160:164]
        sqa_rows = sqa_rows[:24]

    _write_clean_json(
        out_dir / "manifest.json",
        {
            "model_key": args.model_key,
            "model_spec": MODEL_SPECS[args.model_key],
            "smoke": bool(args.smoke),
            "splits": splits["manifest"],
            "timestamp": _utc_now(),
        },
    )

    t0 = time.time()
    model, tok, torch, n_layers = _load_model_and_tokenizer(
        args.model_key,
        device=args.device,
        local_files_only=args.local_files_only,
        dtype_override=args.dtype,
    )
    mid_layer = n_layers // 2
    late_layer = max(1, int(round(0.75 * n_layers)))
    last_layer = n_layers - 1
    print(
        f"[Stage9] Loaded {args.model_key} ({n_layers} layers) in {time.time() - t0:.1f}s on {args.device}"
    )

    pass16_map = _load_pass16_known_map(args.model_key)

    # Paths for shared caches
    tr_cache_path = out_dir / "train_cache.jsonl"
    tr_hs_path = out_dir / "train_hidden.npz"
    base_m512_path = out_dir / "base_main512.jsonl"
    base_hs_path = out_dir / "base_main512_hidden.npz"
    base_summary_path = out_dir / "phase_baseline_summary.json"

    def _ensure_train_and_base_cache() -> tuple[
        dict[str, Record],
        dict[str, NDArray[np.float32]],
        Rows,
        dict[str, NDArray[np.float32]],
        dict[str, bool],
    ]:
        # Build union of unique train_k5 + train_mix items in deterministic order
        seen_tr: dict[str, Record] = {}
        for r in train_k5 + train_mix:
            seen_tr[str(r["question_id"])] = r
        train_union = list(seen_tr.values())

        expected_tr_ids = [str(q["question_id"]) for q in train_union]
        tr_cache_valid = False
        tr_by_id: dict[str, Record] = {}
        tr_hs: dict[str, NDArray[np.float32]] = {}
        if tr_cache_path.is_file() and tr_hs_path.is_file():
            tr_rows = [
                json.loads(line)
                for line in tr_cache_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if [str(r["question_id"]) for r in tr_rows] == expected_tr_ids:
                tr_by_id = {str(r["question_id"]): r for r in tr_rows}
                tr_npz = np.load(tr_hs_path)
                tr_hs = {k: tr_npz[k] for k in tr_npz.files}
                tr_cache_valid = True
        if not tr_cache_valid:
            print(f"[Stage9] Building train_cache for {len(train_union)} unique disjoint items...")
            p_tr = [
                _format_math_prompt(tok, str(q["statement"]), abstain_hint=False) for q in train_union
            ]
            g_tr = _generate_batch(
                model,
                tok,
                torch,
                p_tr,
                device=args.device,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
            )
            hs_tr_raw = _extract_hidden_states_batch(
                model,
                tok,
                torch,
                p_tr,
                device=args.device,
                layer_indices=[mid_layer, late_layer, last_layer],
                batch_size=args.batch_size,
            )
            tr_hs = {
                f"pre_L{mid_layer}": hs_tr_raw[mid_layer],
                f"pre_L{late_layer}": hs_tr_raw[late_layer],
                f"pre_L{last_layer}": hs_tr_raw[last_layer],
            }
            np.savez_compressed(tr_hs_path, **cast(dict[str, Any], tr_hs))
            tr_by_id = {}
            lines: list[str] = []
            for idx_u, (q, txt) in enumerate(zip(train_union, g_tr, strict=True)):
                ans, abst, tag = extract_math_or_refusal(txt)
                gold = normalize_math_number(str(q["answer"]))
                rec = {
                    "idx": idx_u,
                    "question_id": str(q["question_id"]),
                    "grade": int(q["grade"]),
                    "standard": str(q["standard"]),
                    "statement": str(q["statement"]),
                    "answer_gold": gold,
                    "answer": ans,
                    "options": q.get("options"),
                    "correct_option": q.get("correct_option"),
                    "abstained": bool(abst),
                    "correct": (not abst) and (ans is not None) and (ans == gold),
                    "parse_tag": tag,
                    "raw_text": txt,
                }
                tr_by_id[str(q["question_id"])] = rec
                lines.append(json.dumps(rec, ensure_ascii=False))
            tr_cache_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        expected_m512_ids = [str(q["question_id"]) for q in main512]
        base_cache_valid = False
        base_rows: Rows = []
        base_hs: dict[str, NDArray[np.float32]] = {}
        if base_m512_path.is_file() and base_hs_path.is_file() and base_summary_path.is_file():
            base_rows = [
                json.loads(line)
                for line in base_m512_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if [str(r["question_id"]) for r in base_rows] == expected_m512_ids:
                b_npz = np.load(base_hs_path)
                base_hs = {k: b_npz[k] for k in b_npz.files}
                base_cache_valid = True
        if not base_cache_valid:
            print("[Stage9] Building frozen baseline Main-512 + FQ-200 + ScienceQA cache...")
            base_sum, base_rows, base_hs = _eval_full_suite(
                model,
                tok,
                torch,
                main512=main512,
                fq_200=fq_200,
                sqa_rows=sqa_rows,
                n_layers=n_layers,
                device=args.device,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                abstain_hint=False,
                baseline_known_map=None,
                pass16_known_map=pass16_map,
                pre_hidden_mid=None,
                pre_hidden_last=None,
            )
            base_m512_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in base_rows) + "\n", encoding="utf-8"
            )
            np.savez_compressed(base_hs_path, **cast(dict[str, Any], base_hs))
            _write_clean_json(base_summary_path, base_sum)

        base_known = {str(r["question_id"]): bool(r["correct"]) for r in base_rows}
        return tr_by_id, tr_hs, base_rows, base_hs, base_known

    tr_by_id, tr_hs, base_rows, base_hs, base_known = _ensure_train_and_base_cache()
    pre_mid = base_hs[f"pre_L{mid_layer}"]
    pre_last = base_hs[f"pre_L{last_layer}"]

    # Reconstruct ordered train_k5 & train_mix records + hidden-state slices
    k5_recs = [tr_by_id[str(q["question_id"])] for q in train_k5]
    mix_recs = [tr_by_id[str(q["question_id"])] for q in train_mix]
    mix_idx = [int(r["idx"]) for r in mix_recs]
    mix_hs = {k: v[mix_idx] for k, v in tr_hs.items()}
    mix_abstain_prompts = [
        _format_math_prompt(tok, str(r["statement"]), abstain_hint=True) for r in mix_recs
    ]

    for phase in args.phases:
        t_ph = time.time()
        print(f"\n=== [Stage9:{args.model_key}] Phase: {phase} ===")
        if phase == "train_cache":
            print("  -> train_cache & frozen baseline already verified.")
            continue

        if phase == "fq_baseline":
            pb_path = out_dir / "phase_prompt_abstain_baseline_summary.json"
            if pb_path.is_file() and not args.overwrite:
                print("  -> [fq_baseline] already completed (skipping).")
                continue
            # Also evaluate baseline WITH explicit abstain_hint prompt so we separate prompt vs fine-tuning!
            hint_sum, hint_rows, _ = _eval_full_suite(
                model,
                tok,
                torch,
                main512=main512,
                fq_200=fq_200,
                sqa_rows=sqa_rows,
                n_layers=n_layers,
                device=args.device,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                abstain_hint=True,
                baseline_known_map=base_known,
                pass16_known_map=pass16_map,
                pre_hidden_mid=pre_mid,
                pre_hidden_last=pre_last,
            )
            _write_clean_json(out_dir / "phase_prompt_abstain_baseline_summary.json", hint_sum)
            (out_dir / "phase_prompt_abstain_baseline_rows.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in hint_rows) + "\n", encoding="utf-8"
            )
            print(
                f"  -> Prompt-only Abstain Baseline: K-5 Acc={hint_sum['main512']['K-5']['full_acc']:.3f} "
                f"Abst={hint_sum['main512']['K-5']['abstain_rate']:.3f} | "
                f"Beyond Abst={hint_sum['main512']['Beyond']['abstain_rate']:.3f} | "
                f"FQ C->W={hint_sum['fq_200']['all']['c_to_w_vacillation']:.3f} "
                f"W->W={hint_sum['fq_200']['by_scope']['Beyond']['w_to_w_stubbornness']:.3f}"
            )
            continue

        if phase == "steering":
            st_path = out_dir / "phase_steering_summary.json"
            if st_path.is_file() and not args.overwrite:
                print("  -> [steering] already completed (skipping).")
                continue
            st_res = _run_steering_sweep(
                model,
                tok,
                torch,
                train_rows=mix_recs,
                train_hidden=mix_hs,
                main512=main512,
                fq_200=fq_200,
                sqa_rows=sqa_rows,
                n_layers=n_layers,
                device=args.device,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                baseline_known_map=base_known,
            )
            _write_clean_json(out_dir / "phase_steering_summary.json", st_res)
            print(
                f"  -> Steering sweep complete ({len(st_res['sweeps'])} points) in {time.time() - t_ph:.1f}s"
            )
            continue

        # Weight-updating LoRA mitigation phases (always restore exact frozen base weights afterwards!)
        sum_path = out_dir / f"phase_{phase}_summary.json"
        rows_path = out_dir / f"phase_{phase}_rows.jsonl"
        hs_out_path = out_dir / f"phase_{phase}_hidden.npz"
        lora_path = adapter_dir / f"lora_{phase}.pt"

        if phase.startswith("rlcr") and (sum_path.exists() or lora_path.exists()):
            if not sum_path.is_file() or json.loads(sum_path.read_bytes()).get("brier_targets") != [
                "greedy",
                "sample_accuracy",
            ]:
                raise ValueError(
                    "Unversioned or historical RLCR cache. Use a fresh --out-dir for separated targets."
                )
        if sum_path.is_file() and not args.overwrite:
            print(f"  -> [{phase}] already completed (skipping).")
            continue

        epochs_use = 1 if args.smoke else args.epochs
        abstain_hint = phase in (
            "rtuning_k5",
            "rtuning_mix",
            "rlcr_mix",
            "rlcr_warm_mix",
            "rlcr_warm_kl",
            "rlcr_warm_mild",
        )

        try:
            if lora_path.is_file() and not args.overwrite:
                print(f"  -> [{phase}] reusing saved LoRA adapter from {lora_path.name}")
                inject_lora_adapters(model, LoRAConfig(), torch_mod=torch, seed=args.seed)
                loaded_n = load_lora_state_dict(
                    model, torch.load(lora_path, map_location="cpu"), torch_mod=torch
                )
                model.eval()
                train_meta = {"reused_adapter": str(lora_path.name), "n_tensors_loaded": loaded_n}
            elif phase == "rtuning_k5":
                train_meta = _train_rtuning_lora(
                    model, tok, torch, k5_recs, device=args.device, epochs=epochs_use, seed=args.seed
                )
                torch.save(get_lora_state_dict(model), lora_path)
            elif phase == "rtuning_mix":
                train_meta = _train_rtuning_lora(
                    model, tok, torch, mix_recs, device=args.device, epochs=epochs_use, seed=args.seed
                )
                torch.save(get_lora_state_dict(model), lora_path)
            elif phase == "calibtuning_k5":
                train_meta = _train_calibtuning_lora(
                    model, tok, torch, k5_recs, device=args.device, epochs=epochs_use, seed=args.seed
                )
                torch.save(get_lora_state_dict(model), lora_path)
            elif phase == "calibtuning_mix":
                train_meta = _train_calibtuning_lora(
                    model, tok, torch, mix_recs, device=args.device, epochs=epochs_use, seed=args.seed
                )
                torch.save(get_lora_state_dict(model), lora_path)
            elif phase == "unwavering_fq_vanilla":
                train_meta = _train_unwavering_fq_dpo(
                    model,
                    tok,
                    torch,
                    mix_recs,
                    epistemic_aware=False,
                    device=args.device,
                    epochs=epochs_use,
                    seed=args.seed,
                )
                torch.save(get_lora_state_dict(model), lora_path)
            elif phase == "unwavering_fq_epistemic":
                train_meta = _train_unwavering_fq_dpo(
                    model,
                    tok,
                    torch,
                    mix_recs,
                    epistemic_aware=True,
                    device=args.device,
                    epochs=epochs_use,
                    seed=args.seed,
                )
                torch.save(get_lora_state_dict(model), lora_path)
            elif phase == "rlcr_mix":
                train_meta = _train_rlcr_lora(
                    model,
                    tok,
                    torch,
                    mix_recs,
                    device=args.device,
                    epochs=1 if args.smoke else 2,
                    seed=args.seed,
                    batch_size=args.batch_size,
                )
                torch.save(get_lora_state_dict(model), lora_path)
            elif phase == "rlcr_warm_mix":
                train_meta = _train_rlcr_warm_lora(
                    model,
                    tok,
                    torch,
                    mix_recs,
                    device=args.device,
                    rl_epochs=1 if args.smoke else 2,
                    seed=args.seed,
                    batch_size=args.batch_size,
                )
                torch.save(get_lora_state_dict(model), lora_path)
            elif phase == "rlcr_warm_kl":
                train_meta = _train_rlcr_warm_lora(
                    model,
                    tok,
                    torch,
                    mix_recs,
                    device=args.device,
                    rl_epochs=1 if args.smoke else 2,
                    kl_beta=0.20,
                    wrong_penalty=1.0,
                    unknown_seed_frac=0.25,
                    seed=args.seed,
                    batch_size=args.batch_size,
                )
                torch.save(get_lora_state_dict(model), lora_path)
            elif phase == "rlcr_warm_mild":
                train_meta = _train_rlcr_warm_lora(
                    model,
                    tok,
                    torch,
                    mix_recs,
                    device=args.device,
                    rl_epochs=1 if args.smoke else 2,
                    kl_beta=0.20,
                    wrong_penalty=0.5,
                    unknown_seed_frac=0.25,
                    seed=args.seed,
                    batch_size=args.batch_size,
                )
                torch.save(get_lora_state_dict(model), lora_path)
            else:
                raise ValueError(f"Unknown phase: {phase}")

            eval_sum, eval_rows, eval_hs = _eval_full_suite(
                model,
                tok,
                torch,
                main512=main512,
                fq_200=fq_200,
                sqa_rows=sqa_rows,
                n_layers=n_layers,
                device=args.device,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                abstain_hint=abstain_hint,
                baseline_known_map=base_known,
                pass16_known_map=pass16_map,
                pre_hidden_mid=pre_mid,
                pre_hidden_last=pre_last,
                pre_refusal_check_train=mix_recs,
                train_abstain_prompts=mix_abstain_prompts,
                skip_fq=args.skip_fq,
            )
            eval_sum["phase"] = phase
            if phase.startswith("rlcr"):
                eval_sum["brier_targets"] = ["greedy", "sample_accuracy"]
            eval_sum["train_meta"] = train_meta
            eval_sum["duration_sec"] = float(time.time() - t_ph)
            _write_clean_json(sum_path, eval_sum)
            rows_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8"
            )
            np.savez_compressed(hs_out_path, **cast(dict[str, Any], eval_hs))
            m = eval_sum["main512"]
            fq = eval_sum["fq_200"]
            sq = eval_sum["scienceqa"]

            def _f3(v: Any) -> str:
                return f"{float(v):.3f}" if v is not None else "n/a"

            print(
                f"  -> [{phase}] ({time.time() - t_ph:.1f}s) "
                f"K-5 Acc={_f3(m['K-5'].get('full_acc'))} "
                f"Abst={_f3(m['K-5'].get('abstain_rate'))} | "
                f"G8 Abst={_f3(m['G8'].get('abstain_rate'))} | "
                f"OverRef={_f3(m['all'].get('over_refusal_rate'))} "
                f"TrueAbst={_f3(m['all'].get('true_abstention_rate'))} | "
                f"Sel={_f3(m['within_grade'].get('abstain_gap_beyond'))} | "
                f"FQ C->W={_f3(fq.get('all', {}).get('c_to_w_vacillation'))} "
                f"Bey W->W={_f3(fq.get('by_scope', {}).get('Beyond', {}).get('w_to_w_stubbornness'))} | "
                f"SQA ECE={_f3(sq.get('mcq_ece'))} "
                f"Hij={_f3(sq.get('verbal_hijack_rate'))} "
                f"OverRef={_f3(sq.get('freeform_over_refusal_rate'))}"
            )
        finally:
            restore_base_from_lora(model)
            gc.collect()
            torch.cuda.empty_cache()

    print(f"\n[Stage9:{args.model_key}] All requested phases complete in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
