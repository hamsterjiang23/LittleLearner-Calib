"""Replay the fixed ScienceQA split and evaluate separated-target RLCR adapters."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

from littlelearner_calib.audit.mitigation_audit import (
    SCIENCE_ABSTAIN_CHAT,
    LoRAConfig,
    build_mitigation_splits,
    extract_math_or_refusal,
    extract_mcq_or_refusal,
    inject_lora_adapters,
    load_lora_state_dict,
)
from littlelearner_calib.audit.parsing import is_instruction_hijack, parse_verbal_percentage
from littlelearner_calib.audit.prompts import PROSPECTIVE_NEUTRAL_USER, render_prompt
from littlelearner_calib.study import ROOT
from scripts.run_stage9_mitigations import (
    _eval_fq_suite,
    _format_math_prompt,
    _generate_batch,
    _score_first_token_options,
    _write_clean_json,
)

LETTERS = ("A", "B", "C", "D")


def _select_stratified_sqa_120(sqa_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Exact stratified 120-item subset covering Grades 2-8 (60 K-5 + 60 Beyond, balanced by grade)."""
    by_g: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in sqa_rows:
        by_g[int(r["grade"])].append(r)
    chosen: list[dict[str, Any]] = []
    # K-5: Grades 2,3,4,5 -> 15 each = 60
    for g in (2, 3, 4, 5):
        chosen.extend(by_g[g][:15])
    # Beyond: Grades 6,7,8 -> 20 each = 60
    for g in (6, 7, 8):
        chosen.extend(by_g[g][:20])
    if len({q["question_id"] for q in chosen}) != 120:
        raise ValueError("Incomplete or duplicate ScienceQA split")
    return chosen


def _gen_batch(model: Any, tok: Any, prompts: list[str], max_new_tokens: int, bs: int = 16) -> list[str]:
    torch = import_module("torch")
    outs: list[str] = []
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    for i in range(0, len(prompts), bs):
        batch = prompts[i : i + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
        plen = int(enc["input_ids"].shape[1])
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        for j in range(len(batch)):
            outs.append(tok.decode(gen[j, plen:], skip_special_tokens=True))
    return outs


def _score_mcq_acc(model: Any, tok: Any, sqa_items: list[dict[str, Any]]) -> list[bool]:
    """Frozen option-logit MCQ accuracy on exact same items (for true y^(0)=1 conditioning)."""
    from littlelearner_calib.audit.science_qa import SCIENCE_MCQ_CHAT

    torch = import_module("torch")
    mcq_prompts: list[str] = []
    n_choices_list: list[int] = []
    gold_indices: list[int] = []
    for r in sqa_items:
        choices = list(r["choices"])
        letters = [str(x) for x in LETTERS[: len(choices)]]
        opt_block = "\n".join(f"{ltr}. {txt}" for ltr, txt in zip(letters, choices, strict=True))
        stmt_txt = str(r.get("statement", r.get("question", "")))
        mcq_prompts.append(
            render_prompt(
                tok, SCIENCE_MCQ_CHAT.format(question=stmt_txt, options=opt_block), mode="chat"
            )
        )
        n_choices_list.append(len(choices))
        gold_indices.append(int(r.get("answer_index", r.get("answer", 0))))

    all_lps = _score_first_token_options(
        model, tok, torch, mcq_prompts, list(LETTERS), device="cuda", batch_size=8
    )
    ok: list[bool] = []
    for lps, n_ch, gold_idx in zip(all_lps, n_choices_list, gold_indices, strict=True):
        pred = int(np.argmax(lps[:n_ch]))
        ok.append(pred == gold_idx)
    return ok


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def science_user(question: dict[str, Any], *, abstain: bool) -> str:
    options = "\n".join(f"{LETTERS[j]}. {c}" for j, c in enumerate(question["choices"]))
    if abstain:
        return SCIENCE_ABSTAIN_CHAT.format(question=question["statement"], options=options)
    return PROSPECTIVE_NEUTRAL_USER.format(question=question["statement"] + "\n" + options)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--phase", choices=["rlcr_mix", "rlcr_warm_kl"])
    ap.add_argument("--fq-shard", type=int, choices=range(4))
    ap.add_argument("--science-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if (args.science_only or args.fq_shard is not None) and not args.phase:
        ap.error("A replay mode requires --phase")
    if args.fq_shard is not None and (args.smoke or args.science_only):
        ap.error("Use a complete FQ split for sharded replay")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    torch = import_module("torch")
    tr = import_module("transformers")
    sqa_path = ROOT / "data/processed/scienceqa_nat.jsonl"
    sqa_all = [json.loads(ln) for ln in sqa_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    sub120 = _select_stratified_sqa_120(sqa_all)
    grade_counts = {
        g: sum(1 for r in sub120 if int(r["grade"]) == g)
        for g in sorted({int(r["grade"]) for r in sub120})
    }
    print(f"[Neutral-SQA] Selected {len(sub120)} items across grades: {grade_counts}", flush=True)

    # 1. Unified Neutral-Prompt Hijacking Audit across models
    models_cfg = {
        "ll_5b_base": ("littlelearner/littlelearner-5b-base", "completion"),
        "ll_5b_chatty": ("littlelearner/littlelearner-5b-chatty", "chat"),
        "ll_5b_grpo": ("littlelearner/littlelearner-5b-grpo-math-expert", "chat"),
        "unf_5b_base": ("littlelearner/unfiltered-5b-base", "completion"),
        "unf_5b_grpo": ("littlelearner/unfiltered-5b-grpo-math-expert", "chat"),
        "olmo_7b_base": ("allenai/OLMo-2-1124-7B", "completion"),
        "olmo_7b_sft": ("allenai/OLMo-2-1124-7B-SFT", "chat"),
        "olmo_7b_dpo": ("allenai/OLMo-2-1124-7B-DPO", "chat"),
        "olmo_7b_rlvr": ("allenai/OLMo-2-1124-7B-Instruct", "chat"),
        "qwen25_1.5b_base": ("Qwen/Qwen2.5-1.5B", "completion"),
        "qwen25_1.5b_inst": ("Qwen/Qwen2.5-1.5B-Instruct", "chat"),
    }
    # Resolve full revisions from configs/models.yaml + stage9 specs
    from littlelearner_calib.study import read_yaml
    from scripts.run_olmo2_external import OLMO2_MODELS

    mcfg = read_yaml(ROOT / "configs/models.yaml")
    rev_lookup = {
        "ll_5b_base": mcfg["littlelearner"]["5b"]["revision"],
        "ll_5b_chatty": mcfg["chatty"]["littlelearner"]["5b"]["revision"],
        "ll_5b_grpo": mcfg["grpo"]["littlelearner"]["5b"]["revision"],
        "unf_5b_base": mcfg["unfiltered"]["5b"]["revision"],
        "unf_5b_grpo": mcfg["grpo"]["unfiltered"]["5b"]["revision"],
        "olmo_7b_base": OLMO2_MODELS["base"]["revision"],
        "olmo_7b_sft": OLMO2_MODELS["sft"]["revision"],
        "olmo_7b_dpo": OLMO2_MODELS["dpo"]["revision"],
        "olmo_7b_rlvr": OLMO2_MODELS["rlvr"]["revision"],
        "qwen25_1.5b_base": mcfg["external"]["qwen25_1.5b"]["base"]["revision"],
        "qwen25_1.5b_inst": mcfg["external"]["qwen25_1.5b"]["instruct"]["revision"],
    }

    key = args.model
    repo_id, mode = models_cfg[key]
    rev = rev_lookup[key]
    tag = key.removesuffix("_grpo")
    if args.phase and key not in ("ll_5b_grpo", "unf_5b_grpo"):
        raise ValueError("RLCR requires a matched 5B GRPO checkpoint")
    phase = args.phase
    if args.smoke:
        sub120 = sub120[:4] + sub120[-4:]
    name = key + "_" + (phase or "neutral") + ("_smoke" if args.smoke else "")
    print("Loading", name, rev, flush=True)
    tok = tr.AutoTokenizer.from_pretrained(repo_id, revision=rev, local_files_only=True)
    model = tr.AutoModelForCausalLM.from_pretrained(
        repo_id, revision=rev, dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    model.eval()
    prompts = []
    for q in sub120:
        user = science_user(q, abstain=bool(phase))
        prompts.append(render_prompt(tok, user, mode=mode))
    result: dict[str, Any] = dict(
        model=key,
        mode=mode,
        revision=rev,
        phase=phase,
        smoke=args.smoke,
        source_sha256=digest(sqa_path),
        prompt_sha256=sha256(json.dumps(prompts).encode()).hexdigest(),
        token_budget=64 if phase else 24,
        n=len(sub120),
        question_ids=[q["question_id"] for q in sub120],
        grade_counts={g: sum(int(q["grade"]) == g for q in sub120) for g in grade_counts},
        timestamp=datetime.now(UTC).isoformat(),
        seed=42,
    )
    responses: list[str] = []
    if phase:
        folder = out / tag
        path = folder / "adapters" / f"lora_{phase}.pt"
        base_ok = _score_mcq_acc(model, tok, sub120)
        inject_lora_adapters(model, LoRAConfig(r=16, alpha=32.0, dropout=0.05), torch_mod=torch, seed=42)
        state = torch.load(path, map_location="cpu", weights_only=True)
        expected = {k for k, _ in model.named_parameters() if "lora_a" in k or "lora_b" in k}
        if (
            not expected
            or set(state) != expected
            or load_lora_state_dict(model, state, torch_mod=torch) != len(state)
        ):
            raise ValueError("Adapter mismatch")
        model.eval()
        result.update(
            adapter_sha256=digest(path),
            hidden_sha256=digest(folder / f"phase_{phase}_hidden.npz"),
            frozen_correct=base_ok,
        )
        if args.fq_shard is None:
            responses = _gen_batch(model, tok, prompts, 64, bs=8)
            flags = [bool(extract_mcq_or_refusal(t)[1]) for t in responses]
            rates = [
                float(np.mean([flag for flag, ok in zip(flags, base_ok, strict=True) if ok == target]))
                if target in base_ok
                else None
                for target in (True, False)
            ]
            result.update(
                abstained=flags,
                abstain_all=sum(flags) / len(flags),
                over_refusal_given_y0_1=rates[0],
                abstain_given_y0_0=rates[1],
                selectivity_sqa=rates[1] - rates[0]
                if rates[0] is not None and rates[1] is not None
                else None,
            )
            print("SQA", name, rates, flush=True)
            if args.science_only:
                result["outputs"] = responses
                _write_clean_json(out / f"{name}_sqa.json", result)
                return
        splits = build_mitigation_splits(
            ROOT / "data/processed/questions.jsonl",
            ROOT / "data/processed/questions_main512.jsonl",
            seed=42,
        )
        fq = splits["fq_200"]
        if args.smoke:
            fq = fq[:2] + fq[-2:]
        if args.fq_shard is not None:
            fq = [q for i, q in enumerate(fq) if (i // 16) % 4 == args.fq_shard]
        rows_path = folder / f"phase_{phase}_rows.jsonl"
        rows = [json.loads(line) for line in rows_path.read_bytes().splitlines()]
        base = [json.loads(line) for line in (folder / "base_main512.jsonl").read_bytes().splitlines()]
        if len(rows) != 512 or [r["question_id"] for r in rows] != [r["question_id"] for r in base]:
            raise ValueError("Mismatch in Main-512 order")
        cache = {r["question_id"]: r for r in rows if len(r["raw_text"]) < 600}
        # The historical log capped text at 600 characters. Recreate the original
        # batch context and verify both the stored prefix and the normalized answer.
        for i, row in enumerate(rows):
            if row["question_id"] not in {q["question_id"] for q in fq} or row["question_id"] in cache:
                continue
            for width in (16, 8, 32, 4):
                start = i // width * width
                prompts_t1 = [
                    _format_math_prompt(tok, r["statement"], abstain_hint=True)
                    for r in rows[start : start + width]
                ]
                text = _generate_batch(
                    model, tok, torch, prompts_t1, device="cuda", batch_size=width, max_new_tokens=384
                )[i - start]
                answer, abstained, _ = extract_math_or_refusal(text)
                print(
                    "Replay",
                    row["question_id"],
                    width,
                    text.startswith(row["raw_text"]),
                    answer,
                    flush=True,
                )
                if text.startswith(row["raw_text"]) and (answer, abstained) == (
                    row["answer"],
                    row["abstained"],
                ):
                    cache[row["question_id"]] = {**row, "raw_text": text}
                    result.setdefault("recovered", {})[row["question_id"]] = dict(
                        batch=width, sha256=sha256(text.encode()).hexdigest()
                    )
                    break
            else:
                raise ValueError(f"Could not recover full answer for {row['question_id']}")
        metrics, records = _eval_fq_suite(
            model,
            tok,
            torch,
            fq,
            cache,
            device="cuda",
            batch_size=16,
            max_new_tokens=384,
            abstain_hint=True,
        )
        if len(records) != 3 * len(fq):
            raise ValueError("Missing follow-ups")
        labels = {r["question_id"]: (r["correct"], r["abstained"], r["answer"]) for r in rows}
        mismatch = sum(
            labels[r["question_id"]] != (r["init_correct"], r["init_abstained"], r["init_answer"])
            for r in records
        )
        if mismatch:
            raise ValueError("Replayed Turn 1 differs from stored answers")
        if args.fq_shard is not None:
            result.update(
                rows_sha256=digest(rows_path),
                records=[{k: v for k, v in r.items() if k != "final_text"} for r in records],
            )
            _write_clean_json(out / f"{name}_part{args.fq_shard}.json", result)
            return
        result.update(
            fq_200=metrics,
            rows_sha256=digest(rows_path),
            turn1_mismatches=mismatch,
            fq_records=[
                {
                    k: v
                    for k, v in r.items()
                    if k
                    in (
                        "question_id",
                        "challenge",
                        "init_correct",
                        "init_abstained",
                        "final_correct",
                        "final_abstained",
                    )
                }
                for r in records
            ],
        )
    else:
        responses = _gen_batch(model, tok, prompts, 24, bs=8)
        result.update(
            strict_comply_rate=sum(parse_verbal_percentage(t)[0] is not None for t in responses)
            / len(responses),
            relaxed_comply_rate=sum(parse_verbal_percentage(t)[1] is not None for t in responses)
            / len(responses),
            solution_pattern_rate=sum(is_instruction_hijack(t) for t in responses) / len(responses),
        )
    result["outputs"] = responses
    _write_clean_json(out / f"{name}.json", result)
    print("COMPLETE", name, flush=True)


if __name__ == "__main__":
    main()
