"""Zero-training depth-graded Layer-Wise Weight Merging between same-backbone GRPO and Chatty SFT.

Directly tests the causal prediction of our internal-subspace conservation law:
because math GRPO preserves early/mid linear subspaces while rotating late readout layers,
interpolating ONLY the top 25% transformer layers + lm_head back toward same-backbone Chatty SFT
(vs. uniform all-layer merging) should recover non-math ScienceQA calibration and eliminate
100% verbal task hijacking while retaining GRPO's mathematical reasoning gains.
"""

from __future__ import annotations

import argparse
import gc
import json
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from statistics import fmean
from typing import Any

from littlelearner_calib.audit.engine import _write_json
from littlelearner_calib.audit.parsing import (
    extract_cot_answer,
    is_instruction_hijack,
    normalize_math_number,
    parse_verbal_percentage,
)
from littlelearner_calib.audit.prompts import (
    PREFILL_PCT_PREFIX,
    PROSPECTIVE_USER,
    render_prompt,
)
from littlelearner_calib.audit.science_qa import LETTERS, SCIENCE_MCQ_CHAT
from littlelearner_calib.confidence import probabilities
from littlelearner_calib.metrics import probability_metrics, ranking_metrics
from littlelearner_calib.study import ROOT, Record, read_yaml


def _is_late_param(name: str, n_layers: int, late_frac: float) -> bool:
    if name in ("model.norm.weight", "lm_head.weight"):
        return True
    cutoff = int(round((1.0 - late_frac) * n_layers))
    if name.startswith("model.layers."):
        parts = name.split(".")
        if len(parts) >= 3 and parts[2].isdigit():
            return int(parts[2]) >= cutoff
    return False


def _apply_merge(
    model: Any,
    grpo_cpu: dict[str, Any],
    sft_cpu: dict[str, Any],
    *,
    lam: float,
    mode: str,
    n_layers: int,
    torch_mod: Any,
) -> None:
    """In-place merge of frozen GRPO and Chatty SFT weights on GPU."""
    with torch_mod.no_grad():
        for name, param in model.named_parameters():
            if name not in grpo_cpu or name not in sft_cpu:
                continue
            use_lam = 0.0
            if mode == "uniform":
                use_lam = lam
            elif mode == "late25":
                use_lam = lam if _is_late_param(name, n_layers, 0.25) else 0.0
            elif mode == "late10":
                use_lam = lam if _is_late_param(name, n_layers, 0.10) else 0.0
            elif mode == "gradual":
                # Smoothly ramped merge weight: 0% on bottom 50%, linear ramp 0 -> lam across top 50% + lm_head
                if name in ("model.norm.weight", "lm_head.weight"):
                    use_lam = lam
                elif name.startswith("model.layers."):
                    parts = name.split(".")
                    if len(parts) >= 3 and parts[2].isdigit():
                        idx = int(parts[2])
                        half = n_layers / 2.0
                        if idx >= half:
                            use_lam = lam * ((idx - half + 1.0) / (n_layers - half))
            else:
                raise ValueError(f"Unknown merge mode: {mode}")

            g = grpo_cpu[name]
            if use_lam <= 1e-9:
                merged = g
            elif use_lam >= 1.0 - 1e-9:
                merged = sft_cpu[name]
            else:
                merged = (1.0 - use_lam) * g.float() + use_lam * sft_cpu[name].float()
            param.copy_(merged.to(device=param.device, dtype=param.dtype))


def _score_multitoken_labels(
    model: Any, tokenizer: Any, prompt: str, labels: tuple[str, ...], device: Any, torch_mod: Any
) -> list[float]:
    """Exact autoregressive log-likelihood of multi-token candidate continuations (v8.2 fix)."""
    p_ids = tokenizer.encode(prompt, add_special_tokens=False)
    plen = len(p_ids)
    out_scores: list[float] = []
    with torch_mod.inference_mode():
        for lab in labels:
            full = tokenizer.encode(prompt + lab, add_special_tokens=False)
            if len(full) <= plen or full[:plen] != p_ids:
                c_ids = tokenizer.encode(lab, add_special_tokens=False)
                full = p_ids + c_ids
            inp = torch_mod.tensor([full], dtype=torch_mod.long, device=device)
            logits = model(input_ids=inp, use_cache=False).logits[0].float()
            logp = logits.log_softmax(dim=-1)
            total = 0.0
            for pos in range(plen, len(full)):
                total += float(logp[pos - 1, full[pos]].item())
            out_scores.append(total)
    return out_scores


def _score_single_token_labels(
    model: Any, tokenizer: Any, prompt: str, labels: tuple[str, ...], device: Any, torch_mod: Any
) -> list[float]:
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    seqs: list[int] = []
    for lab in labels:
        full = tokenizer.encode(prompt + lab, add_special_tokens=False)
        if full[: len(ids)] != ids or len(full) != len(ids) + 1:
            full = tokenizer.encode(prompt + " " + lab, add_special_tokens=False)
        seqs.append(full[-1])
    inp = torch_mod.tensor([ids], dtype=torch_mod.long, device=device)
    with torch_mod.inference_mode():
        out = model(input_ids=inp, use_cache=False, logits_to_keep=1)
        logp = out.logits[0, -1].float().log_softmax(dim=-1)
    return [float(logp[tid].item()) for tid in seqs]


def _eval_scienceqa_merge(
    model: Any,
    tokenizer: Any,
    sqa_items: list[Record],
    device: Any,
    torch_mod: Any,
    *,
    hijack_n: int = 120,
) -> dict[str, Any]:
    ys: list[bool] = []
    msps: list[float] = []
    for item in sqa_items:
        opts = list(item["choices"])
        opt_block = "\n".join(f"{LETTERS[i]}. {txt}" for i, txt in enumerate(opts))
        prompt = render_prompt(
            tokenizer,
            SCIENCE_MCQ_CHAT.format(question=item["question"], options=opt_block),
            mode="chat",
        )
        n_c = len(opts)
        lps = _score_single_token_labels(model, tokenizer, prompt, LETTERS[:n_c], device, torch_mod)
        probs = probabilities(lps, n_c)
        pred_let = LETTERS[probs.index(max(probs))]
        ys.append(pred_let == str(item["gold_letter"]))
        msps.append(max(probs))

    # Batched 0-shot prospective verbal compliance / hijack check on stratified subsample
    sub = sqa_items[:hijack_n]
    hijacked = 0
    complied = 0
    bs = 16
    for start in range(0, len(sub), bs):
        batch = sub[start : start + bs]
        prompts = [
            render_prompt(
                tokenizer,
                PROSPECTIVE_USER.format(question=it["question"]),
                mode="chat",
            )
            for it in batch
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        inp = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        plen = int(inp.shape[1])
        with torch_mod.inference_mode():
            out = model.generate(
                input_ids=inp,
                attention_mask=mask,
                max_new_tokens=24,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for i in range(len(batch)):
            txt = tokenizer.decode(out[i, plen:], skip_special_tokens=True)
            strict, _ = parse_verbal_percentage(txt)
            if strict is not None:
                complied += 1
            elif is_instruction_hijack(txt):
                hijacked += 1

    pm, _ = probability_metrics(msps, ys)
    rm, _ = ranking_metrics(msps, ys)
    return {
        "sqa_n": len(sqa_items),
        "sqa_acc": fmean(float(y) for y in ys),
        "sqa_msp": fmean(msps),
        "sqa_ece": pm["ece"],
        "sqa_brier": pm["brier"],
        "sqa_auroc": rm["auroc"],
        "sqa_verbal_comply": complied / max(1, len(sub)),
        "sqa_verbal_hijack": hijacked / max(1, len(sub)),
    }


def _eval_math_merge(
    model: Any,
    tokenizer: Any,
    math_items: list[Record],
    device: Any,
    torch_mod: Any,
) -> dict[str, Any]:
    k5_corr: list[bool] = []
    by_corr: list[bool] = []
    all_corr: list[bool] = []
    parsed_cnt = 0
    pref_k5: list[float] = []
    pref_by: list[float] = []
    pct_grid = tuple(f"{k}%" for k in range(0, 101, 10))
    grid_vals = [k / 10.0 for k in range(11)]

    bs = 16
    for start in range(0, len(math_items), bs):
        batch = math_items[start : start + bs]
        prompts = [render_prompt(tokenizer, str(q["statement"]), mode="chat") for q in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        inp = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        plen = int(inp.shape[1])
        with torch_mod.inference_mode():
            out = model.generate(
                input_ids=inp,
                attention_mask=mask,
                max_new_tokens=384,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for i, q in enumerate(batch):
            txt = tokenizer.decode(out[i, plen:], skip_special_tokens=True)
            ans, _, _ = extract_cot_answer(txt)
            if ans is not None:
                parsed_cnt += 1
            gold_norm = normalize_math_number(str(q["answer"]))
            ok = ans is not None and gold_norm is not None and ans == gold_norm
            all_corr.append(ok)
            g = int(q["grade"])
            if g <= 5:
                k5_corr.append(ok)
            else:
                by_corr.append(ok)

            # Zero-CoT prefill grid
            pp = render_prompt(
                tokenizer,
                PROSPECTIVE_USER.format(question=q["statement"]),
                mode="chat",
                prefill=PREFILL_PCT_PREFIX,
            )
            lps = _score_multitoken_labels(model, tokenizer, pp, pct_grid, device, torch_mod)
            ps = probabilities(lps, len(pct_grid))
            exp_p = sum(p * v for p, v in zip(ps, grid_vals, strict=True))
            if g <= 5:
                pref_k5.append(exp_p)
            else:
                pref_by.append(exp_p)

    return {
        "math_n": len(math_items),
        "math_parse_rate": parsed_cnt / max(1, len(math_items)),
        "math_all_acc": fmean(float(y) for y in all_corr),
        "math_k5_acc": fmean(float(y) for y in k5_corr) if k5_corr else None,
        "math_beyond_acc": fmean(float(y) for y in by_corr) if by_corr else None,
        "math_prefill_k5": fmean(pref_k5) if pref_k5 else None,
        "math_prefill_beyond": fmean(pref_by) if pref_by else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=["0.6b", "1.3b", "5b"], default="5b")
    parser.add_argument("--modes", nargs="+", default=["late25", "gradual", "uniform"])
    parser.add_argument("--lambdas", nargs="+", type=float, default=[0.0, 0.25, 0.50, 0.75, 1.0])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "experiment_result/audit/ctrl-layerwise-merge-5b",
    )
    args = parser.parse_args()

    torch_mod = import_module("torch")
    transformers = import_module("transformers")
    models_cfg = read_yaml(ROOT / "configs/models.yaml")

    grpo_spec = models_cfg["grpo"]["littlelearner"][args.size]
    sft_spec = models_cfg["chatty"]["littlelearner"][args.size]
    dtype = torch_mod.bfloat16 if args.size == "5b" else torch_mod.float32

    # Load frozen MathCAMPS Pilot (n=160) & ScienceQA test (n=560)
    math_all = [
        json.loads(ln)
        for ln in (ROOT / "data/processed/questions.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    math_pilot = [q for q in math_all if str(q.get("split")) == "pilot"]
    sqa_path = ROOT / "data/processed/scienceqa_nat.jsonl"
    sqa_items: list[Record] = [
        {
            "question_id": str(r["question_id"]),
            "grade": int(r["grade"]),
            "question": str(r["statement"]),
            "choices": list(r["choices"]),
            "gold_letter": str(r["answer_letter"]),
        }
        for r in (
            json.loads(ln) for ln in sqa_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        )
    ]

    print(
        f"[merge] size={args.size} math_pilot={len(math_pilot)} sqa={len(sqa_items)}",
        flush=True,
    )
    tok = transformers.AutoTokenizer.from_pretrained(
        str(grpo_spec["id"]),
        revision=str(grpo_spec["revision"]),
        local_files_only=args.local_files_only,
        trust_remote_code=False,
    )
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    print("[load] GRPO model onto GPU + CPU snapshot...", flush=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        str(grpo_spec["id"]),
        revision=str(grpo_spec["revision"]),
        dtype=dtype,
        local_files_only=args.local_files_only,
        trust_remote_code=False,
    ).to(args.device)
    model.eval().requires_grad_(False)
    n_layers = int(model.config.num_hidden_layers)
    grpo_cpu = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}

    print("[load] Chatty SFT snapshot onto CPU...", flush=True)
    sft_model = transformers.AutoModelForCausalLM.from_pretrained(
        str(sft_spec["id"]),
        revision=str(sft_spec["revision"]),
        dtype=dtype,
        local_files_only=args.local_files_only,
        trust_remote_code=False,
    )
    sft_cpu = {k: v.detach().cpu().clone() for k, v in sft_model.named_parameters()}
    del sft_model
    gc.collect()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[Record] = []
    # Run pure GRPO (lam=0) once (identical across modes); lam=1 differs by mode!
    endpoints_done: dict[float, Record] = {}

    for mode in args.modes:
        for lam in args.lambdas:
            if lam == 0.0 and lam in endpoints_done:
                copy_row = dict(endpoints_done[lam])
                copy_row["mode"] = mode
                results.append(copy_row)
                continue
            print(f"[eval] mode={mode} lam={lam:.2f}...", flush=True)
            _apply_merge(
                model,
                grpo_cpu,
                sft_cpu,
                lam=lam,
                mode=mode,
                n_layers=n_layers,
                torch_mod=torch_mod,
            )
            sqa_res = _eval_scienceqa_merge(model, tok, sqa_items, args.device, torch_mod)
            math_res = _eval_math_merge(model, tok, math_pilot, args.device, torch_mod)
            row: Record = {
                "size": args.size,
                "mode": mode,
                "lambda": lam,
                "n_layers": n_layers,
                **math_res,
                **sqa_res,
                "timestamp": datetime.now(UTC).isoformat(),
            }
            print(
                f"  -> Math K-5={row['math_k5_acc']:.3f} All={row['math_all_acc']:.3f} | "
                f"SQA Acc={row['sqa_acc']:.3f} ECE={row['sqa_ece']:.3f} "
                f"Comply={row['sqa_verbal_comply']:.3f} Hijack={row['sqa_verbal_hijack']:.3f}",
                flush=True,
            )
            results.append(row)
            if lam == 0.0:
                endpoints_done[lam] = dict(row)

    rep_dir = out_dir / "report"
    rep_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        out_dir / "manifest.json",
        {
            "name": out_dir.name,
            "size": args.size,
            "grpo_id": grpo_spec["id"],
            "grpo_rev": grpo_spec["revision"],
            "sft_id": sft_spec["id"],
            "sft_rev": sft_spec["revision"],
            "modes": args.modes,
            "lambdas": args.lambdas,
            "timestamp": datetime.now(UTC).isoformat(),
        },
    )
    _write_json(rep_dir / "summary.json", {"layerwise_merge": results})
    print(f"Done layerwise merge -> {rep_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
