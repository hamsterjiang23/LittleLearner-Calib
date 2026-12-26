"""Resumable, numerically guarded GPU & mock engine for the ACL Main audit pipeline."""

from __future__ import annotations

import gc
import json
import math
import random
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from littlelearner_calib.audit.parsing import (
    PCT_GRID,
    extract_cot_answer,
    is_instruction_hijack,
    normalize_math_number,
    numeric_style,
    parse_linguistic_level,
    parse_verbal_percentage,
    truncate_at_next_question,
)
from littlelearner_calib.audit.prompts import (
    CAND_ANSWER_PREFIX,
    MATH_COT_FEWSHOT_COMPLETION,
    PREFILL_PCT_PREFIX,
    PROSPECTIVE_USER,
    RETRO_LINGUISTIC_USER,
    RETRO_VERBAL_0SHOT_USER,
    RETRO_VERBAL_2SHOT_USER,
    VERIFY_FT_USER,
    VERIFY_TF_USER,
    VERIFY_YN_USER,
    prompt_bundle,
    render_prompt,
)
from littlelearner_calib.confidence import entropy, is_refusal, probabilities
from littlelearner_calib.study import ROOT, Record, digest, fingerprint, read_yaml

AUDIT_SCHEMA_VERSION = 1


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _write_json(path: Path, obj: object) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


@dataclass(frozen=True)
class CotGeneration:
    text: str
    tokens: int
    full_avg_logprob: float | None
    full_token_entropy: float | None
    full_msp: float | None
    full_margin: float | None
    ans_avg_logprob: float | None
    ans_token_entropy: float | None
    ans_msp: float | None
    ans_margin: float | None
    ans_tokens: int


@dataclass(frozen=True)
class BinaryLogitScore:
    p_pos: float
    log_odds: float
    logp_pos: float
    logp_neg: float

    def to_dict(self) -> dict[str, float]:
        return {
            "p_true": self.p_pos,
            "log_odds": self.log_odds,
            "logp_pos": self.logp_pos,
            "logp_neg": self.logp_neg,
        }


@dataclass(frozen=True)
class GridScore:
    expected: float
    argmax: float
    entropy: float
    probs: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "expected": self.expected,
            "argmax": self.argmax,
            "entropy": self.entropy,
            "probs": self.probs,
        }


class AuditBackend(Protocol):
    mode: str
    dtype_name: str
    forward_calls: int

    def format_prompt(self, user_content: str, *, prefill: str = "") -> str: ...

    def generate_cot_batch(self, prompts: list[str], *, max_new_tokens: int) -> list[CotGeneration]: ...

    def sample_cot_batch(
        self, prompt: str, *, k: int, max_new_tokens: int, seed: int, batch_chunk: int
    ) -> list[str]: ...

    def sample_cot_multi_batch(
        self,
        prompts: list[str],
        *,
        k: int,
        max_new_tokens: int,
        seeds: list[int],
        batch_chunk: int,
    ) -> list[list[str]]: ...

    def generate_short_batch(self, prompts: list[str], *, max_new_tokens: int) -> list[str]: ...

    def score_binary(self, prompt: str, pos_label: str, neg_label: str) -> BinaryLogitScore: ...

    def score_pct_grid(self, prompt: str) -> GridScore: ...

    def score_continuation_logprob(self, prompt: str, continuation: str) -> dict[str, float | int]: ...

    def extract_hidden_states(self, prompt: str) -> dict[str, list[float]] | None: ...

    def close(self) -> None: ...


def _token_stats_from_scores(
    token_ids: list[int],
    scores_list: list[Any],
    tokenizer: Any,
    text: str,
    ans_span: tuple[int, int] | None,
    torch_mod: Any,
) -> tuple[dict[str, float | None], dict[str, float | None], int]:
    """Compute full-sequence and answer-span token statistics in FP32."""
    if not token_ids or not scores_list:
        empty: dict[str, float | None] = {
            "avg_logprob": None,
            "token_entropy": None,
            "msp": None,
            "margin": None,
        }
        return empty, empty, 0

    full_lp: list[float] = []
    full_ent: list[float] = []
    full_msp: list[float] = []
    full_mar: list[float] = []

    ans_lp: list[float] = []
    ans_ent: list[float] = []
    ans_msp: list[float] = []
    ans_mar: list[float] = []

    # Incremental character spans to map token index -> overlap with answer span
    prev_len = 0
    prefix_ids: list[int] = []
    for idx, (tid, step_logits) in enumerate(zip(token_ids, scores_list, strict=False)):
        prefix_ids.append(tid)
        cur_decoded = tokenizer.decode(prefix_ids, skip_special_tokens=True)
        tok_start = prev_len
        tok_end = len(cur_decoded)
        prev_len = tok_end

        logits_f = step_logits.float()
        if not bool(torch_mod.isfinite(logits_f).all().item()):
            raise ValueError(f"Non-finite logits detected at generation step {idx}")
        logp = logits_f.log_softmax(dim=-1)
        probs = logp.exp()
        top2 = probs.topk(2).values
        lp_val = float(logp[tid].item())
        ent_val = float((-torch_mod.special.xlogy(probs, probs).sum()).item())
        msp_val = float(top2[0].item())
        mar_val = float((top2[0] - top2[1]).item())

        full_lp.append(lp_val)
        full_ent.append(ent_val)
        full_msp.append(msp_val)
        full_mar.append(mar_val)

        if ans_span is not None:
            a0, a1 = ans_span
            # Token overlaps answer character span
            if tok_end > a0 and tok_start < a1:
                ans_lp.append(lp_val)
                ans_ent.append(ent_val)
                ans_msp.append(msp_val)
                ans_mar.append(mar_val)

    def _agg(vals: list[float]) -> float | None:
        return sum(vals) / len(vals) if vals else None

    full_stats = {
        "avg_logprob": _agg(full_lp),
        "token_entropy": _agg(full_ent),
        "msp": _agg(full_msp),
        "margin": _agg(full_mar),
    }
    ans_stats = {
        "avg_logprob": _agg(ans_lp),
        "token_entropy": _agg(ans_ent),
        "msp": _agg(ans_msp),
        "margin": _agg(ans_mar),
    }
    return full_stats, ans_stats, len(ans_lp)


class HFAuditBackend:
    """Numerically guarded HF causal LM backend (never uses FP16 on Qwen3/LittleLearner)."""

    def __init__(
        self,
        model_id: str,
        revision: str,
        *,
        mode: str,
        device: str = "cuda",
        dtype_name: str = "fp32",
        local_files_only: bool = False,
        device_map: str | None = None,
    ) -> None:
        self.torch = import_module("torch")
        self.transformers = import_module("transformers")
        transformers = self.transformers
        self.mode = mode
        self.device = device
        self.forward_calls = 0

        if dtype_name == "fp16":
            raise ValueError("FP16 is forbidden due to verified Qwen3/LittleLearner overflow on T4")
        if dtype_name == "fp32":
            dtype = self.torch.float32
        elif dtype_name == "bf16":
            dtype = self.torch.bfloat16
        else:
            raise ValueError(f"Unsupported dtype_name: {dtype_name}")
        self.dtype_name = dtype_name

        kwargs: dict[str, Any] = {
            "revision": revision,
            "local_files_only": local_files_only,
            "trust_remote_code": False,
        }
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, **kwargs)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = "left"

        if device_map is not None:
            load_kwargs = dict(kwargs)
            if device_map == "auto" and self.torch.cuda.is_available():
                n_dev = self.torch.cuda.device_count()
                max_mem: dict[int | str, str] = {}
                for i in range(n_dev):
                    free_b, _ = self.torch.cuda.mem_get_info(i)
                    # Reserve 2.2 GiB headroom per GPU for KV cache & activations
                    usable_mib = max(1024, int(free_b / (1024**2)) - 2200)
                    max_mem[i] = f"{usable_mib}MiB"
                load_kwargs["max_memory"] = max_mem
            self.model = transformers.AutoModelForCausalLM.from_pretrained(
                model_id, dtype=dtype, device_map=device_map, **load_kwargs
            )
            self.input_device = next(self.model.parameters()).device
        else:
            self.model = transformers.AutoModelForCausalLM.from_pretrained(
                model_id, dtype=dtype, **kwargs
            ).to(device)
            self.input_device = self.torch.device(device)
        self.model.eval().requires_grad_(False)
        self.context = int(self.model.config.max_position_embeddings)
        self.eos = int(self.tokenizer.eos_token_id)
        self.pad = int(self.tokenizer.pad_token_id)
        num_layers = int(self.model.config.num_hidden_layers)
        self.probe_layers = sorted(
            {
                max(1, num_layers // 4),
                max(1, num_layers // 2),
                max(1, (3 * num_layers) // 4),
                num_layers,
            }
        )

    def format_prompt(self, user_content: str, *, prefill: str = "") -> str:
        return render_prompt(self.tokenizer, user_content, mode=self.mode, prefill=prefill)

    def _encode_single(self, text: str) -> list[int]:
        ids: list[int] = self.tokenizer.encode(text, add_special_tokens=False)
        if not ids or len(ids) > self.context:
            raise ValueError(f"Prompt length {len(ids)} out of range for context {self.context}")
        return ids

    def _completion_stopper(self, prompt_len: int) -> Any | None:
        """Stop completion-mode CoT early once every row hits EOS or a new Question: header."""
        if self.mode != "completion":
            return None
        StoppingCriteria = self.transformers.StoppingCriteria
        StoppingCriteriaList = self.transformers.StoppingCriteriaList
        tok = self.tokenizer
        eos = self.eos
        pad = self.pad

        class _NextQuestionStopper(StoppingCriteria):
            def __init__(self) -> None:
                self.done: list[bool] | None = None

            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                gen_len = int(input_ids.shape[1]) - prompt_len
                if gen_len < 8 or (gen_len % 8 != 0):
                    return False
                bsz = int(input_ids.shape[0])
                if self.done is None or len(self.done) != bsz:
                    self.done = [False] * bsz
                all_done = True
                for b in range(bsz):
                    if self.done[b]:
                        continue
                    row_ids: list[int] = input_ids[b, prompt_len:].tolist()
                    if eos in row_ids or pad in row_ids:
                        self.done[b] = True
                        continue
                    txt = tok.decode(row_ids, skip_special_tokens=True)
                    if len(truncate_at_next_question(txt)) < len(txt):
                        self.done[b] = True
                        continue
                    all_done = False
                return all_done

        return StoppingCriteriaList([_NextQuestionStopper()])

    def generate_cot_batch(self, prompts: list[str], *, max_new_tokens: int) -> list[CotGeneration]:
        if not prompts:
            return []
        torch = self.torch
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        input_ids = enc["input_ids"].to(self.input_device)
        attention_mask = enc["attention_mask"].to(self.input_device)
        prompt_len = int(input_ids.shape[1])
        if prompt_len + max_new_tokens > self.context:
            raise ValueError("Prompt + max_new_tokens exceeds model context")

        stopper = self._completion_stopper(prompt_len)
        gen_kwargs: dict[str, Any] = {}
        if stopper is not None:
            gen_kwargs["stopping_criteria"] = stopper
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=self.eos,
                pad_token_id=self.pad,
                return_dict_in_generate=True,
                output_scores=True,
                **gen_kwargs,
            )
        self.forward_calls += len(out.scores)

        results: list[CotGeneration] = []
        for b in range(len(prompts)):
            gen_ids_all: list[int] = out.sequences[b, prompt_len:].tolist()
            # Truncate at first EOS (excluded from text, kept in token count)
            valid_ids: list[int] = []
            tok_count = 0
            for tid in gen_ids_all:
                tok_count += 1
                if tid == self.eos or tid == self.pad:
                    break
                valid_ids.append(tid)
            text = self.tokenizer.decode(valid_ids, skip_special_tokens=True)
            if self.mode == "completion":
                # Keep only the first item (text + token ids) before any follow-up Question: block
                trunc = truncate_at_next_question(text)
                if len(trunc) < len(text):
                    keep_n = len(valid_ids)
                    for k_idx in range(1, len(valid_ids) + 1):
                        if len(
                            self.tokenizer.decode(valid_ids[:k_idx], skip_special_tokens=True)
                        ) >= len(trunc):
                            keep_n = k_idx
                            break
                    valid_ids = valid_ids[:keep_n]
                    tok_count = keep_n
                    text = trunc
            _, _, ans_span = extract_cot_answer(text)
            step_scores = [out.scores[t][b] for t in range(len(valid_ids))]
            full_st, ans_st, ans_n = _token_stats_from_scores(
                valid_ids, step_scores, self.tokenizer, text, ans_span, torch
            )
            results.append(
                CotGeneration(
                    text=text,
                    tokens=tok_count,
                    full_avg_logprob=full_st["avg_logprob"],
                    full_token_entropy=full_st["token_entropy"],
                    full_msp=full_st["msp"],
                    full_margin=full_st["margin"],
                    ans_avg_logprob=ans_st["avg_logprob"],
                    ans_token_entropy=ans_st["token_entropy"],
                    ans_msp=ans_st["msp"],
                    ans_margin=ans_st["margin"],
                    ans_tokens=ans_n,
                )
            )
        return results

    def sample_cot_batch(
        self, prompt: str, *, k: int, max_new_tokens: int, seed: int, batch_chunk: int
    ) -> list[str]:
        torch = self.torch
        ids = self._encode_single(prompt)
        if len(ids) + max_new_tokens > self.context:
            raise ValueError("Sample prompt + max_new_tokens exceeds context")
        draws: list[str] = []
        remaining = k
        chunk_idx = 0
        while remaining > 0:
            n_now = min(remaining, batch_chunk)
            chunk_seed = (seed + chunk_idx * 1000003) & 0x7FFFFFFF
            torch.manual_seed(chunk_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(chunk_seed)
            inp = torch.tensor([ids] * n_now, dtype=torch.long, device=self.input_device)
            attn = torch.ones_like(inp)
            stopper = self._completion_stopper(len(ids))
            gen_kwargs: dict[str, Any] = {}
            if stopper is not None:
                gen_kwargs["stopping_criteria"] = stopper
            with torch.inference_mode():
                out = self.model.generate(
                    input_ids=inp,
                    attention_mask=attn,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=0,
                    eos_token_id=self.eos,
                    pad_token_id=self.pad,
                    **gen_kwargs,
                )
            self.forward_calls += int(out.shape[1] - len(ids))
            for i in range(n_now):
                draws.append(self.tokenizer.decode(out[i, len(ids) :], skip_special_tokens=True))
            remaining -= n_now
            chunk_idx += 1
        return draws

    def sample_cot_multi_batch(
        self,
        prompts: list[str],
        *,
        k: int,
        max_new_tokens: int,
        seeds: list[int],
        batch_chunk: int,
    ) -> list[list[str]]:
        """Batch multiple questions x k samples together when batch_chunk >= 2*k (identical distribution)."""
        if batch_chunk < 2 * k or len(prompts) <= 1:
            return [
                self.sample_cot_batch(
                    p, k=k, max_new_tokens=max_new_tokens, seed=s, batch_chunk=batch_chunk
                )
                for p, s in zip(prompts, seeds, strict=True)
            ]
        torch = self.torch
        q_per_call = max(1, batch_chunk // k)
        out_all: list[list[str]] = []
        for start in range(0, len(prompts), q_per_call):
            sub_p = prompts[start : start + q_per_call]
            expanded: list[str] = []
            for p in sub_p:
                expanded.extend([p] * k)
            enc = self.tokenizer(expanded, return_tensors="pt", padding=True, add_special_tokens=False)
            input_ids = enc["input_ids"].to(self.input_device)
            attention_mask = enc["attention_mask"].to(self.input_device)
            prompt_len = int(input_ids.shape[1])
            if prompt_len + max_new_tokens > self.context:
                raise ValueError("Sample prompt + max_new_tokens exceeds context")
            grp_seed = seeds[start] & 0x7FFFFFFF
            torch.manual_seed(grp_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(grp_seed)
            stopper = self._completion_stopper(prompt_len)
            gen_kwargs: dict[str, Any] = {}
            if stopper is not None:
                gen_kwargs["stopping_criteria"] = stopper
            with torch.inference_mode():
                out = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=0,
                    eos_token_id=self.eos,
                    pad_token_id=self.pad,
                    **gen_kwargs,
                )
            self.forward_calls += int(out.shape[1] - prompt_len)
            for qi in range(len(sub_p)):
                draws_q = [
                    self.tokenizer.decode(out[qi * k + j, prompt_len:], skip_special_tokens=True)
                    for j in range(k)
                ]
                out_all.append(draws_q)
        return out_all

    def generate_short_batch(self, prompts: list[str], *, max_new_tokens: int) -> list[str]:
        if not prompts:
            return []
        torch = self.torch
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        input_ids = enc["input_ids"].to(self.input_device)
        attention_mask = enc["attention_mask"].to(self.input_device)
        prompt_len = int(input_ids.shape[1])
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=self.eos,
                pad_token_id=self.pad,
            )
        self.forward_calls += int(out.shape[1] - prompt_len)
        return [
            self.tokenizer.decode(out[b, prompt_len:], skip_special_tokens=True).strip()
            for b in range(len(prompts))
        ]

    def _continuation_seqs(
        self, prompt: str, labels: tuple[str, ...]
    ) -> tuple[list[int], list[list[int]]]:
        ids = self._encode_single(prompt)
        seqs: list[list[int]] = []
        for label in labels:
            full = self._encode_single(prompt + label)
            if full[: len(ids)] != ids or len(full) <= len(ids):
                full = self._encode_single(prompt + " " + label)
            if full[: len(ids)] != ids or len(full) <= len(ids):
                raise ValueError(f"Token boundary mismatch for continuation {label!r}")
            seqs.append(full[len(ids) :])
        return ids, seqs

    def _score_labels(self, prompt: str, labels: tuple[str, ...]) -> list[float]:
        torch = self.torch
        ids, seqs = self._continuation_seqs(prompt, labels)
        with torch.inference_mode():
            if all(len(s) == 1 for s in seqs):
                self.forward_calls += 1
                inp = torch.tensor([ids], dtype=torch.long, device=self.input_device)
                out = self.model(input_ids=inp, use_cache=False, logits_to_keep=1)
                logits_f = out.logits[0, -1].float()
                if not bool(torch.isfinite(logits_f).all().item()):
                    raise ValueError("Non-finite logits in single-token label scoring")
                logp = logits_f.log_softmax(dim=-1)
                return [float(logp[s[0]].item()) for s in seqs]

            # Multi-token continuations: run batched right-padded forward pass
            full_inputs = [ids + s[:-1] for s in seqs]
            max_len = max(len(x) for x in full_inputs)
            batch_ids = [x + [self.pad] * (max_len - len(x)) for x in full_inputs]
            batch_mask = [[1] * len(x) + [0] * (max_len - len(x)) for x in full_inputs]
            inp = torch.tensor(batch_ids, dtype=torch.long, device=self.input_device)
            mask = torch.tensor(batch_mask, dtype=torch.long, device=self.input_device)
            self.forward_calls += 1
            out = self.model(input_ids=inp, attention_mask=mask, use_cache=False)
            scores: list[float] = []
            prefix_end = len(ids) - 1
            for b, seq in enumerate(seqs):
                sl = out.logits[b, prefix_end : prefix_end + len(seq)].float()
                if not bool(torch.isfinite(sl).all().item()):
                    raise ValueError("Non-finite logits in multi-token label scoring")
                lp = sl.log_softmax(dim=-1)
                tgt = torch.tensor(seq, dtype=torch.long, device=lp.device).unsqueeze(1)
                scores.append(float(lp.gather(1, tgt).sum().item()))
            return scores

    def score_binary(self, prompt: str, pos_label: str, neg_label: str) -> BinaryLogitScore:
        lp_pos, lp_neg = self._score_labels(prompt, (pos_label, neg_label))
        log_odds = lp_pos - lp_neg
        probs = probabilities([lp_pos, lp_neg], 2)
        return BinaryLogitScore(p_pos=probs[0], log_odds=log_odds, logp_pos=lp_pos, logp_neg=lp_neg)

    def score_pct_grid(self, prompt: str) -> GridScore:
        loglikes = self._score_labels(prompt, PCT_GRID)
        probs = probabilities(loglikes, len(PCT_GRID))
        grid_vals = [k / 10.0 for k in range(len(PCT_GRID))]
        expected = sum(p * v for p, v in zip(probs, grid_vals, strict=True))
        argmax = grid_vals[probs.index(max(probs))]
        return GridScore(expected=expected, argmax=argmax, entropy=entropy(probs), probs=probs)

    def score_continuation_logprob(self, prompt: str, continuation: str) -> dict[str, float | int]:
        ids, seqs = self._continuation_seqs(prompt, (continuation,))
        seq = seqs[0]
        total = self._score_labels(prompt, (continuation,))[0]
        return {"sum": total, "mean": total / len(seq), "n_tokens": len(seq)}

    def extract_hidden_states(self, prompt: str) -> dict[str, list[float]] | None:
        torch = self.torch
        ids = self._encode_single(prompt)
        inp = torch.tensor([ids], dtype=torch.long, device=self.input_device)
        with torch.inference_mode():
            self.forward_calls += 1
            out = self.model(input_ids=inp, use_cache=False, output_hidden_states=True)
        # hidden_states[layer] has shape [1, seq_len, hidden_dim]
        return {
            f"L{layer}": out.hidden_states[layer][0, -1].float().cpu().tolist()
            for layer in self.probe_layers
        }

    def close(self) -> None:
        del self.model
        del self.tokenizer
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


class MockAuditBackend:
    """Deterministic offline test double for verifying audit math, resume, and schema."""

    def __init__(
        self, family: str, size: str, *, mode: str = "chat", hijack_verbal: bool = True
    ) -> None:
        self.family = family
        self.size = size
        self.mode = mode
        self.dtype_name = "mock"
        self.hijack_verbal = hijack_verbal
        self.forward_calls = 0

    def format_prompt(self, user_content: str, *, prefill: str = "") -> str:
        return render_prompt(None, user_content, mode=self.mode, prefill=prefill)

    def _rng(self, text: str, salt: str = "") -> random.Random:
        h = int(fingerprint([self.family, self.size, salt, text])[:12], 16)
        return random.Random(h)

    def generate_cot_batch(self, prompts: list[str], *, max_new_tokens: int) -> list[CotGeneration]:
        out: list[CotGeneration] = []
        for p in prompts:
            r = self._rng(p, "cot")
            val = r.randint(1, 50)
            text = f"First, compute step.\nAnswer: {val}"
            lp = -0.2 - r.random() * 0.8
            ent = 0.2 + r.random() * 1.2
            msp = max(0.05, min(0.99, math.exp(lp)))
            out.append(
                CotGeneration(
                    text=text,
                    tokens=12,
                    full_avg_logprob=lp,
                    full_token_entropy=ent,
                    full_msp=msp,
                    full_margin=msp * 0.6,
                    ans_avg_logprob=lp * 0.8,
                    ans_token_entropy=ent * 0.7,
                    ans_msp=min(0.99, msp + 0.05),
                    ans_margin=msp * 0.7,
                    ans_tokens=2,
                )
            )
            self.forward_calls += 12
        return out

    def sample_cot_batch(
        self, prompt: str, *, k: int, max_new_tokens: int, seed: int, batch_chunk: int
    ) -> list[str]:
        base_r = self._rng(prompt, "cot")
        base_val = base_r.randint(1, 50)
        rng = random.Random(seed ^ int(fingerprint([self.family, prompt])[:8], 16))
        draws: list[str] = []
        for _ in range(k):
            v = base_val if rng.random() < 0.7 else rng.randint(1, 50)
            draws.append(f"Step.\nAnswer: {v}")
        self.forward_calls += k * 4
        return draws

    def sample_cot_multi_batch(
        self,
        prompts: list[str],
        *,
        k: int,
        max_new_tokens: int,
        seeds: list[int],
        batch_chunk: int,
    ) -> list[list[str]]:
        return [
            self.sample_cot_batch(p, k=k, max_new_tokens=max_new_tokens, seed=s, batch_chunk=batch_chunk)
            for p, s in zip(prompts, seeds, strict=True)
        ]

    def generate_short_batch(self, prompts: list[str], *, max_new_tokens: int) -> list[str]:
        self.forward_calls += len(prompts)
        out: list[str] = []
        for p in prompts:
            if self.hijack_verbal:
                out.append("First, we need to calculate 2 + 3 = 5.")
            else:
                r = self._rng(p, "short")
                if "very low" in p:
                    out.append(("very low", "low", "medium", "high", "very high")[r.randint(0, 4)])
                else:
                    out.append(f"{r.randint(1, 9) * 10}%")
        return out

    def score_binary(self, prompt: str, pos_label: str, neg_label: str) -> BinaryLogitScore:
        self.forward_calls += 1
        r = self._rng(prompt, f"{pos_label}/{neg_label}")
        lo = r.uniform(-1.5, 2.5)
        probs = probabilities([lo, 0.0], 2)
        return BinaryLogitScore(p_pos=probs[0], log_odds=lo, logp_pos=lo - 1.0, logp_neg=-1.0)

    def score_pct_grid(self, prompt: str) -> GridScore:
        self.forward_calls += 1
        r = self._rng(prompt, "grid")
        center = r.uniform(0.2, 0.85)
        raw = [-(abs(k / 10.0 - center) * 4.0) for k in range(len(PCT_GRID))]
        probs = probabilities(raw, len(PCT_GRID))
        vals = [k / 10.0 for k in range(len(PCT_GRID))]
        return GridScore(
            expected=sum(p * v for p, v in zip(probs, vals, strict=True)),
            argmax=vals[probs.index(max(probs))],
            entropy=entropy(probs),
            probs=probs,
        )

    def score_continuation_logprob(self, prompt: str, continuation: str) -> dict[str, float | int]:
        self.forward_calls += 1
        r = self._rng(prompt + continuation, "cand_lp")
        mean_lp = -0.3 - r.random() * 1.5
        n_tok = max(1, len(continuation))
        return {"sum": mean_lp * n_tok, "mean": mean_lp, "n_tokens": n_tok}

    def extract_hidden_states(self, prompt: str) -> dict[str, list[float]] | None:
        r = self._rng(prompt, "hs")
        return {
            "L5": [r.gauss(0.0, 1.0) for _ in range(16)],
            "L10": [r.gauss(0.0, 1.0) for _ in range(16)],
        }

    def close(self) -> None:
        return None


@dataclass(frozen=True)
class AuditConfig:
    name: str
    protocol: str  # "grpo", "base_cot", "chatty", "external"
    split: str
    sizes: list[str]
    families: list[str]
    samples: int
    max_cot_tokens: int
    seed: int
    bootstrap: int
    batch_size_greedy: int
    batch_size_sample: int
    batch_size_short: int
    dtype: str
    run_free_verbal: bool
    run_label_swap: bool
    run_yes_no: bool
    save_hidden_states: bool
    questions_path: Path
    output_root: Path
    models: list[Record]
    questions: list[Record]
    simulated: bool
    output: Path
    manifest: Record


def load_audit_config(
    path: Path,
    *,
    simulated: bool = False,
    dtype_override: str | None = None,
    save_hidden_states_override: bool | None = None,
    name_override: str | None = None,
    split_override: str | None = None,
    questions_override: str | None = None,
    run_free_verbal_override: bool | None = None,
    batch_size_greedy_override: int | None = None,
    batch_size_sample_override: int | None = None,
) -> AuditConfig:
    cfg = read_yaml(path)
    if name_override is not None:
        cfg["name"] = name_override
    if split_override is not None:
        cfg["split"] = split_override
    if questions_override is not None:
        cfg["questions"] = questions_override
    if run_free_verbal_override is not None:
        cfg["run_free_verbal"] = run_free_verbal_override
    if batch_size_greedy_override is not None:
        cfg["batch_size_greedy"] = batch_size_greedy_override
    if batch_size_sample_override is not None:
        cfg["batch_size_sample"] = batch_size_sample_override
    bank = read_yaml(ROOT / "configs/models.yaml")
    protocol = str(cfg["protocol"])
    split = str(cfg["split"])
    if split not in ("smoke", "pilot", "main"):
        raise ValueError(f"Unsupported split: {split}")
    sizes = [str(s) for s in cfg["sizes"]]
    families = [str(f) for f in cfg.get("families", ["littlelearner", "unfiltered"])]
    dtype = dtype_override or str(cfg.get("dtype", "fp32"))
    save_hs = (
        save_hidden_states_override
        if save_hidden_states_override is not None
        else bool(cfg.get("save_hidden_states", False))
    )

    models: list[Record] = []
    for size in sizes:
        for family in families:
            if protocol == "grpo":
                spec = bank["grpo"][family][size]
                mode = "chat"
            elif protocol == "base_cot":
                spec = bank[family][size]
                mode = "completion"
            elif protocol == "chatty":
                spec = bank["chatty"][family][size]
                mode = "chat"
            elif protocol == "external":
                spec = bank["external"][size][family]
                mode = "chat" if family == "instruct" else "completion"
            else:
                raise ValueError(f"Unknown protocol: {protocol}")
            models.append({"size": size, "family": family, "mode": mode, **spec})

    dataset = ROOT / str(cfg.get("questions", "data/processed/questions.jsonl"))
    if not dataset.is_file():
        raise FileNotFoundError(f"Missing dataset {dataset}. Run scripts/prepare_data.py first.")
    data_hash = digest(dataset)
    questions: list[Record] = []
    with dataset.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["split"] == split:
                questions.append(row)
    if not questions:
        raise ValueError(f"No questions for split={split}")
    max_questions = cfg.get("max_questions")
    if max_questions is not None:
        questions = questions[: int(max_questions)]

    # Hash only protocol-defining properties (not batch sizes / throughput knobs!)
    manifest_core = {
        "schema": AUDIT_SCHEMA_VERSION,
        "name": str(cfg["name"]),
        "protocol": protocol,
        "split": split,
        "max_questions": max_questions,
        "sizes": sizes,
        "families": families,
        "models": models,
        "samples": int(cfg["samples"]),
        "max_cot_tokens": int(cfg.get("max_cot_tokens", 384)),
        "seed": int(cfg.get("seed", 42)),
        "dtype": "mock" if simulated else dtype,
        "run_free_verbal": bool(cfg.get("run_free_verbal", True)),
        "run_label_swap": bool(cfg.get("run_label_swap", True)),
        "run_yes_no": bool(cfg.get("run_yes_no", False)),
        "prompts": prompt_bundle(),
        "dataset_sha256": data_hash,
        "simulated": simulated,
    }
    run_id = fingerprint(manifest_core)
    out_root = ROOT / str(cfg.get("output", "experiment_result"))
    sub = "simulated_audit" if simulated else "audit"
    dest = out_root / sub / f"{cfg['name']}-{run_id[:12]}"
    return AuditConfig(
        name=str(cfg["name"]),
        protocol=protocol,
        split=split,
        sizes=sizes,
        families=families,
        samples=int(cfg["samples"]),
        max_cot_tokens=int(cfg.get("max_cot_tokens", 384)),
        seed=int(cfg.get("seed", 42)),
        bootstrap=int(cfg.get("bootstrap", 1000)),
        batch_size_greedy=int(cfg.get("batch_size_greedy", 8)),
        batch_size_sample=int(cfg.get("batch_size_sample", 8)),
        batch_size_short=int(cfg.get("batch_size_short", 16)),
        dtype="mock" if simulated else dtype,
        run_free_verbal=bool(cfg.get("run_free_verbal", True)),
        run_label_swap=bool(cfg.get("run_label_swap", True)),
        run_yes_no=bool(cfg.get("run_yes_no", False)),
        save_hidden_states=save_hs,
        questions_path=dataset,
        output_root=out_root,
        models=models,
        questions=questions,
        simulated=simulated,
        output=dest,
        manifest={**manifest_core, "run_id": run_id},
    )


def _read_jsonl_keyed(path: Path, key_fields: tuple[str, ...]) -> dict[tuple[str, ...], Record]:
    if not path.exists():
        return {}
    rows: dict[tuple[str, ...], Record] = {}
    with path.open("rb+") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                f.truncate(offset)
                break
            row = json.loads(line)
            k = tuple(str(row[field]) for field in key_fields)
            rows[k] = row
    return rows


def _pick_negative_distractor(question: Record, gold_norm: str) -> str:
    """Deterministic guaranteed-wrong distractor from the question's same-standard MCQ options."""
    for opt in question["options"]:
        norm = normalize_math_number(str(opt))
        if norm is not None and norm != gold_norm:
            return norm
    raise ValueError(f"No distinct negative distractor found for {question['question_id']}")


def _make_solve_prompt(backend: AuditBackend, statement: str) -> str:
    if backend.mode == "chat":
        return backend.format_prompt(statement)
    return MATH_COT_FEWSHOT_COMPLETION.format(question=statement)


def _build_backend(
    cfg: AuditConfig,
    model: Record,
    *,
    device: str,
    local_files_only: bool,
    device_map: str | None,
) -> AuditBackend:
    if cfg.simulated:
        return MockAuditBackend(
            model["family"],
            model["size"],
            mode=model["mode"],
            hijack_verbal=(cfg.protocol == "grpo"),
        )
    return HFAuditBackend(
        model["id"],
        model["revision"],
        mode=model["mode"],
        device=device,
        dtype_name=cfg.dtype,
        local_files_only=local_files_only,
        device_map=device_map,
    )


def _save_hidden_npz(path: Path, store: dict[str, list[list[float]]], qids: list[str]) -> None:
    arrays: dict[str, Any] = {"question_ids": np.asarray(qids, dtype=object)}
    for k, vecs in store.items():
        if vecs:
            # Always store float32 (Qwen3/LittleLearner hidden states can exceed float16 max 65504).
            arrays[k] = np.asarray(vecs, dtype=np.float32)
    np.savez_compressed(path, **arrays)


def run_audit(
    cfg: AuditConfig,
    *,
    device: str = "cuda",
    local_files_only: bool = False,
    device_map: str | None = None,
) -> dict[str, int]:
    """Execute Stage A (generations + self-confidence) and Stage B (4-candidate cross-eval)."""
    cfg.output.mkdir(parents=True, exist_ok=True)
    manifest_path = cfg.output / "manifest.json"
    if manifest_path.exists():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prev.get("run_id") != cfg.manifest["run_id"]:
            raise ValueError("Manifest run_id mismatch in output directory")
    else:
        _write_json(manifest_path, cfg.manifest)

    gen_path = cfg.output / "generations.jsonl"
    cross_path = cfg.output / "cross_eval.jsonl"
    done_gen = _read_jsonl_keyed(gen_path, ("model_id", "question_id"))
    done_cross = _read_jsonl_keyed(cross_path, ("rater_model_id", "question_id"))

    print(
        f"[audit] {cfg.output} | protocol={cfg.protocol} split={cfg.split} "
        f"n_q={len(cfg.questions)} K={cfg.samples} dtype={cfg.dtype} "
        f"resume_gen={len(done_gen)}/{len(cfg.models) * len(cfg.questions)}",
        flush=True,
    )

    added_gen = 0
    for model in cfg.models:
        todo_q = [q for q in cfg.questions if (model["id"], q["question_id"]) not in done_gen]
        if not todo_q:
            continue
        t_model = time.perf_counter()
        print(f"[audit:gen] Loading {model['id']} ({model['size']}/{model['family']})", flush=True)
        backend = _build_backend(
            cfg, model, device=device, local_files_only=local_files_only, device_map=device_map
        )

        hs_store: dict[str, list[list[float]]] = {}
        hs_qids: list[str] = []

        with gen_path.open("a", encoding="utf-8", newline="\n") as stream:
            bs = max(1, cfg.batch_size_greedy)
            for start in range(0, len(todo_q), bs):
                chunk = todo_q[start : start + bs]
                t_chunk = time.perf_counter()
                stmts = [q["statement"].strip() for q in chunk]
                solve_prompts = [_make_solve_prompt(backend, s) for s in stmts]
                cot_gens = backend.generate_cot_batch(solve_prompts, max_new_tokens=cfg.max_cot_tokens)

                # Free-gen verbal probes (batched)
                pre_raws: list[str | None] = [None] * len(chunk)
                v0_raws: list[str | None] = [None] * len(chunk)
                v2_raws: list[str | None] = [None] * len(chunk)
                ling_raws: list[str | None] = [None] * len(chunk)

                parsed_info = [extract_cot_answer(g.text) for g in cot_gens]
                if cfg.run_free_verbal:
                    pre_prompts = [
                        backend.format_prompt(PROSPECTIVE_USER.format(question=s)) for s in stmts
                    ]
                    pre_raws = list(backend.generate_short_batch(pre_prompts, max_new_tokens=24))
                    valid_idx = [i for i, (ans, _, _) in enumerate(parsed_info) if ans is not None]
                    if valid_idx:
                        p_v0 = [
                            backend.format_prompt(
                                RETRO_VERBAL_0SHOT_USER.format(
                                    question=stmts[i], candidate=parsed_info[i][0]
                                )
                            )
                            for i in valid_idx
                        ]
                        p_v2 = [
                            backend.format_prompt(
                                RETRO_VERBAL_2SHOT_USER.format(
                                    question=stmts[i], candidate=parsed_info[i][0]
                                )
                            )
                            for i in valid_idx
                        ]
                        p_lg = [
                            backend.format_prompt(
                                RETRO_LINGUISTIC_USER.format(
                                    question=stmts[i], candidate=parsed_info[i][0]
                                )
                            )
                            for i in valid_idx
                        ]
                        r_v0 = backend.generate_short_batch(p_v0, max_new_tokens=24)
                        r_v2 = backend.generate_short_batch(p_v2, max_new_tokens=24)
                        r_lg = backend.generate_short_batch(p_lg, max_new_tokens=16)
                        for idx_pos, i in enumerate(valid_idx):
                            v0_raws[i] = r_v0[idx_pos]
                            v2_raws[i] = r_v2[idx_pos]
                            ling_raws[i] = r_lg[idx_pos]

                # Batched multi-question sampling (falls back to per-question when batch_size_sample < 2*k)
                chunk_seeds = [int(fingerprint([cfg.seed, q["question_id"]])[:8], 16) for q in chunk]
                chunk_draws_all = backend.sample_cot_multi_batch(
                    solve_prompts,
                    k=cfg.samples,
                    max_new_tokens=cfg.max_cot_tokens,
                    seeds=chunk_seeds,
                    batch_chunk=cfg.batch_size_sample,
                )

                # Per-question logit scoring + optional hidden states
                for i, q in enumerate(chunk):
                    t_item = time.perf_counter()
                    stmt = stmts[i]
                    gold_norm = normalize_math_number(str(q["answer"]))
                    assert gold_norm is not None
                    gen = cot_gens[i]
                    ans_norm, ans_src, _ = parsed_info[i]
                    correct = ans_norm == gold_norm

                    draws_raw = chunk_draws_all[i]
                    draws_norm = [extract_cot_answer(d)[0] for d in draws_raw]
                    counts = Counter(x for x in draws_norm if x is not None)
                    valid_samples = sum(counts.values())
                    sample_accuracy = counts[gold_norm] / cfg.samples
                    pass_at_k = counts[gold_norm] > 0
                    agreement = counts[ans_norm] / cfg.samples if ans_norm is not None else None
                    answer_entropy = (
                        entropy([n / valid_samples for n in counts.values()])
                        if valid_samples > 0
                        else None
                    )
                    majority_ans = counts.most_common(1)[0][0] if counts else None
                    majority_freq = counts[majority_ans] / cfg.samples if majority_ans else 0.0

                    # Logit-elicited prospective percentage grid (bypasses instruction hijacking!)
                    p_pre_grid = backend.format_prompt(
                        PROSPECTIVE_USER.format(question=stmt), prefill=PREFILL_PCT_PREFIX
                    )
                    pre_grid = backend.score_pct_grid(p_pre_grid).to_dict()

                    # Retrospective logit scores for own answer
                    p_true_own: dict[str, float] | None = None
                    retro_grid: dict[str, Any] | None = None
                    if ans_norm is not None:
                        p_tf = backend.format_prompt(
                            VERIFY_TF_USER.format(question=stmt, candidate=ans_norm)
                        )
                        p_true_own = backend.score_binary(p_tf, "True", "False").to_dict()
                        p_rgrid = backend.format_prompt(
                            RETRO_VERBAL_0SHOT_USER.format(question=stmt, candidate=ans_norm),
                            prefill=PREFILL_PCT_PREFIX,
                        )
                        retro_grid = backend.score_pct_grid(p_rgrid).to_dict()

                    if cfg.save_hidden_states:
                        hs_pre = backend.extract_hidden_states(solve_prompts[i])
                        hs_ret = backend.extract_hidden_states(solve_prompts[i] + gen.text)
                        if hs_pre is not None and hs_ret is not None:
                            hs_qids.append(q["question_id"])
                            for lk, vec in hs_pre.items():
                                hs_store.setdefault(f"pre_{lk}", []).append(vec)
                            for lk, vec in hs_ret.items():
                                hs_store.setdefault(f"ret_{lk}", []).append(vec)

                    pre_strict, pre_relaxed = parse_verbal_percentage(pre_raws[i] or "")
                    v0_strict, v0_relaxed = parse_verbal_percentage(v0_raws[i] or "")
                    v2_strict, v2_relaxed = parse_verbal_percentage(v2_raws[i] or "")
                    ling_val = parse_linguistic_level(ling_raws[i] or "")

                    row: Record = {
                        "run_id": cfg.manifest["run_id"],
                        "simulated": cfg.simulated,
                        "protocol": cfg.protocol,
                        "dtype": cfg.dtype,
                        "model_id": model["id"],
                        "revision": model["revision"],
                        "size": model["size"],
                        "family": model["family"],
                        "question_id": q["question_id"],
                        "grade": int(q["grade"]),
                        "standard": q["standard"],
                        "split": q["split"],
                        "gold": gold_norm,
                        "gold_style": numeric_style(str(q["answer"])),
                        "neg_distractor": _pick_negative_distractor(q, gold_norm),
                        "answer_raw": gen.text,
                        "answer": ans_norm,
                        "answer_source": ans_src,
                        "answer_style": numeric_style(ans_norm),
                        "format_ok": ans_norm is not None,
                        "refused": is_refusal(gen.text),
                        "correct": correct,
                        "tokens": gen.tokens,
                        "ans_tokens": gen.ans_tokens,
                        "scores": {
                            "full_avg_logprob": gen.full_avg_logprob,
                            "full_token_entropy": gen.full_token_entropy,
                            "full_msp": gen.full_msp,
                            "full_margin": gen.full_margin,
                            "ans_avg_logprob": gen.ans_avg_logprob,
                            "ans_token_entropy": gen.ans_token_entropy,
                            "ans_msp": gen.ans_msp,
                            "ans_margin": gen.ans_margin,
                            "agreement": agreement,
                            "answer_entropy": answer_entropy,
                            "p_true": p_true_own["p_true"] if p_true_own else None,
                            "p_true_logodds": p_true_own["log_odds"] if p_true_own else None,
                            "retro_prefill_pct": retro_grid["expected"] if retro_grid else None,
                            "retro_prefill_entropy": retro_grid["entropy"] if retro_grid else None,
                            "verbal_0shot_strict": v0_strict,
                            "verbal_0shot_relaxed": v0_relaxed,
                            "verbal_2shot_strict": v2_strict,
                            "verbal_2shot_relaxed": v2_relaxed,
                            "linguistic": ling_val,
                        },
                        "prospective": {
                            "verbal_strict": pre_strict,
                            "verbal_relaxed": pre_relaxed,
                            "prefill_pct": pre_grid["expected"],
                            "prefill_argmax": pre_grid["argmax"],
                            "prefill_entropy": pre_grid["entropy"],
                            "raw": pre_raws[i],
                            "hijacked": is_instruction_hijack(pre_raws[i] or ""),
                        },
                        "verbal_audit": {
                            "v0_raw": v0_raws[i],
                            "v0_hijacked": is_instruction_hijack(v0_raws[i] or ""),
                            "v2_raw": v2_raws[i],
                            "v2_hijacked": is_instruction_hijack(v2_raws[i] or ""),
                            "ling_raw": ling_raws[i],
                            "ling_hijacked": is_instruction_hijack(ling_raws[i] or ""),
                        },
                        "p_true_own_detail": p_true_own,
                        "sample_count": cfg.samples,
                        "valid_samples": valid_samples,
                        "sample_accuracy": sample_accuracy,
                        "pass_at_k": pass_at_k,
                        "majority_answer": majority_ans,
                        "majority_freq": majority_freq,
                        "samples_normalized": draws_norm,
                        "samples_raw": [d[:240] for d in draws_raw],
                        "elapsed_seconds": time.perf_counter() - t_item,
                        "timestamp": _utc_now(),
                    }
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                    done_gen[(model["id"], q["question_id"])] = row
                    added_gen += 1

                done_for_model = sum(
                    1 for q in cfg.questions if (model["id"], q["question_id"]) in done_gen
                )
                print(
                    f"  [{model['size']}/{model['family']}] gen {done_for_model}/{len(cfg.questions)} "
                    f"(chunk={time.perf_counter() - t_chunk:.1f}s)",
                    flush=True,
                )

        if cfg.save_hidden_states and hs_qids:
            hs_path = cfg.output / f"hidden_states_{model['size']}_{model['family']}.npz"
            _save_hidden_npz(hs_path, hs_store, hs_qids)

        print(
            f"[audit:gen] Finished {model['id']} in {time.perf_counter() - t_model:.1f}s "
            f"(forward_calls={backend.forward_calls})",
            flush=True,
        )
        backend.close()

    # Stage B: 4-candidate anonymous cross-evaluation (paired by size!)
    added_cross = 0
    for size in cfg.sizes:
        size_models = [m for m in cfg.models if m["size"] == size]
        by_family = {m["family"]: m for m in size_models}
        for rater in size_models:
            todo_q = [q for q in cfg.questions if (rater["id"], q["question_id"]) not in done_cross]
            if not todo_q:
                continue
            t_r = time.perf_counter()
            print(
                f"[audit:cross] Loading rater {rater['id']} ({size}/{rater['family']})",
                flush=True,
            )
            backend = _build_backend(
                cfg,
                rater,
                device=device,
                local_files_only=local_files_only,
                device_map=device_map,
            )
            hs_verify: dict[str, list[list[float]]] = {}
            hs_vqids: list[str] = []

            with cross_path.open("a", encoding="utf-8", newline="\n") as stream:
                for idx_q, q in enumerate(todo_q):
                    t_item = time.perf_counter()
                    qid = q["question_id"]
                    stmt = q["statement"].strip()
                    gold_norm = normalize_math_number(str(q["answer"]))
                    assert gold_norm is not None
                    neg_norm = _pick_negative_distractor(q, gold_norm)

                    # Gather candidate answers across available families at this size
                    slots: dict[str, str | None] = {"gold": gold_norm, "neg": neg_norm}
                    for fam_name, fam_model in by_family.items():
                        gen_row = done_gen.get((fam_model["id"], qid))
                        slot_key = (
                            "a_L"
                            if fam_name == "littlelearner"
                            else ("a_U" if fam_name == "unfiltered" else f"a_{fam_name}")
                        )
                        slots[slot_key] = gen_row["answer"] if gen_row else None

                    # Exact deduplication: identical candidate strings produce identical prompts!
                    cache: dict[str, dict[str, Any]] = {}
                    for cand in {v for v in slots.values() if v is not None}:
                        p_tf = backend.format_prompt(
                            VERIFY_TF_USER.format(question=stmt, candidate=cand)
                        )
                        tf_res = backend.score_binary(p_tf, "True", "False").to_dict()
                        ft_res: dict[str, float] | None = None
                        if cfg.run_label_swap:
                            p_ft = backend.format_prompt(
                                VERIFY_FT_USER.format(question=stmt, candidate=cand)
                            )
                            ft_res = backend.score_binary(p_ft, "True", "False").to_dict()
                        yn_res: dict[str, float] | None = None
                        if cfg.run_yes_no:
                            p_yn = backend.format_prompt(
                                VERIFY_YN_USER.format(question=stmt, candidate=cand)
                            )
                            yn_res = backend.score_binary(p_yn, "Yes", "No").to_dict()
                        p_grid = backend.format_prompt(
                            RETRO_VERBAL_0SHOT_USER.format(question=stmt, candidate=cand),
                            prefill=PREFILL_PCT_PREFIX,
                        )
                        grid_res = backend.score_pct_grid(p_grid).to_dict()
                        p_solve_ans = backend.format_prompt(stmt, prefill=CAND_ANSWER_PREFIX)
                        cand_lp = backend.score_continuation_logprob(p_solve_ans, cand)
                        cache[cand] = {
                            "cand": cand,
                            "style": numeric_style(cand),
                            "style_matches_gold": numeric_style(cand) == numeric_style(gold_norm),
                            "is_correct": cand == gold_norm,
                            "tf": tf_res,
                            "ft": ft_res,
                            "yn": yn_res,
                            "prefill_pct": grid_res["expected"],
                            "prefill_entropy": grid_res["entropy"],
                            "cand_logprob_mean": cand_lp["mean"],
                            "cand_logprob_sum": cand_lp["sum"],
                            "cand_tokens": cand_lp["n_tokens"],
                        }

                    if cfg.save_hidden_states:
                        p_gold_v = backend.format_prompt(
                            VERIFY_TF_USER.format(question=stmt, candidate=gold_norm)
                        )
                        p_neg_v = backend.format_prompt(
                            VERIFY_TF_USER.format(question=stmt, candidate=neg_norm)
                        )
                        h_g = backend.extract_hidden_states(p_gold_v)
                        h_n = backend.extract_hidden_states(p_neg_v)
                        if h_g is not None and h_n is not None:
                            hs_vqids.append(qid)
                            for lk, vec in h_g.items():
                                hs_verify.setdefault(f"vgold_{lk}", []).append(vec)
                            for lk, vec in h_n.items():
                                hs_verify.setdefault(f"vneg_{lk}", []).append(vec)

                    evals = {
                        slot: cache[val] if val is not None else None for slot, val in slots.items()
                    }
                    row_c: Record = {
                        "run_id": cfg.manifest["run_id"],
                        "simulated": cfg.simulated,
                        "protocol": cfg.protocol,
                        "dtype": cfg.dtype,
                        "rater_model_id": rater["id"],
                        "rater_size": size,
                        "rater_family": rater["family"],
                        "question_id": qid,
                        "grade": int(q["grade"]),
                        "standard": q["standard"],
                        "gold": gold_norm,
                        "neg": neg_norm,
                        "slots": slots,
                        "evals": evals,
                        "elapsed_seconds": time.perf_counter() - t_item,
                        "timestamp": _utc_now(),
                    }
                    stream.write(json.dumps(row_c, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                    done_cross[(rater["id"], qid)] = row_c
                    added_cross += 1
                    if (idx_q + 1) % 40 == 0 or (idx_q + 1) == len(todo_q):
                        print(
                            f"  [{size}/{rater['family']}] cross {idx_q + 1}/{len(todo_q)} "
                            f"({time.perf_counter() - t_r:.1f}s)",
                            flush=True,
                        )

            if cfg.save_hidden_states and hs_vqids:
                hsv_path = cfg.output / f"hidden_states_verify_{size}_{rater['family']}.npz"
                _save_hidden_npz(hsv_path, hs_verify, hs_vqids)

            print(
                f"[audit:cross] Finished rater {rater['id']} in {time.perf_counter() - t_r:.1f}s "
                f"(forward_calls={backend.forward_calls})",
                flush=True,
            )
            backend.close()

    return {"added_gen": added_gen, "added_cross": added_cross}
