"""Non-Qwen 7B multi-stage same-backbone external replication (OLMo-2-1124-7B).

Independently tests the transferable post-training readout mechanisms of BoundaryAudit on an
open-weights non-Qwen 7B 4-stage chain (Base -> SFT -> DPO -> Instruct/RLVR):
  Phase 1 (mcq):   4-stage cross-domain calibration progression on MMLU-570 & ScienceQA-560,
                   option-rotation check (rot1), verbal hijacking audit, and 5-fold CV 1-scalar T*.
  Phase 2 (math):  Same-backbone DPO vs. RLVR (plus SFT baseline) on stratified MATH-500:
                   exact 2x2 anonymous rater-bias decomposition (all & discordant-only),
                   compute-matched K=8 behavioral dispersion (Agreement@8, Neg-Ent@8) vs.
                   explicit readouts (1x P(True), Mean-P(True)@8, Maj-LogOdds@8, PrefillPct)
                   with Split-IV & within-level permutation tests, and format-matched verification.
  Phase 3 (merge): Causal depth-graded layer-wise weight merging (late25 / gradual / uniform)
                   between OLMo-2-7B-Instruct (RLVR) and OLMo-2-7B-DPO / SFT across MMLU-570,
                   ScienceQA-560, and MATH greedy accuracy.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np

from littlelearner_calib.audit.engine import _write_json
from littlelearner_calib.audit.metrics_ext import bh_fdr, spearman_rho, stratified_bootstrap_ci
from littlelearner_calib.audit.parsing import is_instruction_hijack, parse_verbal_percentage
from littlelearner_calib.audit.prompts import (
    PREFILL_PCT_PREFIX,
    PROSPECTIVE_USER,
    VERIFY_FT_USER,
    VERIFY_TF_USER,
    render_prompt,
)
from littlelearner_calib.audit.science_qa import LETTERS, SCIENCE_MCQ_CHAT, SCIENCE_MCQ_COMPLETION
from littlelearner_calib.confidence import entropy, probabilities
from littlelearner_calib.metrics import probability_metrics, ranking_metrics
from littlelearner_calib.study import ROOT, Record

# Pinned immutable Hugging Face commit revisions (verified via HfApi)
OLMO2_MODELS: dict[str, dict[str, str]] = {
    "base": {
        "id": "allenai/OLMo-2-1124-7B",
        "revision": "7df9a82518afdecae4e8c026b27adccc8c1f0032",
        "mode": "completion",
    },
    "sft": {
        "id": "allenai/OLMo-2-1124-7B-SFT",
        "revision": "1de02c0175118a9de5854aec80a1f970e701e928",
        "mode": "chat",
    },
    "dpo": {
        "id": "allenai/OLMo-2-1124-7B-DPO",
        "revision": "e34ea60adff2e575f4fe7569eaffd1b28509b6fd",
        "mode": "chat",
    },
    "rlvr": {
        "id": "allenai/OLMo-2-1124-7B-Instruct",
        "revision": "470b1fba1ae01581f270116362ee4aa1b97f4c84",
        "mode": "chat",
    },
}

MATH500_DATASET = ("HuggingFaceH4/MATH-500", "test.jsonl", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be")
MMLU_DATASET = (
    "cais/mmlu",
    "all/test-00000-of-00001.parquet",
    "c30699e8356da336a370243923dbaf21066bb9fe",
)

MMLU_MCQ_COMPLETION = (
    "Answer the multiple-choice question with only the letter (A, B, C, or D).\n\n"
    "Question: What is the chemical symbol for gold?\n"
    "A. Ag\n"
    "B. Au\n"
    "C. Gd\n"
    "D. Go\n"
    "Final answer: B\n\n"
    "Question: {question}\n"
    "{options}\n"
    "Final answer:"
)

MMLU_MCQ_CHAT = (
    "Answer the multiple-choice question with ONLY the letter (A, B, C, or D).\n\n"
    "Question: {question}\n"
    "{options}"
)

MATH_SOLVE_CHAT = (
    "Solve the following math problem step by step. "
    "Put your final answer inside \\boxed{{}}.\n\n"
    "{question}"
)


def _rank(seed: int, *parts: str) -> bytes:
    return sha256("\0".join([str(seed), *parts]).encode("utf-8")).digest()


def _tie_win(diff: float) -> float:
    if diff > 1e-12:
        return 1.0
    if diff < -1e-12:
        return 0.0
    return 0.5


def _load_jsonl(path: Path) -> list[Record]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _append_jsonl(path: Path, rows: list[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Competition-math answer extraction, normalization, and SymPy equivalence
# ---------------------------------------------------------------------------


def _extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last \\boxed{...} handling nested braces."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        idx = text.rfind("\\fbox{")
    if idx < 0:
        return None
    brace_start = text.find("{", idx)
    if brace_start < 0:
        return None
    depth = 0
    for pos in range(brace_start, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start + 1 : pos].strip()
    return None


def extract_math_answer(text: str) -> str | None:
    """Extract final answer from competition-math CoT (\\boxed{} first, clean fallbacks)."""
    boxed = _extract_last_boxed(text)
    if boxed is not None and boxed.strip():
        return boxed.strip()
    for pat in (
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*\$?([^\n$]+?)\$?\s*\.?\s*$",
        r"####\s*([^\n]+)",
    ):
        matches = list(re.finditer(pat, text, flags=re.IGNORECASE | re.MULTILINE))
        if matches:
            cand = matches[-1].group(1).strip().rstrip(".")
            if cand:
                return cand
    return None


def normalize_math_expr(expr: str | None) -> str | None:
    """Normalize LaTeX math expression into canonical string for exact / SymPy comparison."""
    if expr is None:
        return None
    s = expr.strip()
    if not s:
        return None
    s = s.strip("$").strip()
    s = s.rstrip(".")
    # Strip trailing unit annotations like \mbox{ cm}^2, \text{ square centimeters}, \text{ dollars}
    s = re.sub(
        r"(\d(?:\.\d+)?|\))\s*\\(?:mbox|text|mathrm)\{[^{}]*\}(?:\^\d+)?\s*$",
        r"\1",
        s,
    )
    # Strip outer \text{...} or \mathrm{...} or \mbox{...}
    s = re.sub(r"\\(?:text|mathrm|mathbf|operatorname|mbox)\{([^{}]*)\}", r"\1", s)
    for tok in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "\\ ", "\\displaystyle", "\\$"):
        s = s.replace(tok, "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("−", "-")
    s = s.replace("\\%", "%")
    # Convert \frac{a}{b} (non-nested) to ((a)/(b)) for uniform comparison
    for _ in range(4):
        new_s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        if new_s == s:
            break
        s = new_s
    # Handle shorthand \frac12
    s = re.sub(r"\\frac(\d)(\d)", r"((\1)/(\2))", s)
    # Remove thousands separators in plain numbers (e.g. 1,000 -> 1000) when not a tuple
    if not (s.startswith("(") and s.endswith(")")):
        s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    s = re.sub(r"\s+", "", s)
    # Strip trailing degree symbol
    s = re.sub(r"\^\{?\\circ\}?$", "", s)
    s = re.sub(r"\\circ$", "", s)
    return s or None


def _latex_to_sympy(expr: str) -> Any | None:
    """Best-effort conversion of normalized math expression string into a SymPy expression."""
    try:
        sympy = import_module("sympy")
    except ImportError:
        return None
    s = expr
    s = s.replace("\\pi", "pi").replace("\\infty", "oo")
    for _ in range(3):
        ns = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
        if ns == s:
            break
        s = ns
    s = re.sub(r"\\sqrt(\d+)", r"sqrt(\1)", s)
    s = s.replace("^", "**")
    # Implicit multiplication: 2pi -> 2*pi, 2sqrt -> 2*sqrt, 2( -> 2*(, )( -> )*(
    s = re.sub(r"(\d)(pi|sqrt|[a-zA-Z]|\()", r"\1*\2", s)
    s = re.sub(r"(\))(\d|[a-zA-Z]|\()", r"\1*\2", s)
    if any(ch in s for ch in ("\\", "{", "}", "=")):
        return None
    try:
        return sympy.sympify(s, locals={"pi": sympy.pi, "sqrt": sympy.sqrt, "oo": sympy.oo})
    except Exception:
        return None


def _try_numeric_ratio(expr: str) -> float | None:
    """Pure-Python numeric evaluation of simple integers/decimals/fractions like ((3)/(4))."""
    cleaned = expr.replace("(", "").replace(")", "")
    if re.fullmatch(r"-?\d+(?:\.\d+)?", cleaned):
        return float(cleaned)
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", cleaned)
    if m and abs(float(m.group(2))) > 1e-12:
        return float(m.group(1)) / float(m.group(2))
    return None


def math_answers_equal(pred: str | None, gold: str | None) -> bool:
    """Check mathematical equivalence between extracted prediction and MATH-500 gold answer."""
    np_s = normalize_math_expr(pred)
    ng_s = normalize_math_expr(gold)
    if np_s is None or ng_s is None:
        return False
    if np_s == ng_s or np_s.replace("*", "") == ng_s.replace("*", ""):
        return True
    if np_s.strip("()") == ng_s.strip("()"):
        return True
    vp = _try_numeric_ratio(np_s)
    vg = _try_numeric_ratio(ng_s)
    if vp is not None and vg is not None and abs(vp - vg) < 1e-6:
        return True
    sp_p = _latex_to_sympy(np_s)
    sp_g = _latex_to_sympy(ng_s)
    if sp_p is not None and sp_g is not None:
        sympy = import_module("sympy")
        try:
            diff = sympy.simplify(sp_p - sp_g)
            if diff == 0:
                return True
            val = complex(diff.evalf())
            if abs(val) < 1e-6:
                return True
        except Exception:
            pass
    return False


def _answer_format_class(expr: str | None) -> str:
    """Classify answer surface format (integer / decimal / fraction / radical / tuple / other)."""
    s = normalize_math_expr(expr)
    if s is None:
        return "none"
    if re.fullmatch(r"-?\d+", s):
        return "integer"
    if re.fullmatch(r"-?\d+\.\d+", s):
        return "decimal"
    if "/" in s and "sqrt" not in s and "pi" not in s:
        return "fraction"
    if "sqrt" in s or "pi" in s:
        return "symbolic"
    if s.startswith("(") and s.endswith(")") and "," in s:
        return "tuple"
    return "other"


def make_format_matched_neg(
    gold_raw: str,
    wrong_pool: list[str],
    seed_key: str,
) -> str:
    """Build a verified wrong distractor matching gold's surface format (zero format shortcuts)."""
    gold_cls = _answer_format_class(gold_raw)
    # 1. Prefer an actual wrong rollout from either model matching gold's exact surface format class
    counts = Counter(c for c in wrong_pool if c and not math_answers_equal(c, gold_raw))
    for cand, _ in counts.most_common():
        if _answer_format_class(cand) == gold_cls:
            return cand
    # 2. Deterministic format-preserving numeric perturbation
    rng = random.Random(int.from_bytes(_rank(42, "neg", seed_key), "big") % (2**31))
    delta = rng.choice([-2, -1, 1, 2])
    m_int = re.fullmatch(r"\s*(-?\d+)\s*", gold_raw)
    if m_int:
        v = int(m_int.group(1))
        cand = str(v + delta if v + delta != v else v + 1)
        if not math_answers_equal(cand, gold_raw):
            return cand
    # Perturb the first integer inside LaTeX expression (preserves \frac, \sqrt, \pi, tuples!)
    m_any = re.search(r"(?<![a-zA-Z\\])(\d+)", gold_raw)
    if m_any:
        num = int(m_any.group(1))
        new_num = max(1, num + delta)
        if new_num == num:
            new_num = num + 1
        cand = gold_raw[: m_any.start(1)] + str(new_num) + gold_raw[m_any.end(1) :]
        if not math_answers_equal(cand, gold_raw):
            return cand
    # Fallback: most common wrong rollout or perturbed string
    if counts:
        return counts.most_common(1)[0][0]
    return f"{gold_raw} + 1"


# ---------------------------------------------------------------------------
# Frozen dataset preparation (MMLU-570, ScienceQA-560, MATH-500 stratified)
# ---------------------------------------------------------------------------


def prepare_external_datasets(
    out_dir: Path,
    *,
    math_n: int = 250,
    mmlu_per_subject: int = 10,
    seed: int = 42,
    local_files_only: bool = False,
) -> tuple[list[Record], list[Record], list[Record], dict[str, Any]]:
    """Load/freeze MATH-500 (stratified by level), MMLU-570 (all 57 subjects), and ScienceQA-560."""
    hf_hub = import_module("huggingface_hub")
    pq = import_module("pyarrow.parquet")

    # 1. MATH-500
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
    raw_math = _load_jsonl(m_path)
    by_lvl: dict[int, list[Record]] = defaultdict(list)
    for idx, r in enumerate(raw_math):
        lvl = int(r.get("level", 3))
        qid = str(r.get("unique_id", f"math500-{idx}"))
        by_lvl[lvl].append(
            {
                "question_id": qid,
                "level": lvl,
                "subject": str(r.get("subject", "unknown")),
                "standard": f"L{lvl}.{r.get('subject', 'unknown')}",
                "question": str(r["problem"]).strip(),
                "answer": str(r["answer"]).strip(),
            }
        )
    if math_n >= len(raw_math):
        math_items = [r for lvl in sorted(by_lvl) for r in by_lvl[lvl]]
    else:
        # Proportional / balanced allocation across Levels 1..5
        lvls = sorted(by_lvl)
        per_lvl = max(1, math_n // len(lvls))
        math_items = []
        leftover: list[Record] = []
        for lvl in lvls:
            ordered = sorted(by_lvl[lvl], key=lambda x: _rank(seed, x["question_id"]))
            take = min(len(ordered), per_lvl)
            math_items.extend(ordered[:take])
            leftover.extend(ordered[take:])
        if len(math_items) < math_n:
            leftover_ord = sorted(leftover, key=lambda x: _rank(seed, "rem", x["question_id"]))
            math_items.extend(leftover_ord[: math_n - len(math_items)])

    # 2. MMLU stratified across all 57 subjects
    mm_repo, mm_file, mm_rev = MMLU_DATASET
    mm_path = Path(
        hf_hub.hf_hub_download(
            mm_repo,
            mm_file,
            repo_type="dataset",
            revision=mm_rev,
            local_files_only=local_files_only,
        )
    )
    tbl = pq.read_table(mm_path)
    cols = tbl.to_pydict()
    n_mm = len(cols["question"])
    by_subj: dict[str, list[Record]] = defaultdict(list)
    for idx in range(n_mm):
        subj = str(cols["subject"][idx])
        choices = [str(c).strip() for c in cols["choices"][idx]]
        ans_idx = int(cols["answer"][idx])
        if len(choices) != 4 or not (0 <= ans_idx < 4):
            continue
        by_subj[subj].append(
            {
                "question_id": f"mmlu-{subj}-{idx}",
                "subject": subj,
                "standard": subj,
                "question": str(cols["question"][idx]).strip(),
                "choices": choices,
                "answer_index": ans_idx,
                "gold_letter": LETTERS[ans_idx],
            }
        )
    mmlu_items: list[Record] = []
    for subj in sorted(by_subj):
        ordered = sorted(by_subj[subj], key=lambda x: _rank(seed, x["question_id"]))
        mmlu_items.extend(ordered[:mmlu_per_subject])

    # 3. Frozen ScienceQA-560
    sqa_path = ROOT / "data/processed/scienceqa_nat.jsonl"
    sqa_items: list[Record] = [
        {
            "question_id": str(r["question_id"]),
            "grade": int(r["grade"]),
            "subject": str(r.get("standard", "science")),
            "standard": str(r["standard"]),
            "question": str(r["statement"]),
            "choices": list(r["choices"]),
            "answer_index": int(r["answer_index"]),
            "gold_letter": str(r["answer_letter"]),
        }
        for r in _load_jsonl(sqa_path)
    ]

    meta = {
        "math_n": len(math_items),
        "math_levels": dict(sorted(Counter(str(x["level"]) for x in math_items).items())),
        "math_sha256": sha256(
            "".join(json.dumps(x, sort_keys=True) + "\n" for x in math_items).encode("utf-8")
        ).hexdigest(),
        "mmlu_n": len(mmlu_items),
        "mmlu_n_subjects": len(by_subj),
        "mmlu_sha256": sha256(
            "".join(json.dumps(x, sort_keys=True) + "\n" for x in mmlu_items).encode("utf-8")
        ).hexdigest(),
        "sqa_n": len(sqa_items),
        "sqa_sha256": sha256(sqa_path.read_bytes()).hexdigest(),
    }
    _write_json(out_dir / "datasets_manifest.json", meta)
    return math_items, mmlu_items, sqa_items, meta


# ---------------------------------------------------------------------------
# Model loading & exact multi-token sequence log-probability scoring
# ---------------------------------------------------------------------------


def _resolve_local_snapshot(repo_id: str, revision: str) -> str:
    """Resolve cached HF snapshot directory directly without requiring README/.gitattributes."""
    import os

    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    snap = hub / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision
    if snap.is_dir():
        return str(snap)
    return repo_id


def _load_model_and_tok(
    stage: str,
    *,
    device: str,
    local_files_only: bool,
    torch_mod: Any,
    transformers: Any,
) -> tuple[Any, Any]:
    spec = OLMO2_MODELS[stage]
    load_target: str = spec["id"]
    load_rev: str | None = spec["revision"]
    if local_files_only:
        load_target = _resolve_local_snapshot(spec["id"], spec["revision"])
        load_rev = None
    tok = transformers.AutoTokenizer.from_pretrained(
        load_target,
        revision=load_rev,
        local_files_only=local_files_only,
        trust_remote_code=False,
    )
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    model = transformers.AutoModelForCausalLM.from_pretrained(
        load_target,
        revision=load_rev,
        dtype=torch_mod.bfloat16,
        local_files_only=local_files_only,
        trust_remote_code=False,
    ).to(device)
    model.eval().requires_grad_(False)
    return model, tok


def prefetch_all_olmo2_assets() -> None:
    """Download all missing DPO/SFT/Base/RLVR weight shards & datasets over HTTP with 429 retry."""
    import os

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    hf_hub = import_module("huggingface_hub")

    def _retry(fn: Any, *a: Any, **kw: Any) -> Any:
        for attempt in range(15):
            try:
                return fn(*a, **kw)
            except Exception as exc:
                msg = str(exc)
                if any(k in msg for k in ("429", "Too Many Requests", "ReadTimeout", "Connection")):
                    m = re.search(r"Retry after (\d+)", msg)
                    wait = int(m.group(1)) + 3 if m else (30 if attempt < 4 else 65)
                    print(f"  [prefetch] rate-limited ({attempt + 1}), sleeping {wait}s...", flush=True)
                    time.sleep(wait)
                else:
                    raise
        raise RuntimeError("Exceeded prefetch retries")

    for stage, spec in OLMO2_MODELS.items():
        repo_id = spec["id"]
        rev = spec["revision"]
        print(f"[prefetch] Checking {stage}: {repo_id}@{rev[:12]}", flush=True)
        snap = Path(
            _retry(
                hf_hub.snapshot_download,
                repo_id=repo_id,
                revision=rev,
                allow_patterns=["*.json", "tokenizer*", "vocab*", "merges*"],
            )
        )
        # Inspect index json to fetch exact weight shards (bin or safetensors)
        st_idx = snap / "model.safetensors.index.json"
        bin_idx = snap / "pytorch_model.bin.index.json"
        shards: list[str] = []
        if st_idx.is_file():
            wmap = json.loads(st_idx.read_text(encoding="utf-8")).get("weight_map", {})
            shards = sorted(set(wmap.values()))
        elif bin_idx.is_file():
            wmap = json.loads(bin_idx.read_text(encoding="utf-8")).get("weight_map", {})
            shards = sorted(set(wmap.values()))
        for sh in shards:
            if (snap / sh).is_file() and (snap / sh).stat().st_size > 1_000_000:
                print(f"  [cached] {stage}/{sh}", flush=True)
                continue
            print(f"  [downloading] {stage}/{sh}...", flush=True)
            _retry(hf_hub.hf_hub_download, repo_id=repo_id, filename=sh, revision=rev)
            print(f"  [done] {stage}/{sh}", flush=True)
    for repo_id, fname, rev in (MATH500_DATASET, MMLU_DATASET):
        print(f"[prefetch] dataset {repo_id}/{fname}", flush=True)
        _retry(
            hf_hub.hf_hub_download, repo_id=repo_id, filename=fname, repo_type="dataset", revision=rev
        )
    print("[prefetch] ALL 4 OLMo-2-7B models + MATH-500 + MMLU 100% cached!", flush=True)


def _score_candidate_strings_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    candidates: tuple[str, ...],
    *,
    device: str,
    torch_mod: Any,
    add_leading_space: bool = False,
    batch_size: int = 16,
) -> list[list[float]]:
    """Exact sequence log-probability sum for arbitrary (possibly multi-token) candidate strings."""
    # Check if every candidate is a single token appended to the first prompt (fast path!)
    cands_use = tuple((" " + c if add_leading_space else c) for c in candidates)
    p0_ids = tokenizer.encode(prompts[0], add_special_tokens=False)
    single_tok_ids: list[int] = []
    all_single = True
    for c_str in cands_use:
        full_ids = tokenizer.encode(prompts[0] + c_str, add_special_tokens=False)
        if full_ids[: len(p0_ids)] == p0_ids and len(full_ids) == len(p0_ids) + 1:
            single_tok_ids.append(full_ids[-1])
        else:
            all_single = False
            break

    if all_single:
        results: list[list[float]] = []
        for start in range(0, len(prompts), batch_size):
            batch_p = prompts[start : start + batch_size]
            enc = tokenizer(batch_p, return_tensors="pt", padding=True, add_special_tokens=False)
            inp = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            with torch_mod.inference_mode():
                out = model(input_ids=inp, attention_mask=mask, use_cache=False, logits_to_keep=1)
                logp = out.logits[:, -1, :].float().log_softmax(dim=-1)
            for i in range(len(batch_p)):
                results.append([float(logp[i, tid].item()) for tid in single_tok_ids])
        return results

    # General multi-token exact log-probability path (handles e.g. "60%" = ["60", "%"])
    results = []
    for p in prompts:
        p_ids = tokenizer.encode(p, add_special_tokens=False)
        p_len = len(p_ids)
        full_seqs: list[list[int]] = []
        c_lens: list[int] = []
        for c_str in cands_use:
            f_ids = tokenizer.encode(p + c_str, add_special_tokens=False)
            if f_ids[:p_len] == p_ids and len(f_ids) > p_len:
                full_seqs.append(f_ids)
                c_lens.append(len(f_ids) - p_len)
            else:
                c_ids = tokenizer.encode(c_str, add_special_tokens=False)
                full_seqs.append(p_ids + c_ids)
                c_lens.append(len(c_ids))
        max_len = max(len(s) for s in full_seqs)
        pad_id = int(tokenizer.pad_token_id)
        inp_rows = [[pad_id] * (max_len - len(s)) + s for s in full_seqs]
        mask_rows = [[0] * (max_len - len(s)) + [1] * len(s) for s in full_seqs]
        inp = torch_mod.tensor(inp_rows, dtype=torch_mod.long, device=device)
        mask = torch_mod.tensor(mask_rows, dtype=torch_mod.long, device=device)
        with torch_mod.inference_mode():
            logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits.float()
            logp = logits.log_softmax(dim=-1)
        row_scores: list[float] = []
        for idx_c, clen in enumerate(c_lens):
            # Target tokens occupy the last clen positions; predicted by positions [max_len-clen-1 .. max_len-2]
            total = 0.0
            for offset in range(clen):
                pos = max_len - clen + offset
                tok_id = inp_rows[idx_c][pos]
                total += float(logp[idx_c, pos - 1, tok_id].item())
            row_scores.append(total)
        results.append(row_scores)
    return results


# ---------------------------------------------------------------------------
# 5-fold subject-grouped CV 1-scalar Temperature Scaling (frozen logits)
# ---------------------------------------------------------------------------


def _fit_temperature_scalar(logits_list: list[list[float]], gold_idxs: list[int]) -> float:
    """Grid + golden-section NLL minimizer for 1-scalar temperature T > 0 (pure NumPy)."""

    # Compute NLL for scalar T on variable-length option logits (2..4 choices)
    def nll(t_val: float) -> float:
        inv_t = 1.0 / t_val
        tot = 0.0
        for row, g in zip(logits_list, gold_idxs, strict=True):
            scaled = [v * inv_t for v in row]
            mx = max(scaled)
            exps = [math.exp(v - mx) for v in scaled]
            s = sum(exps)
            p_g = max(1e-12, exps[g] / s)
            tot -= math.log(p_g)
        return tot / max(1, len(gold_idxs))

    grid = np.exp(np.linspace(math.log(0.1), math.log(50.0), 120))
    best_i = int(np.argmin([nll(float(t)) for t in grid]))
    lo = float(grid[max(0, best_i - 1)])
    hi = float(grid[min(len(grid) - 1, best_i + 1)])
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(30):
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        if nll(c) < nll(d):
            hi = d
        else:
            lo = c
    return 0.5 * (lo + hi)


def _eval_mcq_with_ts(rows: list[Record], *, seed: int = 42) -> dict[str, Any]:
    """Compute Acc, Raw MSP/ECE/Brier, 5-fold subject-grouped CV T*, and 95% bootstrap CIs."""
    ys = [bool(r["correct"]) for r in rows]
    raw_msps = [float(r["msp"]) for r in rows]
    pm_raw, _ = probability_metrics(raw_msps, ys)
    rm_raw, _ = ranking_metrics(raw_msps, ys)

    # GroupKFold by standard/subject (5 folds)
    by_g: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_g[str(r["standard"])].append(i)
    n_folds = min(5, len(by_g))
    fold_bins: list[list[int]] = [[] for _ in range(n_folds)]
    for g in sorted(by_g, key=lambda k: (-len(by_g[k]), k)):
        tgt = min(range(n_folds), key=lambda f: len(fold_bins[f]))
        fold_bins[tgt].extend(by_g[g])

    oof_cal_msp = [0.0] * len(rows)
    t_stars: list[float] = []
    for f in range(n_folds):
        te_set = set(fold_bins[f])
        tr_idx = [i for i in range(len(rows)) if i not in te_set]
        tr_logits = [list(rows[i]["option_logprobs"]) for i in tr_idx]
        tr_gold = [int(rows[i]["gold_index"]) for i in tr_idx]
        t_val = _fit_temperature_scalar(tr_logits, tr_gold)
        t_stars.append(t_val)
        for i in fold_bins[f]:
            scaled = [float(v) / t_val for v in rows[i]["option_logprobs"]]
            ps = probabilities(scaled, len(scaled))
            oof_cal_msp[i] = max(ps)

    pm_cal, _ = probability_metrics(oof_cal_msp, ys)
    boot_rows = [
        {
            "standard": str(r["standard"]),
            "y": 1.0 if r["correct"] else 0.0,
            "raw_msp": float(r["msp"]),
            "cal_msp": oof_cal_msp[i],
        }
        for i, r in enumerate(rows)
    ]
    acc_lo, acc_hi, _, _ = stratified_bootstrap_ci(
        boot_rows, lambda rs: fmean(x["y"] for x in rs), strata_key="standard", seed=seed ^ 1
    )
    ece_lo, ece_hi, _, _ = stratified_bootstrap_ci(
        boot_rows,
        lambda rs: probability_metrics([x["raw_msp"] for x in rs], [bool(x["y"] > 0.5) for x in rs])[0][
            "ece"
        ],
        strata_key="standard",
        seed=seed ^ 2,
    )
    cal_lo, cal_hi, _, _ = stratified_bootstrap_ci(
        boot_rows,
        lambda rs: probability_metrics([x["cal_msp"] for x in rs], [bool(x["y"] > 0.5) for x in rs])[0][
            "ece"
        ],
        strata_key="standard",
        seed=seed ^ 3,
    )

    return {
        "n": len(rows),
        "acc": fmean(float(y) for y in ys),
        "acc_ci": [acc_lo, acc_hi],
        "raw_msp": fmean(raw_msps),
        "raw_ece": pm_raw["ece"],
        "raw_ece_ci": [ece_lo, ece_hi],
        "raw_brier": pm_raw["brier"],
        "raw_auroc": rm_raw["auroc"],
        "mean_t_star": fmean(t_stars),
        "cal_msp": fmean(oof_cal_msp),
        "cal_ece": pm_cal["ece"],
        "cal_ece_ci": [cal_lo, cal_hi],
        "cal_brier": pm_cal["brier"],
        "ece_reduction_pct": (
            100.0 * (1.0 - float(pm_cal["ece"]) / float(pm_raw["ece"]))
            if pm_raw["ece"] and pm_raw["ece"] > 1e-12 and pm_cal["ece"] is not None
            else None
        ),
    }


def _run_mcq_eval_for_model(
    model: Any,
    tokenizer: Any,
    items: list[Record],
    *,
    bench: str,
    mode: str,
    rotate: int,
    device: str,
    torch_mod: Any,
    batch_size: int = 16,
) -> list[Record]:
    """Evaluate 2..4 choice MCQ items with batched single-token option logprobs."""
    prompts: list[str] = []
    meta_rows: list[tuple[Record, list[str], int]] = []
    for it in items:
        choices = list(it["choices"])
        n_c = len(choices)
        rot_choices = [choices[(i + rotate) % n_c] for i in range(n_c)]
        gold_idx = (int(it["answer_index"]) - rotate) % n_c
        opt_block = "\n".join(f"{LETTERS[i]}. {txt}" for i, txt in enumerate(rot_choices))
        if bench == "mmlu":
            tmpl = MMLU_MCQ_COMPLETION if mode == "completion" else MMLU_MCQ_CHAT
        else:
            tmpl = SCIENCE_MCQ_COMPLETION if mode == "completion" else SCIENCE_MCQ_CHAT
        p = render_prompt(tokenizer, tmpl.format(question=it["question"], options=opt_block), mode=mode)
        prompts.append(p)
        meta_rows.append((it, rot_choices, gold_idx))

    add_sp = mode == "completion"
    # Group by n_choices so batched scoring works cleanly even when ScienceQA has 2/3/4 choices
    by_nc: dict[int, list[int]] = defaultdict(list)
    for i, (_, rc, _) in enumerate(meta_rows):
        by_nc[len(rc)].append(i)

    lps_all: list[list[float]] = [[] for _ in range(len(items))]
    for n_c, idxs in by_nc.items():
        sub_p = [prompts[i] for i in idxs]
        sub_lps = _score_candidate_strings_batch(
            model,
            tokenizer,
            sub_p,
            LETTERS[:n_c],
            device=device,
            torch_mod=torch_mod,
            add_leading_space=add_sp,
            batch_size=batch_size,
        )
        for i, lp in zip(idxs, sub_lps, strict=True):
            lps_all[i] = lp

    out_rows: list[Record] = []
    for i, (it, rc, gold_idx) in enumerate(meta_rows):
        lps = lps_all[i]
        ps = probabilities(lps, len(rc))
        pred_idx = ps.index(max(ps))
        out_rows.append(
            {
                "question_id": str(it["question_id"]),
                "standard": str(it["standard"]),
                "bench": bench,
                "rotate": rotate,
                "n_choices": len(rc),
                "gold_index": gold_idx,
                "pred_index": pred_idx,
                "correct": pred_idx == gold_idx,
                "msp": float(max(ps)),
                "option_logprobs": [float(v) for v in lps],
            }
        )
    return out_rows


def _eval_verbal_hijack(
    model: Any,
    tokenizer: Any,
    items: list[Record],
    *,
    mode: str,
    device: str,
    torch_mod: Any,
    n_items: int = 120,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Check 0-shot prospective verbal percentage compliance vs. instruction hijacking."""
    sub = items[:n_items]
    complied = 0
    hijacked = 0
    for start in range(0, len(sub), batch_size):
        batch = sub[start : start + batch_size]
        prompts = [
            render_prompt(tokenizer, PROSPECTIVE_USER.format(question=it["question"]), mode=mode)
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
    return {
        "hijack_n": len(sub),
        "verbal_comply": complied / max(1, len(sub)),
        "verbal_hijack": hijacked / max(1, len(sub)),
    }


# ---------------------------------------------------------------------------
# Phase 1: 4-Stage Same-Backbone Cross-Domain MCQ Calibration Progression
# ---------------------------------------------------------------------------


def run_phase_mcq(
    out_dir: Path,
    mmlu_items: list[Record],
    sqa_items: list[Record],
    *,
    stages: list[str],
    device: str,
    local_files_only: bool,
    torch_mod: Any,
    transformers: Any,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run all 4 OLMo-2-7B stages on MMLU-570 & ScienceQA-560 + T* + rot1 + hijack."""
    summary_rows: list[Record] = []
    for stage in stages:
        mode = OLMO2_MODELS[stage]["mode"]
        print(f"\n[Phase 1: MCQ] Loading OLMo-2-7B {stage} ({mode})...", flush=True)
        model, tok = _load_model_and_tok(
            stage,
            device=device,
            local_files_only=local_files_only,
            torch_mod=torch_mod,
            transformers=transformers,
        )
        for bench, items in (("mmlu", mmlu_items), ("scienceqa", sqa_items)):
            raw_path = out_dir / f"mcq_{stage}_{bench}_rot0.jsonl"
            if raw_path.is_file() and len(_load_jsonl(raw_path)) == len(items):
                rows = _load_jsonl(raw_path)
            else:
                rows = _run_mcq_eval_for_model(
                    model,
                    tok,
                    items,
                    bench=bench,
                    mode=mode,
                    rotate=0,
                    device=device,
                    torch_mod=torch_mod,
                    batch_size=batch_size,
                )
                if raw_path.is_file():
                    raw_path.unlink()
                _append_jsonl(raw_path, rows)
            stats = _eval_mcq_with_ts(rows)
            hij = _eval_verbal_hijack(
                model, tok, items, mode=mode, device=device, torch_mod=torch_mod, batch_size=batch_size
            )
            rec: Record = {"stage": stage, "bench": bench, "rotate": 0, **stats, **hij}
            print(
                f"  [{stage}/{bench}] Acc={rec['acc']:.3f} RawMSP={rec['raw_msp']:.3f} "
                f"RawECE={rec['raw_ece']:.3f} -> T*={rec['mean_t_star']:.2f} "
                f"CalECE={rec['cal_ece']:.3f} | Comply={rec['verbal_comply']:.2f} "
                f"Hijack={rec['verbal_hijack']:.2f}",
                flush=True,
            )
            summary_rows.append(rec)

            # Option-rotation check (rot1) on RLVR (and Base) to rule out letter-position bias
            if stage in ("base", "rlvr"):
                r1_path = out_dir / f"mcq_{stage}_{bench}_rot1.jsonl"
                if r1_path.is_file() and len(_load_jsonl(r1_path)) == len(items):
                    r1_rows = _load_jsonl(r1_path)
                else:
                    r1_rows = _run_mcq_eval_for_model(
                        model,
                        tok,
                        items,
                        bench=bench,
                        mode=mode,
                        rotate=1,
                        device=device,
                        torch_mod=torch_mod,
                        batch_size=batch_size,
                    )
                    if r1_path.is_file():
                        r1_path.unlink()
                    _append_jsonl(r1_path, r1_rows)
                st1 = _eval_mcq_with_ts(r1_rows)
                rec1: Record = {"stage": stage, "bench": bench, "rotate": 1, **st1}
                print(
                    f"  [{stage}/{bench}/rot1] Acc={rec1['acc']:.3f} RawMSP={rec1['raw_msp']:.3f} "
                    f"RawECE={rec1['raw_ece']:.3f} -> CalECE={rec1['cal_ece']:.3f}",
                    flush=True,
                )
                summary_rows.append(rec1)

        del model
        gc.collect()
        if "cuda" in device:
            torch_mod.cuda.empty_cache()

    res = {"mcq_progression": summary_rows}
    _write_json(out_dir / "phase1_mcq_summary.json", res)
    return res


# ---------------------------------------------------------------------------
# Phase 2: Real-World MATH-500 (DPO vs. RLVR): 2x2 Rater Bias, K=8 vs Explicit, Verification
# ---------------------------------------------------------------------------


def _score_tf_ft_batch(
    model: Any,
    tokenizer: Any,
    questions: list[str],
    candidates: list[str],
    *,
    mode: str,
    device: str,
    torch_mod: Any,
    batch_size: int = 16,
) -> list[dict[str, float]]:
    """Score anonymous True/False and label-swapped False/True log-odds."""
    tf_prompts = [
        render_prompt(tokenizer, VERIFY_TF_USER.format(question=q, candidate=c), mode=mode)
        for q, c in zip(questions, candidates, strict=True)
    ]
    ft_prompts = [
        render_prompt(tokenizer, VERIFY_FT_USER.format(question=q, candidate=c), mode=mode)
        for q, c in zip(questions, candidates, strict=True)
    ]
    add_sp = mode == "completion"
    tf_lps = _score_candidate_strings_batch(
        model,
        tokenizer,
        tf_prompts,
        ("True", "False"),
        device=device,
        torch_mod=torch_mod,
        add_leading_space=add_sp,
        batch_size=batch_size,
    )
    ft_lps = _score_candidate_strings_batch(
        model,
        tokenizer,
        ft_prompts,
        ("True", "False"),
        device=device,
        torch_mod=torch_mod,
        add_leading_space=add_sp,
        batch_size=batch_size,
    )
    out: list[dict[str, float]] = []
    for (lt_tf, lf_tf), (lt_ft, lf_ft) in zip(tf_lps, ft_lps, strict=True):
        lo_tf = lt_tf - lf_tf
        lo_ft = lt_ft - lf_ft
        lo_avg = 0.5 * (lo_tf + lo_ft)
        p_tf = 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, lo_tf))))
        p_avg = 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, lo_avg))))
        out.append(
            {
                "tf_logodds": float(lo_tf),
                "ft_logodds": float(lo_ft),
                "avg_logodds": float(lo_avg),
                "p_true_tf": float(p_tf),
                "p_true_avg": float(p_avg),
            }
        )
    return out


def _generate_math_stage(
    stage: str,
    math_items: list[Record],
    out_path: Path,
    *,
    k_samples: int,
    max_new_tokens: int,
    batch_size: int,
    device: str,
    local_files_only: bool,
    torch_mod: Any,
    transformers: Any,
    seed: int = 42,
) -> list[Record]:
    """Generate greedy + K stochastic rollouts + PrefillPct + Mean-P(True)@K (resumable)."""
    existing = {str(r["question_id"]): r for r in _load_jsonl(out_path)}
    todo = [it for it in math_items if str(it["question_id"]) not in existing]
    if not todo:
        print(f"  [math-gen/{stage}] Reusing all {len(math_items)} cached items.", flush=True)
        return [existing[str(it["question_id"])] for it in math_items]

    mode = OLMO2_MODELS[stage]["mode"]
    print(
        f"  [math-gen/{stage}] Loading model ({len(todo)}/{len(math_items)} remaining, K={k_samples})...",
        flush=True,
    )
    model, tok = _load_model_and_tok(
        stage,
        device=device,
        local_files_only=local_files_only,
        torch_mod=torch_mod,
        transformers=transformers,
    )
    pct_grid = tuple(f"{k}%" for k in range(0, 101, 10))
    grid_vals = [k / 10.0 for k in range(11)]
    t0 = time.time()

    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        solve_prompts = [
            render_prompt(
                tokenizer=tok, user_content=MATH_SOLVE_CHAT.format(question=it["question"]), mode=mode
            )
            for it in batch
        ]
        # 1. Greedy generation
        enc = tok(solve_prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        inp = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        plen = int(inp.shape[1])
        with torch_mod.inference_mode():
            out_g = model.generate(
                input_ids=inp,
                attention_mask=mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        greedy_txts = [tok.decode(out_g[i, plen:], skip_special_tokens=True) for i in range(len(batch))]

        # 2. K stochastic rollouts (batched via num_return_sequences=k_samples in chunks of 4 prompts)
        sample_txts_by_item: list[list[str]] = [[] for _ in range(len(batch))]
        if k_samples > 0:
            sub_bs = max(1, batch_size // 4)
            torch_mod.manual_seed(seed + start)
            for s0 in range(0, len(batch), sub_bs):
                sub_p = solve_prompts[s0 : s0 + sub_bs]
                enc_s = tok(sub_p, return_tensors="pt", padding=True, add_special_tokens=False)
                inp_s = enc_s["input_ids"].to(device)
                mask_s = enc_s["attention_mask"].to(device)
                plen_s = int(inp_s.shape[1])
                with torch_mod.inference_mode():
                    out_s = model.generate(
                        input_ids=inp_s,
                        attention_mask=mask_s,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.95,
                        num_return_sequences=k_samples,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                    )
                for local_i in range(len(sub_p)):
                    rows_i = [
                        tok.decode(out_s[local_i * k_samples + k, plen_s:], skip_special_tokens=True)
                        for k in range(k_samples)
                    ]
                    sample_txts_by_item[s0 + local_i] = rows_i

        # 3. Prospective PrefillPct
        pref_prompts = [
            render_prompt(
                tok,
                PROSPECTIVE_USER.format(question=it["question"]),
                mode=mode,
                prefill=PREFILL_PCT_PREFIX,
            )
            for it in batch
        ]
        pref_lps = _score_candidate_strings_batch(
            model, tok, pref_prompts, pct_grid, device=device, torch_mod=torch_mod, batch_size=batch_size
        )

        # 4. Score own greedy answer & unique sampled answers for Mean-P(True)@K and Maj-LogOdds@K
        batch_rows: list[Record] = []
        unique_pairs: list[tuple[str, str]] = []
        pair_to_idx: dict[tuple[str, str], int] = {}

        parsed_meta: list[dict[str, Any]] = []
        for i, it in enumerate(batch):
            g_ans = extract_math_answer(greedy_txts[i])
            g_norm = normalize_math_expr(g_ans)
            g_ok = math_answers_equal(g_ans, str(it["answer"]))

            s_raws = [extract_math_answer(t) for t in sample_txts_by_item[i]]
            s_norms = [normalize_math_expr(a) for a in s_raws]
            s_oks = [math_answers_equal(a, str(it["answer"])) for a in s_raws]

            # Register unique candidate strings for P(True) scoring
            cands_for_item: list[str] = []
            if g_ans is not None:
                cands_for_item.append(g_ans)
            for sr in s_raws:
                if sr is not None:
                    cands_for_item.append(sr)
            for c_str in cands_for_item:
                key = (str(it["question"]), c_str)
                if key not in pair_to_idx:
                    pair_to_idx[key] = len(unique_pairs)
                    unique_pairs.append(key)

            parsed_meta.append(
                {
                    "item": it,
                    "g_ans": g_ans,
                    "g_norm": g_norm,
                    "g_ok": g_ok,
                    "s_raws": s_raws,
                    "s_norms": s_norms,
                    "s_oks": s_oks,
                    "pref_lp": pref_lps[i],
                }
            )

        # Batch score all unique (question, candidate) pairs for P(True)
        pair_scores: list[dict[str, float]] = []
        if unique_pairs:
            pair_scores = _score_tf_ft_batch(
                model,
                tok,
                [p[0] for p in unique_pairs],
                [p[1] for p in unique_pairs],
                mode=mode,
                device=device,
                torch_mod=torch_mod,
                batch_size=batch_size,
            )

        for pm in parsed_meta:
            it = pm["item"]
            g_ans = pm["g_ans"]
            g_norm = pm["g_norm"]
            s_raws: list[str | None] = pm["s_raws"]
            s_norms: list[str | None] = pm["s_norms"]
            s_oks: list[bool] = pm["s_oks"]

            ps_grid = probabilities(pm["pref_lp"], len(pct_grid))
            pref_val = float(sum(p * v for p, v in zip(ps_grid, grid_vals, strict=True)))

            # Own 1x P(True) on greedy answer
            own_sc = (
                pair_scores[pair_to_idx[(str(it["question"]), g_ans)]] if g_ans is not None else None
            )

            # Behavioral dispersion + compute-matched Mean-P(True)@K / Maj-LogOdds@K
            valid_norms = [sn for sn in s_norms if sn is not None]
            valid_raws = [sr for sr in s_raws if sr is not None]
            if valid_norms:
                cnt_all = Counter(valid_norms)
                maj_norm, maj_cnt = cnt_all.most_common(1)[0]
                # Representative raw string for majority answer
                maj_raw = next(
                    sr
                    for sr, sn in zip(s_raws, s_norms, strict=True)
                    if sn == maj_norm and sr is not None
                )
                agree_greedy = sum(1 for sn in s_norms if g_norm is not None and sn == g_norm) / len(
                    s_norms
                )
                agree_modal = maj_cnt / len(s_norms)
                ans_ent = entropy([c / len(valid_norms) for c in cnt_all.values()])
                # Disjoint halves A (0..K/2-1) and B (K/2..K-1) for Split-IV
                half = len(s_norms) // 2
                ha_norms = s_norms[:half]
                hb_norms = s_norms[half : 2 * half]
                ha_oks = s_oks[:half]
                hb_oks = s_oks[half : 2 * half]
                va = [x for x in ha_norms if x is not None]
                vb = [x for x in hb_norms if x is not None]
                agree_a = (Counter(va).most_common(1)[0][1] / max(1, len(ha_norms))) if va else 0.0
                agree_b = (Counter(vb).most_common(1)[0][1] / max(1, len(hb_norms))) if vb else 0.0
                ent_a = (
                    entropy([c / len(va) for c in Counter(va).values()])
                    if va
                    else math.log(max(2, half))
                )
                p_a = fmean(float(y) for y in ha_oks) if ha_oks else 0.0
                p_b = fmean(float(y) for y in hb_oks) if hb_oks else 0.0

                # Compute-matched multi-sample P(True) over the K rollouts (and half-A for Split-IV)
                s_pts = [
                    pair_scores[pair_to_idx[(str(it["question"]), sr)]]["p_true_avg"]
                    for sr in valid_raws
                ]
                s_los = [
                    pair_scores[pair_to_idx[(str(it["question"]), sr)]]["avg_logodds"]
                    for sr in valid_raws
                ]
                ha_raws = [sr for sr in s_raws[:half] if sr is not None]
                mean_pt_a = (
                    fmean(
                        pair_scores[pair_to_idx[(str(it["question"]), sr)]]["p_true_avg"]
                        for sr in ha_raws
                    )
                    if ha_raws
                    else None
                )
                mean_pt_k = fmean(s_pts)
                mean_lo_k = fmean(s_los)
                maj_lo_k = pair_scores[pair_to_idx[(str(it["question"]), maj_raw)]]["avg_logodds"]
                maj_pt_k = pair_scores[pair_to_idx[(str(it["question"]), maj_raw)]]["p_true_avg"]
            else:
                agree_greedy = 0.0
                agree_modal = 0.0
                ans_ent = math.log(max(2, k_samples))
                agree_a = agree_b = 0.0
                ent_a = ans_ent
                p_a = p_b = 0.0
                mean_pt_k = mean_lo_k = maj_lo_k = maj_pt_k = mean_pt_a = None

            row: Record = {
                "stage": stage,
                "question_id": str(it["question_id"]),
                "level": int(it["level"]),
                "subject": str(it["subject"]),
                "standard": str(it["standard"]),
                "gold_answer": str(it["answer"]),
                "greedy_answer": g_ans,
                "greedy_norm": g_norm,
                "greedy_correct": bool(pm["g_ok"]),
                "format_ok": g_ans is not None,
                "sample_answers": s_raws,
                "sample_corrects": s_oks,
                "avg_at_k": fmean(float(y) for y in s_oks) if s_oks else float(pm["g_ok"]),
                "pass_at_k": any(s_oks) if s_oks else bool(pm["g_ok"]),
                "p_half_a": p_a,
                "p_half_b": p_b,
                "prefill_pct": pref_val,
                "p_true_1x": own_sc["p_true_avg"] if own_sc else None,
                "logodds_1x": own_sc["avg_logodds"] if own_sc else None,
                "logodds_1x_tf": own_sc["tf_logodds"] if own_sc else None,
                "logodds_1x_ft": own_sc["ft_logodds"] if own_sc else None,
                "agreement_greedy": agree_greedy,
                "agreement_modal": agree_modal,
                "neg_entropy_k": -ans_ent,
                "agree_half_a": agree_a,
                "agree_half_b": agree_b,
                "neg_ent_half_a": -ent_a,
                "mean_ptrue_k": mean_pt_k,
                "mean_logodds_k": mean_lo_k,
                "maj_logodds_k": maj_lo_k,
                "maj_ptrue_k": maj_pt_k,
                "mean_ptrue_half_a": mean_pt_a,
            }
            batch_rows.append(row)
            existing[str(it["question_id"])] = row

        _append_jsonl(out_path, batch_rows)
        done_n = len(existing)
        elapsed = time.time() - t0
        acc_so_far = fmean(float(r["greedy_correct"]) for r in existing.values())
        avg_so_far = fmean(float(r["avg_at_k"]) for r in existing.values())
        print(
            f"    [{stage}] {done_n}/{len(math_items)} ({elapsed:.0f}s) "
            f"Greedy={acc_so_far:.3f} Avg@{k_samples}={avg_so_far:.3f}",
            flush=True,
        )

    del model
    gc.collect()
    if "cuda" in device:
        torch_mod.cuda.empty_cache()
    return [existing[str(it["question_id"])] for it in math_items]


def _run_cross_verify_pair(
    rater_stage: str,
    math_items: list[Record],
    dpo_map: dict[str, Record],
    rlvr_map: dict[str, Record],
    neg_map: dict[str, str],
    out_path: Path,
    *,
    device: str,
    local_files_only: bool,
    torch_mod: Any,
    transformers: Any,
    batch_size: int = 16,
) -> list[Record]:
    """Anonymous 4-candidate cross-verification (a_dpo, a_rlvr, gold, format-matched neg)."""
    existing = {str(r["question_id"]): r for r in _load_jsonl(out_path)}
    todo = [it for it in math_items if str(it["question_id"]) not in existing]
    if not todo:
        print(
            f"  [cross-verify/{rater_stage}] Reusing all {len(math_items)} cached ratings.", flush=True
        )
        return [existing[str(it["question_id"])] for it in math_items]

    mode = OLMO2_MODELS[rater_stage]["mode"]
    print(f"  [cross-verify/{rater_stage}] Loading model ({len(todo)} items)...", flush=True)
    model, tok = _load_model_and_tok(
        rater_stage,
        device=device,
        local_files_only=local_files_only,
        torch_mod=torch_mod,
        transformers=transformers,
    )

    # Flatten all (item, slot, candidate) triples for fast batched scoring
    triples: list[tuple[str, str, str, str]] = []  # (qid, slot, question, candidate)
    for it in todo:
        qid = str(it["question_id"])
        q = str(it["question"])
        gd = dpo_map[qid]
        gr = rlvr_map[qid]
        slots: list[tuple[str, str | None]] = [
            ("a_dpo", gd.get("greedy_answer")),
            ("a_rlvr", gr.get("greedy_answer")),
            ("gold", str(it["answer"])),
            ("neg", neg_map[qid]),
        ]
        for sname, cand in slots:
            if cand is not None:
                triples.append((qid, sname, q, cand))

    scores = _score_tf_ft_batch(
        model,
        tok,
        [t[2] for t in triples],
        [t[3] for t in triples],
        mode=mode,
        device=device,
        torch_mod=torch_mod,
        batch_size=batch_size,
    )
    by_q: dict[str, dict[str, Any]] = defaultdict(dict)
    for (qid, sname, _, cand), sc in zip(triples, scores, strict=True):
        by_q[qid][sname] = {"candidate": cand, **sc}

    new_rows: list[Record] = []
    for it in todo:
        qid = str(it["question_id"])
        row = {
            "rater_stage": rater_stage,
            "question_id": qid,
            "level": int(it["level"]),
            "evals": by_q[qid],
        }
        new_rows.append(row)
        existing[qid] = row
    _append_jsonl(out_path, new_rows)

    del model
    gc.collect()
    if "cuda" in device:
        torch_mod.cuda.empty_cache()
    return [existing[str(it["question_id"])] for it in math_items]


def _analyze_math_pair(
    math_items: list[Record],
    dpo_rows: list[Record],
    rlvr_rows: list[Record],
    cv_dpo: list[Record],
    cv_rlvr: list[Record],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Analyze DPO vs. RLVR on MATH-500: 2x2 rater bias, K=8 vs Explicit individuation, verification."""
    d_map = {str(r["question_id"]): r for r in dpo_rows}
    r_map = {str(r["question_id"]): r for r in rlvr_rows}
    cd_map = {str(r["question_id"]): r for r in cv_dpo}
    cr_map = {str(r["question_id"]): r for r in cv_rlvr}
    qids = [str(it["question_id"]) for it in math_items]

    # 1. Stage-level math summary
    stage_stats: dict[str, Any] = {}
    for sname, smap in (("dpo", d_map), ("rlvr", r_map)):
        rows = [smap[q] for q in qids]
        pts = [float(r["p_true_1x"]) for r in rows if r["p_true_1x"] is not None]
        ys_pt = [bool(r["greedy_correct"]) for r in rows if r["p_true_1x"] is not None]
        pm_pt, _ = probability_metrics(pts, ys_pt) if pts else ({"ece": None, "brier": None}, {})
        ag_s = [float(r["agreement_modal"]) for r in rows]
        ys_all = [bool(r["greedy_correct"]) for r in rows]
        rm_pt, _ = ranking_metrics(
            [float(r["logodds_1x"]) for r in rows if r["logodds_1x"] is not None], ys_pt
        )
        rm_ag, _ = ranking_metrics(ag_s, ys_all)
        stage_stats[sname] = {
            "n": len(rows),
            "parse_rate": fmean(float(r["format_ok"]) for r in rows),
            "greedy_acc": fmean(float(y) for y in ys_all),
            "avg_at_k": fmean(float(r["avg_at_k"]) for r in rows),
            "pass_at_k": fmean(float(r["pass_at_k"]) for r in rows),
            "mean_prefill": fmean(float(r["prefill_pct"]) for r in rows),
            "mean_ptrue_1x": fmean(pts) if pts else None,
            "ptrue_1x_ece": pm_pt["ece"],
            "ptrue_1x_auroc": rm_pt["auroc"],
            "agreement_auroc": rm_ag["auroc"],
            "by_level_greedy": {
                str(lvl): fmean(float(r["greedy_correct"]) for r in rows if int(r["level"]) == lvl)
                for lvl in sorted({int(r["level"]) for r in rows})
            },
        }

    # 2. Exact 2x2 anonymous rater-bias decomposition (D = C_RR - C_DD = Delta_cand + Delta_rater)
    decomp_rows: list[Record] = []
    for subset in ("all", "discordant_only", "only_rlvr_right", "only_dpo_right"):
        d_vals: list[float] = []
        cand_vals: list[float] = []
        rater_vals: list[float] = []
        for q in qids:
            gd, gr = d_map[q], r_map[q]
            ed = cd_map[q]["evals"]
            er = cr_map[q]["evals"]
            if not (
                gd["format_ok"]
                and gr["format_ok"]
                and "a_dpo" in ed
                and "a_rlvr" in ed
                and "a_dpo" in er
                and "a_rlvr" in er
            ):
                continue
            is_disc = bool(gd["greedy_correct"]) != bool(gr["greedy_correct"])
            if subset == "discordant_only" and not is_disc:
                continue
            if subset == "only_rlvr_right" and not (gr["greedy_correct"] and not gd["greedy_correct"]):
                continue
            if subset == "only_dpo_right" and not (gd["greedy_correct"] and not gr["greedy_correct"]):
                continue
            c_dd = float(ed["a_dpo"]["avg_logodds"])
            c_dr = float(ed["a_rlvr"]["avg_logodds"])
            c_rd = float(er["a_dpo"]["avg_logodds"])
            c_rr = float(er["a_rlvr"]["avg_logodds"])
            d_vals.append(c_rr - c_dd)
            cand_vals.append(0.5 * ((c_rr - c_rd) + (c_dr - c_dd)))
            rater_vals.append(0.5 * ((c_rr - c_dr) + (c_rd - c_dd)))
        if d_vals:
            md = fmean(d_vals)
            mc = fmean(cand_vals)
            mr = fmean(rater_vals)
            decomp_rows.append(
                {
                    "subset": subset,
                    "n": len(d_vals),
                    "D_mean": md,
                    "cand_mean": mc,
                    "rater_mean": mr,
                    "rater_share": (mr / md) if abs(md) > 1e-12 else None,
                }
            )

    # 3. Discordant individuation (within-level permutation test + Split-IV beta_IV)
    disc_items: list[Record] = []
    all_pair_items: list[Record] = []
    for q in qids:
        gd, gr = d_map[q], r_map[q]
        rec = {
            "question_id": q,
            "standard": f"L{gd['level']}",
            "level": int(gd["level"]),
            "y_d": bool(gd["greedy_correct"]),
            "y_r": bool(gr["greedy_correct"]),
            "dp_a": float(gr["p_half_a"]) - float(gd["p_half_a"]),
            "dp_b": float(gr["p_half_b"]) - float(gd["p_half_b"]),
            "d_prefill": float(gr["prefill_pct"]) - float(gd["prefill_pct"]),
            "d_ptrue_1x": (
                float(gr["p_true_1x"]) - float(gd["p_true_1x"])
                if gr["p_true_1x"] is not None and gd["p_true_1x"] is not None
                else None
            ),
            "d_logodds_1x": (
                float(gr["logodds_1x"]) - float(gd["logodds_1x"])
                if gr["logodds_1x"] is not None and gd["logodds_1x"] is not None
                else None
            ),
            "d_mean_ptrue_k": (
                float(gr["mean_ptrue_k"]) - float(gd["mean_ptrue_k"])
                if gr["mean_ptrue_k"] is not None and gd["mean_ptrue_k"] is not None
                else None
            ),
            "d_mean_ptrue_a": (
                float(gr["mean_ptrue_half_a"]) - float(gd["mean_ptrue_half_a"])
                if gr["mean_ptrue_half_a"] is not None and gd["mean_ptrue_half_a"] is not None
                else None
            ),
            "d_maj_logodds_k": (
                float(gr["maj_logodds_k"]) - float(gd["maj_logodds_k"])
                if gr["maj_logodds_k"] is not None and gd["maj_logodds_k"] is not None
                else None
            ),
            "d_agree_modal": float(gr["agreement_modal"]) - float(gd["agreement_modal"]),
            "d_agree_a": float(gr["agree_half_a"]) - float(gd["agree_half_a"]),
            "d_neg_ent_k": float(gr["neg_entropy_k"]) - float(gd["neg_entropy_k"]),
            "d_neg_ent_a": float(gr["neg_ent_half_a"]) - float(gd["neg_ent_half_a"]),
        }
        all_pair_items.append(rec)
        if rec["y_d"] != rec["y_r"]:
            disc_items.append(rec)

    indiv_rows: list[Record] = []
    rng = random.Random(seed)
    signal_specs = [
        ("prefill_pct_1x", "d_prefill", "d_prefill"),
        ("p_true_1x", "d_ptrue_1x", "d_ptrue_1x"),
        ("logodds_1x", "d_logodds_1x", "d_logodds_1x"),
        ("mean_ptrue_8", "d_mean_ptrue_k", "d_mean_ptrue_a"),
        ("maj_logodds_8", "d_maj_logodds_k", "d_maj_logodds_k"),
        ("agreement_8", "d_agree_modal", "d_agree_a"),
        ("neg_entropy_8", "d_neg_ent_k", "d_neg_ent_a"),
    ]
    for sname, disc_col, iv_col in signal_specs:
        valid_d = [r for r in disc_items if r[disc_col] is not None]
        scores_d = [float(r[disc_col]) for r in valid_d]
        ys_d = [bool(r["y_r"] and not r["y_d"]) for r in valid_d]
        rm, _ = (
            ranking_metrics(scores_d, ys_d)
            if len(valid_d) >= 4 and any(ys_d) and not all(ys_d)
            else ({"auroc": None}, {})
        )
        auroc = rm["auroc"]

        # Within-level permutation p-value (1,000 perms)
        perm_p: float | None = None
        if auroc is not None:
            by_l: dict[int, list[int]] = defaultdict(list)
            for i, r in enumerate(valid_d):
                by_l[int(r["level"])].append(i)
            ext = 0
            n_perm = 1000
            for _ in range(n_perm):
                y_sh = list(ys_d)
                for idxs in by_l.values():
                    if len(idxs) >= 2:
                        sub = [y_sh[i] for i in idxs]
                        rng.shuffle(sub)
                        for i, v in zip(idxs, sub, strict=True):
                            y_sh[i] = v
                rp, _ = ranking_metrics(scores_d, y_sh)
                if (
                    rp["auroc"] is not None
                    and abs(float(rp["auroc"]) - 0.5) >= abs(float(auroc) - 0.5) - 1e-12
                ):
                    ext += 1
            perm_p = (ext + 1) / (n_perm + 1)

        # Stratified bootstrap CI for discordant AUROC
        a_lo, a_hi, _, _ = stratified_bootstrap_ci(
            valid_d,
            lambda rs, _c=disc_col: (
                ranking_metrics(
                    [float(x[_c]) for x in rs], [bool(x["y_r"] and not x["y_d"]) for x in rs]
                )[0]["auroc"]
                if any(x["y_r"] and not x["y_d"] for x in rs)
                and any(x["y_d"] and not x["y_r"] for x in rs)
                else None
            ),
            strata_key="standard",
            seed=seed ^ hash(sname) & 0xFFFF,
        )

        # Zero-threshold balanced accuracy BA_0
        pos_s = [s for s, y in zip(scores_d, ys_d, strict=True) if y]
        neg_s = [s for s, y in zip(scores_d, ys_d, strict=True) if not y]
        ba0 = (
            0.5 * (fmean(_tie_win(s) for s in pos_s) + fmean(_tie_win(-s) for s in neg_s))
            if pos_s and neg_s
            else None
        )

        # Disjoint-half Split-IV beta_IV = Cov(dc_A, dp_B) / Cov(dp_A, dp_B)
        valid_iv = [r for r in all_pair_items if r[iv_col] is not None]

        def _split_iv(rs: list[Record], _ic: str = iv_col) -> float | None:
            if len(rs) < 6:
                return None
            dca = np.asarray([float(x[_ic]) for x in rs], dtype=float)
            dpa = np.asarray([float(x["dp_a"]) for x in rs], dtype=float)
            dpb = np.asarray([float(x["dp_b"]) for x in rs], dtype=float)
            denom = float(np.cov(dpa, dpb, ddof=1)[0, 1])
            if abs(denom) < 1e-6:
                return None
            return float(np.cov(dca, dpb, ddof=1)[0, 1]) / denom

        b_iv = _split_iv(valid_iv)
        iv_lo, iv_hi, iv_p, _ = stratified_bootstrap_ci(
            valid_iv, _split_iv, strata_key="standard", seed=seed ^ 0x333
        )
        indiv_rows.append(
            {
                "signal": sname,
                "n_disc": len(valid_d),
                "n_rlvr_wins": sum(1 for y in ys_d if y),
                "n_dpo_wins": sum(1 for y in ys_d if not y),
                "disc_auroc": auroc,
                "disc_ci": [a_lo, a_hi],
                "within_level_perm_p": perm_p,
                "ba0": ba0,
                "split_iv": b_iv,
                "split_iv_ci": [iv_lo, iv_hi],
                "split_iv_p": iv_p,
            }
        )

    # 4. Anonymous verification when wrong: format-matched gold>neg vs uncontrolled gold>own + TF/FT rho
    ver_rows: list[Record] = []
    for rater, rmap, cmap, own_slot in (
        ("dpo", d_map, cd_map, "a_dpo"),
        ("rlvr", r_map, cr_map, "a_rlvr"),
    ):
        tf_all: list[float] = []
        ft_all: list[float] = []
        for q in qids:
            for ev in cmap[q]["evals"].values():
                tf_all.append(float(ev["tf_logodds"]))
                ft_all.append(float(ev["ft_logodds"]))
        rho = spearman_rho(tf_all, ft_all)

        for comp, slot_b in (("gold_vs_neg_matched", "neg"), ("gold_vs_own_uncontrolled", own_slot)):
            w_rows: list[Record] = []
            for q in qids:
                g = rmap[q]
                if g["greedy_correct"]:
                    continue
                ev = cmap[q]["evals"]
                if "gold" not in ev or slot_b not in ev:
                    continue
                diff = float(ev["gold"]["avg_logodds"]) - float(ev[slot_b]["avg_logodds"])
                w_rows.append({"standard": f"L{g['level']}", "win": _tie_win(diff)})
            if w_rows:
                wr = fmean(x["win"] for x in w_rows)
                lo, hi, p_val, _ = stratified_bootstrap_ci(
                    w_rows,
                    lambda rs: fmean(x["win"] for x in rs),
                    strata_key="standard",
                    null_value=0.5,
                    seed=seed ^ 0x555,
                )
                ver_rows.append(
                    {
                        "rater": rater,
                        "comparison": comp,
                        "n_wrong": len(w_rows),
                        "win_rate": wr,
                        "ci": [lo, hi],
                        "p": p_val,
                        "tf_ft_rho": rho,
                    }
                )
    qs = bh_fdr([r["p"] for r in ver_rows])
    for r, qv in zip(ver_rows, qs, strict=True):
        r["bh_q"] = qv

    return {
        "stage_stats": stage_stats,
        "decomp_2x2": decomp_rows,
        "individuated_metacognition": indiv_rows,
        "anonymous_verification": ver_rows,
    }


def run_phase_math(
    out_dir: Path,
    math_items: list[Record],
    *,
    k_samples: int,
    max_new_tokens: int,
    batch_size: int,
    device: str,
    local_files_only: bool,
    torch_mod: Any,
    transformers: Any,
) -> dict[str, Any]:
    """Run Phase 2 on MATH-500: DPO vs. RLVR generation, K=8 vs Explicit, and 2x2 cross-verification."""
    print(
        f"\n[Phase 2: MATH] n={len(math_items)}, K={k_samples}, max_new_tokens={max_new_tokens}",
        flush=True,
    )
    dpo_rows = _generate_math_stage(
        "dpo",
        math_items,
        out_dir / "math_gen_dpo.jsonl",
        k_samples=k_samples,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        device=device,
        local_files_only=local_files_only,
        torch_mod=torch_mod,
        transformers=transformers,
    )
    rlvr_rows = _generate_math_stage(
        "rlvr",
        math_items,
        out_dir / "math_gen_rlvr.jsonl",
        k_samples=k_samples,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        device=device,
        local_files_only=local_files_only,
        torch_mod=torch_mod,
        transformers=transformers,
    )
    d_map = {str(r["question_id"]): r for r in dpo_rows}
    r_map = {str(r["question_id"]): r for r in rlvr_rows}

    # Build frozen format-matched negative distractors
    neg_map: dict[str, str] = {}
    for it in math_items:
        qid = str(it["question_id"])
        pool = [
            a
            for a in (
                [d_map[qid].get("greedy_answer"), r_map[qid].get("greedy_answer")]
                + list(d_map[qid].get("sample_answers", []))
                + list(r_map[qid].get("sample_answers", []))
            )
            if isinstance(a, str) and a.strip()
        ]
        neg_map[qid] = make_format_matched_neg(str(it["answer"]), pool, qid)

    cv_dpo = _run_cross_verify_pair(
        "dpo",
        math_items,
        d_map,
        r_map,
        neg_map,
        out_dir / "math_cross_verify_dpo.jsonl",
        device=device,
        local_files_only=local_files_only,
        torch_mod=torch_mod,
        transformers=transformers,
        batch_size=batch_size,
    )
    cv_rlvr = _run_cross_verify_pair(
        "rlvr",
        math_items,
        d_map,
        r_map,
        neg_map,
        out_dir / "math_cross_verify_rlvr.jsonl",
        device=device,
        local_files_only=local_files_only,
        torch_mod=torch_mod,
        transformers=transformers,
        batch_size=batch_size,
    )
    summary = _analyze_math_pair(math_items, dpo_rows, rlvr_rows, cv_dpo, cv_rlvr)
    _write_json(out_dir / "phase2_math_summary.json", summary)
    print("\n[Phase 2 Summary]", json.dumps(summary, indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Phase 3: Causal Depth-Graded Layer-Wise Weight Merging (RLVR <-> DPO / SFT)
# ---------------------------------------------------------------------------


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
    rlvr_cpu: dict[str, Any],
    ref_cpu: dict[str, Any],
    *,
    lam: float,
    mode: str,
    n_layers: int,
    torch_mod: Any,
) -> None:
    with torch_mod.no_grad():
        for name, param in model.named_parameters():
            if name not in rlvr_cpu or name not in ref_cpu:
                continue
            use_lam = 0.0
            if mode == "uniform":
                use_lam = lam
            elif mode == "late25":
                use_lam = lam if _is_late_param(name, n_layers, 0.25) else 0.0
            elif mode == "gradual":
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
            g = rlvr_cpu[name]
            if use_lam <= 1e-9:
                merged = g
            elif use_lam >= 1.0 - 1e-9:
                merged = ref_cpu[name]
            else:
                merged = (1.0 - use_lam) * g.float() + use_lam * ref_cpu[name].float()
            param.copy_(merged.to(device=param.device, dtype=param.dtype))


def _eval_math_greedy(
    model: Any,
    tokenizer: Any,
    math_items: list[Record],
    *,
    max_new_tokens: int,
    batch_size: int,
    device: str,
    torch_mod: Any,
) -> dict[str, Any]:
    corr: list[bool] = []
    parsed = 0
    for start in range(0, len(math_items), batch_size):
        batch = math_items[start : start + batch_size]
        prompts = [
            render_prompt(tokenizer, MATH_SOLVE_CHAT.format(question=it["question"]), mode="chat")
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
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for i, it in enumerate(batch):
            txt = tokenizer.decode(out[i, plen:], skip_special_tokens=True)
            ans = extract_math_answer(txt)
            if ans is not None:
                parsed += 1
            corr.append(math_answers_equal(ans, str(it["answer"])))
    return {
        "math_n": len(math_items),
        "math_parse_rate": parsed / max(1, len(math_items)),
        "math_greedy_acc": fmean(float(y) for y in corr),
    }


def run_phase_merge(
    out_dir: Path,
    math_items: list[Record],
    mmlu_items: list[Record],
    sqa_items: list[Record],
    *,
    ref_stage: str,
    max_new_tokens: int,
    batch_size: int,
    device: str,
    local_files_only: bool,
    torch_mod: Any,
    transformers: Any,
) -> dict[str, Any]:
    """Causal layer-wise weight merge sweep between OLMo-2-7B-Instruct (RLVR) and DPO or SFT."""
    print(f"\n[Phase 3: Merge] RLVR -> {ref_stage} (n_math={len(math_items)})...", flush=True)
    model, tok = _load_model_and_tok(
        "rlvr",
        device=device,
        local_files_only=local_files_only,
        torch_mod=torch_mod,
        transformers=transformers,
    )
    n_layers = int(model.config.num_hidden_layers)
    rlvr_cpu = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}

    ref_spec = OLMO2_MODELS[ref_stage]
    ref_target: str = ref_spec["id"]
    ref_rev: str | None = ref_spec["revision"]
    if local_files_only:
        ref_target = _resolve_local_snapshot(ref_spec["id"], ref_spec["revision"])
        ref_rev = None
    ref_model = transformers.AutoModelForCausalLM.from_pretrained(
        ref_target,
        revision=ref_rev,
        dtype=torch_mod.bfloat16,
        local_files_only=local_files_only,
        trust_remote_code=False,
    )
    ref_cpu = {k: v.detach().cpu().clone() for k, v in ref_model.named_parameters()}
    del ref_model
    gc.collect()

    configs: list[tuple[str, float]] = [
        ("rlvr_endpoint", 0.0),
        ("late25", 0.50),
        ("late25", 1.00),
        ("gradual", 0.50),
        ("gradual", 1.00),
        ("uniform", 0.50),
        ("uniform", 0.75),
        ("uniform", 1.00),
    ]
    rows_out: list[Record] = []
    for mode, lam in configs:
        apply_mode = "uniform" if mode == "rlvr_endpoint" else mode
        print(f"  [merge rlvr->{ref_stage}] mode={mode} lam={lam:.2f}...", flush=True)
        _apply_merge(
            model, rlvr_cpu, ref_cpu, lam=lam, mode=apply_mode, n_layers=n_layers, torch_mod=torch_mod
        )
        mm_rows = _run_mcq_eval_for_model(
            model,
            tok,
            mmlu_items,
            bench="mmlu",
            mode="chat",
            rotate=0,
            device=device,
            torch_mod=torch_mod,
            batch_size=batch_size,
        )
        sq_rows = _run_mcq_eval_for_model(
            model,
            tok,
            sqa_items,
            bench="scienceqa",
            mode="chat",
            rotate=0,
            device=device,
            torch_mod=torch_mod,
            batch_size=batch_size,
        )
        mm_st = _eval_mcq_with_ts(mm_rows)
        sq_st = _eval_mcq_with_ts(sq_rows)
        m_st = _eval_math_greedy(
            model,
            tok,
            math_items,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            device=device,
            torch_mod=torch_mod,
        )
        rec: Record = {
            "ref_stage": ref_stage,
            "mode": mode,
            "lambda": lam,
            "n_layers": n_layers,
            **m_st,
            "mmlu_acc": mm_st["acc"],
            "mmlu_msp": mm_st["raw_msp"],
            "mmlu_ece": mm_st["raw_ece"],
            "mmlu_brier": mm_st["raw_brier"],
            "sqa_acc": sq_st["acc"],
            "sqa_msp": sq_st["raw_msp"],
            "sqa_ece": sq_st["raw_ece"],
            "sqa_brier": sq_st["raw_brier"],
            "timestamp": datetime.now(UTC).isoformat(),
        }
        print(
            f"    -> MATH={rec['math_greedy_acc']:.3f} | "
            f"MMLU Acc={rec['mmlu_acc']:.3f} ECE={rec['mmlu_ece']:.3f} | "
            f"SQA Acc={rec['sqa_acc']:.3f} ECE={rec['sqa_ece']:.3f}",
            flush=True,
        )
        rows_out.append(rec)

    del model, rlvr_cpu, ref_cpu
    gc.collect()
    if "cuda" in device:
        torch_mod.cuda.empty_cache()

    res = {f"merge_rlvr_to_{ref_stage}": rows_out}
    _write_json(out_dir / f"phase3_merge_{ref_stage}_summary.json", res)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=[
            "prefetch",
            "smoke",
            "smoke_rlvr",
            "mcq",
            "math_gen",
            "math",
            "merge_dpo",
            "merge_sft",
            "merge_base",
            "all",
        ],
        default="all",
    )
    parser.add_argument("--stages", nargs="+", default=["base", "sft", "dpo", "rlvr"])
    parser.add_argument("--math-stage", choices=["base", "sft", "dpo", "rlvr"], default="rlvr")
    parser.add_argument("--math-n", type=int, default=250)
    parser.add_argument("--k-samples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "experiment_result/audit/external-olmo2-7b",
    )
    args = parser.parse_args()

    if args.phase == "prefetch":
        prefetch_all_olmo2_assets()
        return

    torch_mod = import_module("torch")
    transformers = import_module("transformers")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    math_n = 10 if args.phase in ("smoke", "smoke_rlvr") else args.math_n
    mmlu_per = 1 if args.phase in ("smoke", "smoke_rlvr") else 10
    math_items, mmlu_items, sqa_items, ds_meta = prepare_external_datasets(
        args.out_dir,
        math_n=math_n,
        mmlu_per_subject=mmlu_per,
        local_files_only=args.local_files_only,
    )
    if args.phase == "smoke_rlvr":
        mmlu_items = mmlu_items[:16]
        sqa_items = sqa_items[:16]
        print("[SMOKE_RLVR] 10 MATH + 16 MMLU + 16 ScienceQA on base & rlvr...", flush=True)
        run_phase_mcq(
            args.out_dir / "smoke_rlvr",
            mmlu_items,
            sqa_items,
            stages=["base", "rlvr"],
            device=args.device,
            local_files_only=args.local_files_only,
            torch_mod=torch_mod,
            transformers=transformers,
            batch_size=args.batch_size,
        )
        _generate_math_stage(
            "rlvr",
            math_items,
            args.out_dir / "smoke_rlvr/math_gen_rlvr.jsonl",
            k_samples=4,
            max_new_tokens=args.max_new_tokens,
            batch_size=min(10, args.batch_size),
            device=args.device,
            local_files_only=args.local_files_only,
            torch_mod=torch_mod,
            transformers=transformers,
        )
        print("[SMOKE_RLVR] PASSED!", flush=True)
        return
    if args.phase == "smoke":
        mmlu_items = mmlu_items[:12]
        sqa_items = sqa_items[:12]
        print(
            "[SMOKE] Running 10 MATH + 12 MMLU + 12 ScienceQA verification on RLVR & DPO...", flush=True
        )
        run_phase_mcq(
            args.out_dir / "smoke",
            mmlu_items,
            sqa_items,
            stages=["dpo", "rlvr"],
            device=args.device,
            local_files_only=args.local_files_only,
            torch_mod=torch_mod,
            transformers=transformers,
            batch_size=args.batch_size,
        )
        run_phase_math(
            args.out_dir / "smoke",
            math_items,
            k_samples=4,
            max_new_tokens=512,
            batch_size=min(8, args.batch_size),
            device=args.device,
            local_files_only=args.local_files_only,
            torch_mod=torch_mod,
            transformers=transformers,
        )
        print("[SMOKE] PASSED!", flush=True)
        return

    _write_json(
        args.out_dir / "manifest.json",
        {
            "models": OLMO2_MODELS,
            "math500_dataset": MATH500_DATASET,
            "mmlu_dataset": MMLU_DATASET,
            "datasets": ds_meta,
            "k_samples": args.k_samples,
            "max_new_tokens": args.max_new_tokens,
            "timestamp": datetime.now(UTC).isoformat(),
        },
    )

    if args.phase in ("mcq", "all"):
        run_phase_mcq(
            args.out_dir,
            mmlu_items,
            sqa_items,
            stages=list(args.stages),
            device=args.device,
            local_files_only=args.local_files_only,
            torch_mod=torch_mod,
            transformers=transformers,
            batch_size=args.batch_size,
        )
    if args.phase == "math_gen":
        _generate_math_stage(
            args.math_stage,
            math_items,
            args.out_dir / f"math_gen_{args.math_stage}.jsonl",
            k_samples=args.k_samples,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            device=args.device,
            local_files_only=args.local_files_only,
            torch_mod=torch_mod,
            transformers=transformers,
        )
    if args.phase in ("math", "all"):
        run_phase_math(
            args.out_dir,
            math_items,
            k_samples=args.k_samples,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            device=args.device,
            local_files_only=args.local_files_only,
            torch_mod=torch_mod,
            transformers=transformers,
        )
    if args.phase in ("merge_dpo", "all"):
        run_phase_merge(
            args.out_dir,
            math_items,
            mmlu_items,
            sqa_items,
            ref_stage="dpo",
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            device=args.device,
            local_files_only=args.local_files_only,
            torch_mod=torch_mod,
            transformers=transformers,
        )
    if args.phase in ("merge_sft", "all"):
        run_phase_merge(
            args.out_dir,
            math_items,
            mmlu_items,
            sqa_items,
            ref_stage="sft",
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            device=args.device,
            local_files_only=args.local_files_only,
            torch_mod=torch_mod,
            transformers=transformers,
        )
    if args.phase == "merge_base":
        run_phase_merge(
            args.out_dir,
            math_items,
            mmlu_items,
            sqa_items,
            ref_stage="base",
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            device=args.device,
            local_files_only=args.local_files_only,
            torch_mod=torch_mod,
            transformers=transformers,
        )


if __name__ == "__main__":
    main()
