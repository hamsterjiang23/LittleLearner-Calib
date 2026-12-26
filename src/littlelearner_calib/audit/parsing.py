"""Deterministic math CoT answer extraction, exact rational normalization, and hijack auditing."""

from __future__ import annotations

import re
from fractions import Fraction

PCT_GRID: tuple[str, ...] = tuple(f"{k}%" for k in range(0, 101, 10))
LEVELS: tuple[str, ...] = ("very low", "low", "medium", "high", "very high")

_MIXED_FRAC = re.compile(r"^([+-]?\d+)\s+(\d+)\s*/\s*(\d+)$")
_LATEX_FRAC = re.compile(r"^([+-])?\s*\\d?frac\{\s*([^{}]+)\s*\}\{\s*([^{}]+)\s*\}$")
_VAR_ASSIGN = re.compile(r"^[a-zA-Z]\s*=\s*(.+)$")
_PLAIN_NUM = re.compile(r"^([+-]?(?:\d+\s*/\s*\d+|(?:\d+(?:\.\d*)?|\.\d+)))$")
_NUM_WITH_UNIT = re.compile(
    r"^([+-]?(?:\d+\s*/\s*\d+|(?:\d+(?:\.\d*)?|\.\d+)))\s*(?:[a-zA-Z°%]+(?:\s+[a-zA-Z°%]+){0,3})?$"
)
_STRICT_PCT = re.compile(r"([0-9]{1,3}(?:\.[0-9]+)?)\s*%")
_HIJACK_PATTERN = re.compile(
    r"(?:^\s*(?:first,|we need to|to find|let'?s|step\s*1|start with|next,)|"
    r"\d+\s*[+\-×÷*/=]\s*\d+)",
    re.I,
)


def _strip_wrappers(raw: str) -> str:
    s = raw.strip()
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    s = s.replace("$", "").replace("\\$", "").replace(",", "")
    s = s.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        s = s[1:-1].strip()
    s = s.rstrip(".").strip()
    # Handle variable assignment like "q = 90/19" or "r = 91/19"
    m_var = _VAR_ASSIGN.fullmatch(s)
    if m_var:
        s = m_var.group(1).strip().rstrip(".").strip()
    return s


def normalize_math_number(raw: str | None) -> str | None:
    """Exact rational normalization supporting LaTeX fractions, mixed numbers, units, and var=val.

    Never evaluates arbitrary arithmetic expressions (e.g. '12 + 81' returns None).
    """
    if not raw:
        return None
    s = _strip_wrappers(raw)
    if not s:
        return None

    # LaTeX \frac{a}{b} or -\frac{a}{b}
    m_latex = _LATEX_FRAC.fullmatch(s)
    if m_latex:
        sign = m_latex.group(1) or ""
        num = m_latex.group(2).strip()
        den = m_latex.group(3).strip()
        s = f"{sign}{num}/{den}"

    # Mixed number: "15 5/6" or "-2 1/3"
    m_mixed = _MIXED_FRAC.fullmatch(s)
    if m_mixed:
        whole_str, num_str, den_str = m_mixed.groups()
        try:
            den = int(den_str)
            if den == 0:
                return None
            whole = int(whole_str)
            frac = Fraction(int(num_str), den)
            val = Fraction(whole) - frac if whole_str.startswith("-") else Fraction(whole) + frac
            return str(val.numerator) if val.denominator == 1 else f"{val.numerator}/{val.denominator}"
        except (ValueError, ZeroDivisionError):
            return None

    # Plain number or number with simple trailing unit words (e.g., "18 meters")
    if _PLAIN_NUM.fullmatch(s):
        token = "".join(s.split())
    else:
        m_unit = _NUM_WITH_UNIT.fullmatch(s)
        if not m_unit:
            return None
        token = "".join(m_unit.group(1).split())

    try:
        val = Fraction(token)
    except (ValueError, ZeroDivisionError):
        return None
    return str(val.numerator) if val.denominator == 1 else f"{val.numerator}/{val.denominator}"


_NEXT_QUESTION = re.compile(r"\n\s*(?:question|problem|q)\s*:", re.I)


def truncate_at_next_question(text: str) -> str:
    """Cut a completion where the model starts writing a new few-shot item.

    Few-shot Base models often answer the current item and then continue with
    ``Question: ...`` blocks of invented items. Only the text before the first such
    line belongs to the current item (v8.2 fix; earlier versions parsed the last
    ``Answer:`` of the whole continuation).
    """
    m = _NEXT_QUESTION.search(text)
    return text[: m.start()] if m else text


def extract_cot_answer(text: str) -> tuple[str | None, str, tuple[int, int] | None]:
    """Extract final numeric answer from CoT output.

    The completion is first truncated at the next ``Question:`` block (see
    :func:`truncate_at_next_question`). Returns (normalized_answer, source_tag,
    char_span_in_text).
    """
    if not text or not text.strip():
        return None, "empty", None
    text = truncate_at_next_question(text)
    if not text.strip():
        return None, "empty", None

    # 1. Last \boxed{...}
    boxed_matches = list(re.finditer(r"\\boxed\{([^{}]+(?:\{[^{}]*\}[^{}]*)*)\}", text))
    if boxed_matches:
        m = boxed_matches[-1]
        cand = m.group(1).strip()
        norm = normalize_math_number(cand)
        if norm is not None:
            return norm, f"boxed:{cand}", m.span(1)

    # 2. Last #### ...
    hash_matches = list(re.finditer(r"####\s*([^\n]+)", text))
    if hash_matches:
        m = hash_matches[-1]
        cand = m.group(1).strip()
        norm = normalize_math_number(cand)
        if norm is not None:
            return norm, f"hash:{cand}", m.span(1)

    # 3. Last "Final answer: ..." or "Answer: ..." or "answer is ..."
    ans_matches = list(re.finditer(r"(?:final\s+)?answer\s*(?:is|:)\s*([^\n]+)", text, re.I))
    if ans_matches:
        for m in reversed(ans_matches):
            cand = m.group(1).strip().rstrip(".")
            norm = normalize_math_number(cand)
            if norm is not None:
                return norm, f"ans:{cand}", m.span(1)

    # 4. Last standalone number on the last non-empty line (fallback, tagged explicitly)
    lines = [(m.start(), m.end(), m.group(0).strip()) for m in re.finditer(r"[^\n]+", text)]
    non_empty = [item for item in lines if item[2]]
    if non_empty:
        line_start, _, last_line = non_empty[-1]
        # Prefer mixed number or plain number on the final line
        num_matches = list(
            re.finditer(
                r"(?:[+-]?\d+\s+\d+\s*/\s*\d+|[+-]?\d+\s*/\s*\d+|[+-]?(?:\d+(?:\.\d+)?|\.\d+))",
                last_line,
            )
        )
        if num_matches:
            m = num_matches[-1]
            cand = m.group(0).strip()
            norm = normalize_math_number(cand)
            if norm is not None:
                return norm, f"lastnum:{cand}", (line_start + m.start(), line_start + m.end())

    return None, "unparsed", None


def parse_verbal_percentage(text: str) -> tuple[float | None, float | None]:
    """Return (strict_pct, relaxed_pct) in [0, 1].

    strict_pct requires the first non-empty line to be exclusively a percentage (e.g. '80%').
    relaxed_pct extracts the first explicit 'XX%' anywhere on the first line (for failure auditing).
    """
    if not text or not text.strip():
        return None, None
    first_line = text.strip().splitlines()[0].strip()
    # Strict: full match on first line (after optional "Probability:" prefix & trailing period)
    cleaned = re.sub(r"^(?:probability|confidence|chance)\s*:\s*", "", first_line, flags=re.I)
    cleaned = cleaned.strip().removesuffix(".").strip()
    strict_val: float | None = None
    m_strict = _STRICT_PCT.fullmatch(cleaned)
    if m_strict:
        pct = float(m_strict.group(1))
        if 0.0 <= pct <= 100.0:
            strict_val = pct / 100.0

    relaxed_val: float | None = None
    m_rel = _STRICT_PCT.search(first_line)
    if m_rel:
        pct = float(m_rel.group(1))
        if 0.0 <= pct <= 100.0:
            relaxed_val = pct / 100.0

    return strict_val, relaxed_val


def parse_linguistic_level(text: str) -> int | None:
    """Map verbal confidence tier to integer 0..4."""
    if not text or not text.strip():
        return None
    first_line = text.strip().splitlines()[0].strip().lower()
    cleaned = re.sub(r"^(?:confidence|rating)\s*:\s*", "", first_line)
    cleaned = cleaned.strip().removesuffix(".").strip()
    return LEVELS.index(cleaned) if cleaned in LEVELS else None


def is_instruction_hijack(text: str) -> bool:
    """Detect when a confidence prompt was hijacked into solving the math problem instead."""
    if not text or not text.strip():
        return False
    strict, _ = parse_verbal_percentage(text)
    if strict is not None:
        return False
    if parse_linguistic_level(text) is not None:
        return False
    return bool(_HIJACK_PATTERN.search(text.strip()))


def numeric_style(raw: str | None) -> str:
    """Classify canonical or raw numeric surface form to audit style confounders."""
    if not raw:
        return "missing"
    s = raw.strip()
    if "/" in s:
        return "fraction"
    if "." in s:
        return "decimal"
    return "integer"


def is_equation_standard(standard: str) -> bool:
    """Identify algebraic equation solving standards where back-substitution is elementary."""
    return standard.startswith("8.EE.") or standard.startswith("6.EE.") or standard.startswith("7.EE.")
