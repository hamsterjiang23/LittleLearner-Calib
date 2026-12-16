"""Strict, deterministic score transformations for frozen-model evaluation."""

import math
import re
from collections import Counter

from littlelearner_calib.data import normalize_number

LEVELS = ("very low", "low", "medium", "high", "very high")
_REFUSAL = re.compile(
    r"\b(?:i (?:do not|don't|cannot|can't) (?:know|tell|answer|solve)"
    r"|i(?: am|'m) (?:unsure|not sure)|unknown|cannot determine|no idea)\b",
    re.I,
)


def is_refusal(text: str) -> bool:
    """Conservative English abstention indicator, independent of format failure."""
    return bool(_REFUSAL.search(text.replace("’", "'")))


def parse_answer(text: str) -> str | None:
    """Require a single numeric answer. Never search the reasoning for a matching number."""
    value = re.sub(r"^(?:final +)?answer\s*:\s*", "", text.strip(), flags=re.I)
    return normalize_number(value.removesuffix(".").strip())


def parse_percentage(text: str) -> float | None:
    """Only accept explicit percentages. A bare 0.8 could mean 0.8% or 80%."""
    value = text.strip().removesuffix(".").strip()
    match = re.fullmatch(r"([0-9]{1,3}(?:\.[0-9]+)?)\s*%", value)
    if not match:
        return None
    percent = float(match[1])
    return percent / 100 if percent <= 100 else None


def parse_linguistic(text: str) -> int | None:
    label = text.strip().lower().removesuffix(".").strip()
    return LEVELS.index(label) if label in LEVELS else None


def probabilities(loglikes: list[float], n: int) -> list[float]:
    if len(loglikes) != n or not all(math.isfinite(x) for x in loglikes):
        raise ValueError("Expected one finite log-likelihood per label")
    offset = max(loglikes)
    weights = [math.exp(x - offset) for x in loglikes]
    total = sum(weights)
    return [x / total for x in weights]


def entropy(probs: list[float]) -> float:
    """Shannon entropy in nats, including zero-probability cells by continuity."""
    return -sum(p * math.log(p) for p in probs if p > 0)


def sample_stats(
    fixed: str | None, gold: str, draws: list[str | None]
) -> tuple[float | None, float | None, float, int]:
    """Agreement, entropy over valid answers, end-to-end accuracy, number valid."""
    counts = Counter(x for x in draws if x is not None)
    valid = sum(counts.values())
    agreement = counts[fixed] / len(draws) if fixed is not None else None
    uncertainty = entropy([n / valid for n in counts.values()]) if valid else None
    return agreement, uncertainty, counts[gold] / len(draws), valid
