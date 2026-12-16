"""Build deterministic paired open/choice tasks from pinned MathCAMPS originals."""

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import TypedDict
from urllib.request import urlopen

REVISION = "e6c276f660896fbf255f9f467c3d5a3fd5f94f42"
DIGEST = "2031791bad2dae10501633fc8e0f5770f2062b8ea6e95c20a8860e3922f740d8"
URL = f"https://huggingface.co/datasets/mathcamps/mathcamps/resolve/{REVISION}/mathcamps.json"
SEED = 42
# Allocations per grade give equal-sized in-scope and beyond-scope groups.
SMOKE = {2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 7: 2, 8: 4}
PILOT = {grade: 10 * n for grade, n in SMOKE.items()}
NUMERIC = re.compile(r"[+-]?(?:[0-9]+\s*/\s*[0-9]+|(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+))")


def normalize_number(text: str) -> str | None:
    """Exact rational value of one signed number. No expression evaluation."""
    value = text.strip().replace("−", "-")
    if not NUMERIC.fullmatch(value):
        return None
    try:
        return str(Fraction("".join(value.split())))
    except (ZeroDivisionError, ValueError):
        return None


@dataclass(frozen=True)
class Item:
    uid: str
    standard: str
    statement: str
    answer: str  # raw answer, preserves decimal vs fraction format

    @property
    def grade(self) -> int:
        return int(self.standard.partition(".")[0])


class Pair(TypedDict):
    question_id: str
    grade: int
    standard: str
    statement: str
    answer: str
    options: list[str]
    correct_option: str
    split: str


def _rank(*parts: str) -> bytes:
    return sha256("\0".join([str(SEED), *parts]).encode()).digest()


def _source(path: Path, allow_download: bool) -> bytes:
    if path.is_file():
        raw = path.read_bytes()
    elif allow_download:
        with urlopen(URL, timeout=60) as response:
            raw = response.read()
    else:
        raise FileNotFoundError(path)
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError(f"Unexpected MathCAMPS SHA-256 for {path}. Expected {DIGEST}")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return raw


def _filter(rows: list[dict[str, str]]) -> tuple[list[Item], dict[str, int]]:
    """Use the published filters, then keep one unambiguous numeric task per stem."""
    originals: list[Item] = []
    support: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row["type"] != "original-problem":
            continue
        item = Item(row["id"], row["standard"], row["statement"].strip(), row["answer"].strip())
        originals.append(item)
        support[item.standard].add(item.answer)
    if len({item.uid for item in originals}) != len(originals):
        raise ValueError("duplicate original-problem id")
    eligible = [
        item
        for item in originals
        if len(support[item.standard]) >= 30
        and item.answer not in item.statement
        and item.standard != "6.EE.B.7"
    ]
    unique: dict[str, Item] = {}
    numeric = 0
    for item in sorted(eligible, key=lambda x: x.uid):
        gold = normalize_number(item.answer)
        if gold is None:
            continue
        numeric += 1
        stem = " ".join(item.statement.casefold().split())
        previous = unique.setdefault(stem, item)
        if normalize_number(previous.answer) != gold:
            raise ValueError(f"Conflicting gold for {previous.uid}, {item.uid}")
    return list(unique.values()), {
        "raw": len(rows),
        "originals": len(originals),
        "paper_filters": len(eligible),
        "numeric": numeric,
        "deduplicated": len(unique),
    }


def _stratify(items: list[Item]) -> dict[str, list[Item]]:
    """Shuffle within each standard, then interleave standards round-robin per grade."""
    grouped: dict[int, dict[str, list[Item]]] = defaultdict(lambda: defaultdict(list))
    for item in items:
        grouped[item.grade][item.standard].append(item)
    if set(grouped) != set(SMOKE):
        raise ValueError(f"Unexpected grades: {sorted(grouped)}")
    splits: dict[str, list[Item]] = {"smoke": [], "pilot": [], "main": []}
    for grade, groups in sorted(grouped.items()):
        ranked = [
            (index, _rank("standard", key), item)
            for key, group in groups.items()
            for index, item in enumerate(sorted(group, key=lambda x: _rank("sample", x.uid)))
        ]
        ordered = [it for _, _, it in sorted(ranked, key=lambda x: x[:2])]
        start = SMOKE[grade]
        end = start + PILOT[grade]
        if len(ordered) <= end:
            raise ValueError(f"Insufficient grade {grade} items for independent splits")
        splits["smoke"].extend(ordered[:start])
        splits["pilot"].extend(ordered[start:end])
        splits["main"].extend(ordered[end:])
    return splits


def _style(item: Item) -> str:
    if "." in item.answer:
        return "decimal"
    return "fraction" if Fraction(item.answer).denominator != 1 else "integer"


def _display(value: Fraction, style: str) -> str:
    if style == "decimal":
        return format((Decimal(value.numerator) / Decimal(value.denominator)).normalize(), "f")
    return str(value)


def _distractors(item: Item, pool: set[Fraction]) -> list[str]:
    """Combine same-standard values and local numeric perturbations without cross-split data."""
    gold = Fraction(item.answer)
    style = _style(item)
    chosen: list[Fraction] = []
    if style == "decimal":
        step = Fraction(1, 10 ** len(item.answer.rstrip("0").partition(".")[2]))
    else:
        step = Fraction(1, gold.denominator)
    # Prefer peers. Only sparse strata need local perturbations as a fallback.
    offsets = sorted((-10, -4, -2, -1, 1, 2, 4, 10), key=lambda x: _rank(item.uid, str(x)))
    nearby = [gold + step * n for n in offsets]
    peers = sorted(pool - {gold}, key=lambda x: (_rank(item.uid, "peer", str(x)), x))
    for value in [*peers, *nearby]:
        if value == gold or value in chosen or (value <= 0 < gold):
            continue
        if style == "fraction" and value.denominator == 1:
            continue
        chosen.append(value)
        if len(chosen) == 3:
            break
    return [_display(x, style) for x in chosen]


def _pairs(items: list[Item], split: str) -> tuple[list[Pair], list[str]]:
    pool: dict[tuple[str, str], set[Fraction]] = defaultdict(set)
    for item in items:
        pool[item.standard, _style(item)].add(Fraction(item.answer))
    pairs: list[Pair] = []
    dropped: list[str] = []
    for item in items:
        style = _style(item)
        wrong = _distractors(item, pool[item.standard, style])
        if len(wrong) != 3:
            dropped.append(item.uid)
            continue
        # Each block of four has a random permutation of correct option positions.
        block, offset = divmod(len(pairs), 4)
        position = sorted(range(4), key=lambda i: _rank(split, str(block), str(i)))[offset]
        options = sorted(wrong, key=lambda x: _rank(item.uid, "order", x))
        gold = Fraction(item.answer)
        options.insert(position, _display(gold, style))
        values = [normalize_number(x) for x in options]
        if values[position] != str(gold) or len(set(values)) != 4 or None in values:
            raise ValueError(f"Invalid pair: {item.uid}")
        pairs.append(
            Pair(
                question_id=item.uid,
                grade=item.grade,
                standard=item.standard,
                statement=item.statement,
                answer=str(gold),
                options=options,
                correct_option="ABCD"[position],
                split=split,
            )
        )
    return pairs, dropped


def _counts(values: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def prepare(data_dir: Path, source: Path | None = None) -> dict[str, object]:
    """Read the pinned source or fetch on cache miss. Persist deterministic UTF-8 JSON(L)."""
    raw = _source(source or data_dir / "raw/mathcamps.json", allow_download=source is None)
    items, counts = _filter(json.loads(raw))
    records: list[Pair] = []
    summary: dict[str, object] = {}
    for split, group in _stratify(items).items():
        paired, excluded = _pairs(group, split)
        records.extend(paired)
        summary[split] = {
            "count": len(paired),
            "grades": _counts(str(q["grade"]) for q in paired),
            "standards": _counts(q["standard"] for q in paired),
            "correct_options": _counts(q["correct_option"] for q in paired),
            "excluded_no_distractors": excluded,
        }
    output = data_dir / "processed"
    output.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in records).encode()
    manifest: dict[str, object] = {
        "revision": REVISION,
        "source_url": URL,
        "source_sha256": DIGEST,
        "seed": SEED,
        "counts": counts,
        "pairs": len(records),
        "questions_sha256": sha256(payload).hexdigest(),
        "splits": summary,
    }
    (output / "questions.jsonl").write_bytes(payload)
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest
