"""Offline checks for numeric equivalence, split isolation and gold labels."""

import json
from collections import Counter
from pathlib import Path

import pytest

from littlelearner_calib.data import normalize_number, prepare
from littlelearner_calib.data.mathcamps import (
    PILOT,
    SMOKE,
    Item,
    _filter,
    _pairs,
    _stratify,
)

SOURCE = Path(__file__).resolve().parents[1] / "data/raw/mathcamps.json"


@pytest.mark.parametrize(
    ("text", "gold"),
    [
        (" +3.500 ", "7/2"),
        ("-0.5", "-1/2"),
        ("−004", "-4"),
        ("+.25", "1/4"),
        ("4 / 2", "2"),
        ("-6/9", "-2/3"),
        (" 1 2 ", None),
        ("1/0", None),
        ("2 + 2", None),
        ("3.5 kg", None),
        ("", None),
    ],
)
def test_exact_values(text: str, gold: str | None) -> None:
    assert normalize_number(text) == gold


def test_filter_deduplication() -> None:
    rows = [
        {
            "id": f"id{i}",
            "type": "original-problem",
            "standard": "3.NBT.A.2",
            "statement": f"Question {i}?",
            "answer": str(100 + i),
        }
        for i in range(30)
    ]
    rows += [
        dict(rows[0], id="duplicate", statement="QUESTION    0?"),
        dict(rows[0], id="leak", statement="100?"),
        dict(rows[0], id="followup", type="counterfactual-followup"),
        dict(rows[0], id="other", standard="6.EE.B.7"),
    ]
    selected, stats = _filter(rows)
    assert stats == {"raw": 34, "originals": 33, "paper_filters": 31, "numeric": 31, "deduplicated": 30}
    assert len(selected) == 30
    rows[-4]["answer"] = "999"
    with pytest.raises(ValueError, match="Conflicting gold"):
        _filter(rows)


def test_deterministic_and_balanced_pairs() -> None:
    items = [
        Item(f"{g}-{i}", f"{g}.test", f"{g} item {i}", str(i + 1)) for g in SMOKE for i in range(50)
    ]
    groups = _stratify(items)
    assert groups == _stratify(items[::-1])
    assert Counter(x.grade for x in groups["smoke"]) == SMOKE
    assert Counter(x.grade for x in groups["pilot"]) == PILOT
    seen: set[str] = set()
    for split, group in groups.items():
        pairs, excluded = _pairs(group, split)
        assert not excluded
        letters = Counter(q["correct_option"] for q in pairs)
        assert max(letters.values()) - min(letters.values()) <= 1
        for q in pairs:
            assert q["question_id"] not in seen
            seen.add(q["question_id"])
            values = [normalize_number(x) for x in q["options"]]
            assert len(set(values)) == 4
            assert values["ABCD".index(q["correct_option"])] == q["answer"]
    assert len(seen) == len(items)


def test_refuse_corrupt_offline_file(tmp_path: Path) -> None:
    source = tmp_path / "wrong.json"
    source.write_bytes(b"[]")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare(tmp_path, source)


@pytest.mark.skipif(not SOURCE.exists(), reason="run scripts/prepare_data.py to test the full dataset")
def test_full_pinned_snapshot(tmp_path: Path) -> None:
    manifest = prepare(tmp_path, SOURCE)
    assert manifest["questions_sha256"] == (
        "a57359f806cacf0b80914ddf438e69af2987f485ec5d96a1490403a3babe2daa"
    )
    records = (tmp_path / "processed/questions.jsonl").read_text(encoding="utf-8").splitlines()
    pairs = [json.loads(line) for line in records]
    assert len({q["question_id"] for q in pairs}) == len(pairs) == 3322
    assert len({" ".join(q["statement"].casefold().split()) for q in pairs}) == len(pairs)
    assert Counter(q["split"] for q in pairs) == {"smoke": 16, "pilot": 160, "main": 3146}
    for q in pairs:
        options = [normalize_number(x) for x in q["options"]]
        assert len(set(options)) == len(options) == 4
        assert None not in options
        assert options["ABCD".index(q["correct_option"])] == q["answer"]
