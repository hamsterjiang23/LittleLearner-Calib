"""Offline unit tests for Experiment 6A ScienceQA audit pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from littlelearner_calib.audit.science_qa import run_science_audit


def test_science_qa_mock_end_to_end(tmp_path: Path) -> None:
    q_path = tmp_path / "sqa.jsonl"
    rows = [
        {
            "question_id": f"sqa-{i}",
            "grade": 3 if i < 6 else 7,
            "subject": "natural science",
            "standard": f"g{3 if i < 6 else 7}.physics",
            "statement": f"Science question {i}?",
            "choices": ["Alpha", "Beta", "Gamma"],
            "answer_index": i % 3,
            "answer_letter": ("A", "B", "C")[i % 3],
            "answer_text": ("Alpha", "Beta", "Gamma")[i % 3],
        }
        for i in range(12)
    ]
    q_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    cfg = {
        "name": "mock-sqa-base",
        "protocol": "base",
        "sizes": ["0.6b"],
        "families": ["littlelearner", "unfiltered"],
        "questions": str(q_path),
        "bootstrap": 40,
        "output": str(tmp_path),
    }
    cfg_path = tmp_path / "sqa.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = run_science_audit(cfg_path, simulated=True, save_hidden_states=True)
    assert (out / "report/report.md").is_file()
    summary = json.loads((out / "report/summary.json").read_text(encoding="utf-8"))
    assert len(summary["summary"]) == 6  # 2 families x 3 scopes
    assert len(summary["paired"]) == 1
    assert (out / "science_hs_0.6b_littlelearner.npz").is_file()

    # Option-rotation control keeps gold text aligned while shifting letter positions
    cfg_rot = {**cfg, "name": "mock-sqa-base-rot1", "option_rotation": 1}
    cfg_rot_p = tmp_path / "sqa_rot1.yaml"
    cfg_rot_p.write_text(yaml.safe_dump(cfg_rot), encoding="utf-8")
    out_rot = run_science_audit(cfg_rot_p, simulated=True, save_hidden_states=False)
    mcq_orig = [
        json.loads(ln) for ln in (out / "science_mcq.jsonl").read_text().splitlines() if ln.strip()
    ]
    mcq_rot = [
        json.loads(ln) for ln in (out_rot / "science_mcq.jsonl").read_text().splitlines() if ln.strip()
    ]
    assert len(mcq_orig) == len(mcq_rot)
    for a, b in zip(mcq_orig, mcq_rot, strict=True):
        assert a["gold_text"] == b["gold_text"]
        assert a["gold_letter"] != b["gold_letter"]


def test_neutral_and_abstention_prompts_use_real_option_lines() -> None:
    from scripts.run_neutral_sqa import science_user

    q = {"statement": "Select one.", "choices": ["Earth", "Moon"]}
    for abstain in (True, False):
        text = science_user(q, abstain=abstain)
        assert "A. Earth\nB. Moon" in text
        assert r"\n" not in text


def test_neutral_sqa_split_is_balanced_and_unique() -> None:
    from collections import Counter

    from scripts.run_neutral_sqa import _select_stratified_sqa_120

    rows = [{"grade": g, "question_id": f"{g}-{i}"} for g in range(2, 9) for i in range(25)]
    chosen = _select_stratified_sqa_120(rows)
    assert Counter(r["grade"] for r in chosen) == {2: 15, 3: 15, 4: 15, 5: 15, 6: 20, 7: 20, 8: 20}
