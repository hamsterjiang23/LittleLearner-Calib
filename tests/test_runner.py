"""Integration checks use fixtures, never model weights or network access."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from littlelearner_calib.data import normalize_number
from littlelearner_calib.runner import local_snapshot, read_results, report, run
from littlelearner_calib.study import ROOT, Study, load_study, rotate


def study_at(tmp_path: Path) -> Study:
    data = tmp_path / "q.jsonl"
    rows = [
        dict(
            question_id=str(i),
            grade=g,
            statement=f"What is {i} + 1?",
            standard=f"{g}.test",
            answer=str(i + 1),
            options=[str(i + j) for j in range(4)],
            correct_option="B",
            split="smoke",
        )
        for i, g in enumerate([4, 5, 7, 8])
    ]
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    config = yaml.safe_load((ROOT / "configs/smoke.yaml").read_text(encoding="utf-8"))
    config.update(questions=str(data), output=str(tmp_path), bootstrap=20)
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return load_study(path, simulated=True)


def test_resume_truncated_and_duplicates(tmp_path: Path) -> None:
    s = study_at(tmp_path)
    assert run(s) == 16
    rows = read_results(s)
    assert {r["simulated"] for r in rows} == {True}
    assert all(len(r["samples_raw"]) == s.config["samples"] for r in rows)
    assert run(s) == 0
    results = s.output / "predictions.jsonl"
    lines = results.read_bytes().splitlines(keepends=True)
    results.write_bytes(b"".join(lines[:-1]) + b'{"unfinished":')
    with pytest.raises(ValueError, match="Incomplete"):
        report(s)
    assert run(s) == 1
    assert next(s.output.glob("partial-*.bin")).read_bytes() == b'{"unfinished":'
    assert read_results(s)[-1]["scores"] == rows[-1]["scores"]
    results.write_bytes(b"".join(lines + [lines[0]]))
    with pytest.raises(ValueError, match="Duplicate"):
        run(s)


def test_complete_only_and_no_simulation_leak(tmp_path: Path) -> None:
    s = study_at(tmp_path)
    with pytest.raises(ValueError, match="Incomplete"):
        report(s)
    run(s)
    wrong = replace(s, simulated=False)
    with pytest.raises(ValueError, match="mismatch"):
        read_results(wrong)
    report(s)
    out = s.output / "report"
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["input_rows"] == 16 and summary["simulated"]
    assert (out / "report.md").read_text(encoding="utf-8").startswith("# 模拟")
    assert all(
        (out / f"{name}.png").read_bytes().startswith(b"\x89PNG")
        for name in ("grades", "reliability", "comparison")
    )
    assert json.loads((out / "cost.json").read_text(encoding="utf-8"))["simulated"]


def test_all_option_permutations_keep_gold(tmp_path: Path) -> None:
    s = study_at(tmp_path)
    q = s.questions[0]
    positions = set()
    for rotation in range(4):
        rotated = rotate(q, rotation)
        positions.add(rotated["correct_option"])
        val = rotated["options"]["ABCD".index(rotated["correct_option"])]
        assert normalize_number(val) == q["answer"]
    assert positions == set("ABCD")


def test_configuration_scopes_runs(tmp_path: Path) -> None:
    s = study_at(tmp_path)
    path = tmp_path / "spec.yaml"
    assert load_study(path, simulated=False).output != s.output
    changed = {**s.config, "samples": s.config["samples"] + 1}
    path.write_text(yaml.safe_dump(changed), encoding="utf-8")
    assert load_study(path, simulated=True).output != s.output
    path.write_text(yaml.safe_dump({**changed, "samples": 0}), encoding="utf-8")
    with pytest.raises(ValueError, match="positive"):
        load_study(path, simulated=True)


def test_local_files_are_fingerprinted(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="weights"):
        local_snapshot(tmp_path)
    fixture = tmp_path / "model.safetensors"
    fixture.write_bytes(b"test double")
    files = local_snapshot(tmp_path)
    fixture.write_bytes(b"modified double")
    assert local_snapshot(tmp_path) != files
