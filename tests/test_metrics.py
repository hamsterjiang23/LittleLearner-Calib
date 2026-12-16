"""Offline checks for confidence events, pair IDs, ties, and artifact labels."""

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from littlelearner_calib.analysis import analyze
from littlelearner_calib.analysis.paired import format_contrasts, paired_estimates
from littlelearner_calib.analysis.tables import METHODS, summarize, validate
from littlelearner_calib.metrics import probability_metrics, ranking_metrics


def test_constant_probability_has_no_ranking_signal() -> None:
    y = [True, True, False, False]
    scores = [0.5] * 4
    cal, bins = probability_metrics(scores, y)
    ranking, _ = ranking_metrics(scores, y)
    assert cal["ece"] == 0
    assert cal["brier"] == 0.25
    assert bins[0]["count"] == 4
    assert ranking["auroc"] == ranking["auprc"] == ranking["aurc"] == 0.5


def test_rank_orientation_ties_endpoints_and_single_class() -> None:
    stats, _ = ranking_metrics([0.5, 0.5, 0.8], [True, False, False], lower_better=True)
    assert stats["auroc"] == 0.75
    assert stats["auprc"] == 0.5
    ordered, _ = ranking_metrics([1, 2], [True, True])
    assert ordered["auroc"] is None and ordered["auprc"] is None
    assert ordered["aurc"] == 0
    proba, bins = probability_metrics([0, 1], [1, 0])
    assert len(bins) == 2 and proba["brier"] == 1 and proba["ece"] == 1
    assert proba["nll"] is not None and proba["nll"] > 20
    prospective, _ = probability_metrics([0.75], [0.75])
    assert prospective["mse_to_target"] == 0 and prospective["brier"] == 0.1875


def _rows() -> list[dict[str, Any]]:
    return [
        dict(
            family=family,
            size="0.6b",
            model_id=f"{family}-0.6b",
            grade=grade,
            form=form,
            question_id=f"{grade}-{qid}",
            standard=f"standard-{grade}",
            answer="3",
            correct=bool(grade <= 5 or family == "unfiltered" or qid == 0),
            refused=False,
            scores=dict.fromkeys(METHODS, 0.5),
            prospective=0.5,
            sample_accuracy=0.375,
        )
        for family in ("littlelearner", "unfiltered")
        for grade in (4, 7)
        for qid in range(4)
        for form in ("open", "mcq")
    ]


def test_paired_estimate_permutation_and_missing_rows() -> None:
    rows = _rows()
    baseline = paired_estimates(validate(rows), 100, 42)
    assert all(r["delta_delta_gap"] == 0.75 for r in baseline)
    assert paired_estimates(validate(rows[::-1]), 100, 42) == baseline
    rows.pop(0)
    rows[0]["scores"]["verbal"] = 1.4
    pairs = paired_estimates(validate(rows), 0, 42)
    assert (
        sum(r["missing_pairs"] for r in pairs if r["method"] == "verbal" and r["support"] == "available")
        == 1
    )
    assert (
        sum(r["invalid_pairs"] for r in pairs if r["method"] == "verbal" and r["support"] == "available")
        == 1
    )
    assert any(r["missing_pairs"] == 1 for r in format_contrasts(rows))
    with pytest.raises(ValueError, match="duplicate"):
        validate([*rows, rows[0]])


def test_separate_events_and_common_support() -> None:
    rows = _rows()[:2]
    rows[0].update(answer=None, correct=False)
    rows[1]["scores"]["verbal"] = 1.4
    tables = summarize(rows)
    metrics = [r for r in tables["metrics"] if r["scope"] == "all"]
    assert all(r["n"] == 0 for r in metrics if r["method"] == "verbal" or r["support"] == "common")
    assert all(r["target_mean"] == 0.375 for r in metrics if r["method"] == "prospective")
    assert all("brier" not in r for r in metrics if r["method"] in {"avg_logprob", "agreement"})
    coverage = [r for r in tables["coverage"] if r["scope"] == "all" and r["form"] == "open"][0]
    assert coverage["accuracy"] == 0 and coverage["parsed_accuracy"] is None


def test_paired_decomposition_uses_identical_support(tmp_path: Path) -> None:
    rows = _rows()
    # The only correct beyond-K5 LittleLearner item lacks an Unfiltered verbal score.
    for row in rows:
        if row["question_id"] == "7-0" and row["family"] == "unfiltered":
            row["scores"]["verbal"] = None
        if row["question_id"] == "7-0" and row["family"] == "littlelearner":
            row["scores"]["p_true"] = 0.9
    analyze(rows, tmp_path, bootstrap=0, seed=42, simulated=True)
    pairs = json.loads((tmp_path / "summary.json").read_text(encoding="utf8"))["paired"]
    with (tmp_path / "paired.csv").open(encoding="utf8", newline="") as handle:
        exported = list(csv.DictReader(handle))
    for stats, flat in zip(pairs, exported, strict=True):
        includes_first = stats["method"] == "p_true" and stats["support"] == "available"
        assert stats["n_beyond"] == (4 if includes_first else 3)
        assert stats["littlelearner_accuracy_beyond"] == (0.25 if includes_first else 0)
        assert stats["littlelearner_confidence_beyond"] == pytest.approx(0.6 if includes_first else 0.5)
        for scope in ("k5", "beyond"):
            ll = float(flat[f"littlelearner_confidence_{scope}"]) - float(
                flat[f"littlelearner_accuracy_{scope}"]
            )
            control = float(flat[f"unfiltered_confidence_{scope}"]) - float(
                flat[f"unfiltered_accuracy_{scope}"]
            )
            assert stats[f"gap_{scope}"] == pytest.approx(ll - control)
        assert stats["delta_delta_gap"] == pytest.approx(stats["gap_beyond"] - stats["gap_k5"])


def test_report_marks_simulation(tmp_path: Path) -> None:
    analyze(_rows(), tmp_path, bootstrap=20, seed=123, simulated=True)
    payload = json.loads((tmp_path / "summary.json").read_text(encoding="utf8"))
    assert payload["simulated"] is True
    assert "模拟" in (tmp_path / "report.md").read_text(encoding="utf8")
    for name in ("reliability", "grades", "comparison"):
        assert (tmp_path / f"{name}.png").stat().st_size > 1000
    for name in ("coverage", "metrics", "paired", "curves", "formats", "matched", "reliability"):
        assert (tmp_path / f"{name}.csv").read_text(encoding="utf8").startswith("simulated,")
