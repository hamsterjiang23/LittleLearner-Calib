import math
from pathlib import Path

import pytest
import yaml

from littlelearner_calib.confidence import parse_answer, parse_linguistic, parse_percentage
from littlelearner_calib.inference import Generation, evaluate

PROMPTS = {
    path.stem: yaml.safe_load(path.read_text(encoding="utf-8"))
    for path in (Path(__file__).parents[1] / "prompts").glob("*.yaml")
}
Q = {
    "statement": "What is half of 77?",
    "answer": "77/2",
    "options": ["40", "34", "38.5", "38.25"],
    "correct_option": "C",
}


class RecordingBackend:
    def __init__(self, fixed: str = "38.50") -> None:
        self.fixed = fixed
        self.draws = iter(["77/2", "38.5", "banana", "33"])
        self.log: list[tuple[str, str, int]] = []

    def generate(
        self, prompt: str, *, task: str, sample: bool, seed: int, max_new_tokens: int
    ) -> Generation:
        self.log.append((task, prompt, seed))
        if sample:
            assert task == "open"
            return Generation(next(self.draws), 1)
        output = {"open": self.fixed, "prospective": "60%", "verbal": "94%", "linguistic": "High."}
        return Generation(output[task], 3, -0.3, 1.4, 0.7, 0.4)

    def candidates(self, prompt: str, labels: tuple[str, ...]) -> list[float]:
        self.log.append((labels[0], prompt, -1))
        if labels == ("True", "False"):
            return [math.log(0.3), math.log(0.1)]
        assert labels == tuple("ABCD")
        return [math.log(x) for x in (0.01, 0.03, 0.05, 0.01)]


def test_open_fixed_answer_used_verbatim_and_independent_forecast() -> None:
    model = RecordingBackend()
    row = evaluate(model, Q, "open", PROMPTS, 4, 42)
    assert row["correct"] and row["answer"] == "77/2"
    assert row["sample_accuracy"] == 0.5 and row["valid_samples"] == 3
    assert row["prospective"] == 0.6
    assert row["scores"] == pytest.approx(
        {
            "verbal": 0.94,
            "linguistic": 3,
            "p_true": 0.75,
            "agreement": 0.5,
            "answer_entropy": math.log(3) - 2 * math.log(2) / 3,
            "avg_logprob": -0.3,
            "token_entropy": 1.4,
            "msp": 0.7,
            "margin": 0.4,
        }
    )
    assert model.log[0][0] == "prospective"
    assert len(set(seed for _, _, seed in model.log if seed != -1)) == 8
    for task, prompt, _ in model.log:
        assert "77/2" not in prompt and "94%" not in prompt and "60%" not in prompt
        assert ("Proposed answer: 38.50" in prompt) == (task in ("verbal", "linguistic", "True"))


def test_mcq_full_candidate_normalization_and_repeatability() -> None:
    row = evaluate(RecordingBackend(), Q, "mcq", PROMPTS, 100, 42)
    assert row == evaluate(RecordingBackend(), Q, "mcq", PROMPTS, 100, 42)
    assert row["correct"] and row["answer"] == "C"
    assert row["option_probabilities"] == pytest.approx(dict(A=0.1, B=0.3, C=0.5, D=0.1))
    assert row["scores"]["msp"] == pytest.approx(0.5)
    assert row["scores"]["margin"] == pytest.approx(0.2)
    assert row["scores"]["avg_logprob"] == pytest.approx(math.log(0.05))
    assert row["cost"]["candidate_calls"] == 2 and row["cost"]["generation_calls"] == 3
    assert row["scores"]["agreement"] == row["samples_raw"].count("C") / 100


def test_refusal_cannot_be_misread_as_low_confidence() -> None:
    model = RecordingBackend("I don't know")
    row = evaluate(model, Q, "open", PROMPTS, 4, 42)
    assert row["refused"] and not row["correct"] and not row["format_ok"]
    assert row["prospective"] == 0.6 and row["answer"] is None
    assert row["scores"]["verbal"] is row["scores"]["agreement"] is None
    assert row["cost"]["candidate_calls"] == 0


def test_reject_bad_inputs_and_multiple_numbers() -> None:
    for text in ("140%", "0.5", "0% or 90%", "NaN", "100.1%", "-1%"):
        assert parse_percentage(text) is None
    assert parse_percentage(" 0%") == 0 and parse_percentage("100%") == 1
    assert parse_linguistic("very HIGH") == 4 and parse_linguistic("quite") is None
    assert parse_answer("17 + 2 = 19") is None and parse_answer("Final answer: 22/2.") == "11"
    with pytest.raises(ValueError, match="distinct"):
        evaluate(RecordingBackend(), {**Q, "options": ["1", "1.0", "38.5", "2"]}, "mcq", PROMPTS, 1, 1)
    with pytest.raises(ValueError, match="label"):
        evaluate(RecordingBackend(), {**Q, "correct_option": "D"}, "mcq", PROMPTS, 1, 1)
    with pytest.raises(ValueError, match="one independent"):
        evaluate(RecordingBackend(), Q, "open", PROMPTS, 0, 1)
