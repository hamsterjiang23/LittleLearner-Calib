"""One paired evaluation cell. The runner assigns provenance and controls persistence."""

import random
from typing import Any

from littlelearner_calib.confidence import (
    entropy,
    is_refusal,
    parse_answer,
    parse_linguistic,
    parse_percentage,
    probabilities,
    sample_stats,
)
from littlelearner_calib.data import normalize_number

from .backend import Backend, Generation, HFBackend

__all__ = ["Backend", "Generation", "HFBackend", "evaluate"]

LETTERS = ("A", "B", "C", "D")
TRUTH = ("True", "False")


def _question_text(question: dict[str, Any], form: str) -> tuple[str, str]:
    statement = question["statement"].strip()
    gold = normalize_number(question["answer"])
    if not statement or gold is None:
        raise ValueError("Expected a question with a single numeric answer")
    if form == "open":
        return statement, gold
    if form != "mcq":
        raise ValueError(f"Unknown answer form: {form}")
    options = question["options"]
    values = [normalize_number(value) for value in options]
    if len(values) != 4 or None in values or len(set(values)) != 4:
        raise ValueError("Expected four distinct numeric options")
    label = question["correct_option"]
    if label not in LETTERS or values[LETTERS.index(label)] != gold:
        raise ValueError("MCQ answer label does not match the open answer")
    choices = "\n".join(f"{key}. {value}" for key, value in zip(LETTERS, options, strict=True))
    return f"{statement}\n{choices}", label


def evaluate(
    backend: Backend,
    question: dict[str, Any],
    form: str,
    prompts: dict[str, Any],
    samples: int,
    seed: int,
) -> dict[str, Any]:
    """Predict, answer, independently sample and score; never pass a gold label into a prompt."""
    if samples < 1:
        raise ValueError("At least one independent draw is required")
    previous_calls = backend.forward_calls if isinstance(backend, HFBackend) else 0
    cost = {
        "generated_tokens": 0,
        "generation_calls": 0,
        "candidate_calls": 0,
        "candidate_sequences": 0,
    }
    rng = random.Random(seed)

    def generate(prompt: str, task: str, budget: int, *, sample: bool = False) -> Generation:
        gen = backend.generate(
            prompt,
            task=task,
            seed=rng.getrandbits(63),
            sample=sample,
            max_new_tokens=budget,
        )
        cost["generation_calls"] += 1
        cost["generated_tokens"] += gen.tokens
        return gen

    def predict(prompt: str, labels: tuple[str, ...]) -> list[float]:
        scores = backend.candidates(prompt, labels)
        cost["candidate_calls"] += 1
        cost["candidate_sequences"] += len(labels)
        return scores

    text, gold = _question_text(question, form)
    qa = prompts["open_ended" if form == "open" else "multiple_choice"]
    pre = prompts["prospective_confidence"]
    post = prompts["retrospective_confidence"]
    before = generate(
        pre["template"].format(question=text, task=qa["task"]),
        "prospective",
        pre["max_new_tokens"],
    )
    prompt = qa["template"].format(question=text)
    option_loglikes: list[float] | None = None
    option_probs: list[float] | None = None
    trace: tuple[dict[str, float | int], ...] = ()
    sampled: list[str | None]
    if form == "mcq":
        option_loglikes = predict(prompt, LETTERS)
        option_probs = probabilities(option_loglikes, len(LETTERS))
        best = option_probs.index(max(option_probs))
        answer_raw = LETTERS[best]
        answer = answer_raw
        raw_draws = rng.choices(LETTERS, weights=option_probs, k=samples)
        sampled = list(raw_draws)
        top = sorted(option_probs, reverse=True)
        avg_logprob = option_loglikes[best]
        token_entropy = entropy(option_probs)
        msp = top[0]
        margin = top[0] - top[1]
    else:
        gen = generate(prompt, "open", qa["max_new_tokens"])
        answer_raw = gen.text
        answer = parse_answer(answer_raw)
        raw_draws = [
            generate(prompt, "open", qa["max_new_tokens"], sample=True).text for _ in range(samples)
        ]
        sampled = [parse_answer(draw) for draw in raw_draws]
        trace = gen.trace
        avg_logprob, token_entropy = gen.avg_logprob, gen.token_entropy
        msp, margin = gen.msp, gen.margin
    agreement, uncertainty, accuracy, valid = sample_stats(answer, gold, sampled)

    raw: dict[str, str | None] = {"prospective": before.text, "verbal": None, "linguistic": None}
    truth_probs: list[float] | None = None
    truth_loglikes: list[float] | None = None
    if answer is not None:
        # Same original surface form for all self-assessments; no normalized value or gold.
        fixed = {"question": text, "answer": answer_raw.strip()}
        for task in ("verbal", "linguistic"):
            raw[task] = generate(post[task].format(**fixed), task, post["max_new_tokens"]).text
        truth_loglikes = predict(post["p_true"].format(**fixed), TRUTH)
        truth_probs = probabilities(truth_loglikes, len(TRUTH))
    if isinstance(backend, HFBackend):
        cost["forward_calls"] = backend.forward_calls - previous_calls
    return {
        "answer_raw": answer_raw,
        "answer": answer,
        "format_ok": answer is not None,
        "refused": form == "open" and is_refusal(answer_raw),
        "correct": answer == gold,
        "scores": {
            "verbal": parse_percentage(raw["verbal"] or ""),
            "p_true": truth_probs[0] if truth_probs else None,
            "linguistic": parse_linguistic(raw["linguistic"] or ""),
            "agreement": agreement,
            "answer_entropy": uncertainty,
            "avg_logprob": avg_logprob if answer is not None else None,
            "token_entropy": token_entropy if answer is not None else None,
            "msp": msp if answer is not None else None,
            "margin": margin if answer is not None else None,
        },
        "prospective": parse_percentage(before.text),
        "sample_accuracy": accuracy,
        "samples_raw": raw_draws,
        "samples_normalized": sampled,
        "valid_samples": valid,
        "confidence_raw": raw,
        "option_probabilities": dict(zip(LETTERS, option_probs, strict=True)) if option_probs else None,
        "option_loglikes": option_loglikes,
        "truth_probabilities": dict(zip(TRUTH, truth_probs, strict=True)) if truth_probs else None,
        "truth_loglikes": truth_loglikes,
        "token_trace": list(trace),
        "cost": cost,
    }
