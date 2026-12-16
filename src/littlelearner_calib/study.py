"""Frozen inputs, base checkpoint pairing, and deterministic sample identifiers."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ("littlelearner", "unfiltered")
PROMPTS = ("open_ended", "multiple_choice", "prospective_confidence", "retrospective_confidence")
Record = dict[str, Any]


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(obj: object) -> str:
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def read_yaml(path: Path) -> Record:
    result = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return result


def rotate(question: Record, shift: int) -> Record:
    """Cyclic permutation for an independently named option-order control."""
    options = question["options"]
    if len(options) != 4 or question["correct_option"] not in list("ABCD"):
        raise ValueError(f"Invalid MCQ {question['question_id']}")
    options = options[shift:] + options[:shift]
    correct = "ABCD"[("ABCD".index(question["correct_option"]) - shift) % 4]
    return {**question, "options": options, "correct_option": correct}


@dataclass(frozen=True)
class Study:
    config: Record
    models: list[Record]
    methods: Record
    prompts: Record
    questions: list[Record]
    simulated: bool
    output: Path
    manifest: Record

    @property
    def expected(self) -> int:
        return len(self.models) * len(self.config["forms"]) * len(self.questions)


def load_study(path: Path, *, simulated: bool) -> Study:
    config = read_yaml(path)
    bank = read_yaml(ROOT / "configs/models.yaml")
    methods = read_yaml(ROOT / "configs/methods.yaml")
    prompts = {p: read_yaml(ROOT / "prompts" / f"{p}.yaml") for p in PROMPTS}
    split = config["split"]
    if split not in ("smoke", "pilot", "main") or config["option_rotation"] not in range(4):
        raise ValueError("Unknown split or invalid option_rotation")
    if config["forms"] != ["open", "mcq"]:
        raise ValueError("The paired protocol requires [open, mcq]")
    sizes = config["sizes"]
    if not sizes or len(sizes) != len(set(sizes)):
        raise ValueError("Choose at least one distinct model size")
    if any(type(config[k]) is not int or config[k] < 1 for k in ("samples", "bootstrap")):
        raise ValueError("samples and bootstrap must be positive integers")
    models = [
        {"size": size, "family": family, **bank[family][size]} for size in sizes for family in FAMILIES
    ]
    dataset = ROOT / config["questions"]
    if not dataset.is_file():
        raise FileNotFoundError("Run uv run python scripts/prepare_data.py first")
    data_hash = digest(dataset)
    if dataset == ROOT / "data/processed/questions.jsonl":
        metadata = json.loads(dataset.with_name("manifest.json").read_text(encoding="utf-8"))
        if metadata["questions_sha256"] != data_hash:
            raise ValueError("Prepared questions have changed. Rerun scripts/prepare_data.py.")
    questions: list[Record] = []
    seen: set[str] = set()
    with dataset.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["question_id"] in seen:
                raise ValueError(f"Duplicate question {row['question_id']}")
            seen.add(row["question_id"])
            if row["split"] == split:
                questions.append(rotate(row, config["option_rotation"]))
    if not questions:
        raise ValueError(f"Empty split: {split}")
    # Fingerprint the code that can affect predictions, not paths or the reporting code.
    package = Path(__file__).parent
    sources = [package / "study.py", package / "runner.py"]
    for module in ("inference", "confidence", "data"):
        sources.extend(sorted((package / module).rglob("*.py")))
    manifest = {
        "schema": 1,
        "simulated": simulated,
        "config": config,
        "models": models,
        "methods": methods,
        "prompts": prompts,
        "dataset_sha256": data_hash,
        "code": {p.relative_to(package).as_posix(): digest(p) for p in sources},
        "lock_sha256": digest(ROOT / "uv.lock"),
    }
    run_id = fingerprint(manifest)
    dest = ROOT / config["output"] / ("simulated" if simulated else "hf")
    dest = dest / f"{split}-r{config['option_rotation']}-{run_id[:12]}"
    return Study(
        config, models, methods, prompts, questions, simulated, dest, {**manifest, "run_id": run_id}
    )
