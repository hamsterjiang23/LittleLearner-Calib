"""Append-only inference, deterministic offline fixture, and restart checks."""

import gc
import json
import math
import random
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from littlelearner_calib.inference import Backend, Generation, HFBackend, evaluate
from littlelearner_calib.study import Record, Study, digest, fingerprint

Key = tuple[str, str, str]


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def write_json(path: Path, obj: object) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


class FixtureBackend:
    """Known labels are deliberately used for synthetic tests only. Never an estimator."""

    def __init__(self, question: Record, seed: int) -> None:
        self.question = question
        self.seed = seed
        self.index = seed % 4
        self.strength = 0.5 + (seed % 5) / 10

    def generate(
        self, prompt: str, *, task: str, sample: bool, seed: int, max_new_tokens: int
    ) -> Generation:
        if task == "open":
            idx = self.index
            if sample and random.Random(seed).random() > self.strength:
                idx = (idx + 1) % 4
            text = self.question["options"][idx]
            if self.seed % 17 == 0 and not sample:
                text = "I don't know"
        elif task in ("prospective", "verbal"):
            strength = (self.seed % 11) * 10 if task == "prospective" else round(100 * self.strength)
            text = "140%" if self.seed % 19 == 0 else f"{strength}%"
        elif task == "linguistic":
            text = ("very low", "low", "medium", "high", "very high")[self.seed % 5]
        else:
            raise ValueError(task)
        return Generation(
            text, 2, math.log(self.strength), 1 - self.strength, self.strength, 2 * self.strength - 1
        )

    def candidates(self, prompt: str, labels: tuple[str, ...]) -> list[float]:
        target = self.index if len(labels) == 4 else self.seed % 2
        return [
            math.log(self.strength if i == target else (1 - self.strength) / (len(labels) - 1))
            for i in range(len(labels))
        ]


def key_of(row: Record) -> Key:
    return row["model_id"], row["question_id"], row["form"]


def read_results(study: Study, *, recover: bool = False) -> list[Record]:
    """Only an interrupted, unterminated last line may be repaired. Preserve its bytes."""
    path = study.output / "predictions.jsonl"
    if not path.exists():
        return []
    seen: set[Key] = set()
    rows: list[Record] = []
    models = {m["id"]: m for m in study.models}
    questions = {q["question_id"]: q for q in study.questions}
    with path.open("rb+" if recover else "rb") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                if not recover:
                    raise ValueError("Incomplete last row. Resume run_eval first.")
                backup = study.output / f"partial-{time.time_ns()}.bin"
                backup.write_bytes(line)
                f.truncate(offset)
                print(f"Preserved unfinished last record in {backup}")
                break
            row = json.loads(line)
            key = key_of(row)
            if key in seen:
                raise ValueError(f"Duplicate row: {key}")
            if (
                key[0] not in models
                or key[1] not in questions
                or key[2] not in study.config["forms"]
                or row["simulated"] != study.simulated
                or row["run_id"] != study.manifest["run_id"]
                or row["family"] != models[key[0]]["family"]
                or row["size"] != models[key[0]]["size"]
                or row["revision"] != models[key[0]]["revision"]
                or row["standard"] != questions[key[1]]["standard"]
                or row["grade"] != questions[key[1]]["grade"]
                or set(row["scores"]) != set(study.methods)
            ):
                raise ValueError(f"Result/config mismatch: {key}")
            seen.add(key)
            rows.append(row)
    return rows


def pending(study: Study, model: Record, done: set[Key]) -> Iterator[tuple[Record, str, int]]:
    for q in study.questions:
        for form in study.config["forms"]:
            key = model["id"], q["question_id"], form
            if key not in done:
                # Keep the same seed schedule across the paired model families.
                seed = int(fingerprint([study.config["seed"], q["question_id"], form])[:8], 16)
                yield q, form, seed


def local_snapshot(folder: Path) -> dict[str, str]:
    """Track actual local files. A user-supplied directory is not verified by HF revision."""
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    files = sorted(p for p in folder.iterdir() if p.suffix in {".json", ".safetensors", ".bin"})
    if not any(p.suffix in {".safetensors", ".bin"} for p in files):
        raise FileNotFoundError(f"No model weights in {folder}")
    return {p.name: digest(p) for p in files}


def run(
    study: Study, *, device: str = "cuda", local_files_only: bool = False, models_dir: Path | None = None
) -> int:
    if study.simulated and models_dir is not None:
        raise ValueError("Fixture mode does not load weights")
    study.output.mkdir(parents=True, exist_ok=True)
    manifest_path = study.output / "manifest.json"
    sources = {
        m["id"]: str((models_dir / Path(m["id"]).name).resolve()) if models_dir else m["id"]
        for m in study.models
    }
    run_meta = {
        **study.manifest,
        "sources": sources,
        "local_file_sha256": {k: local_snapshot(Path(v)) for k, v in sources.items()}
        if models_dir
        else {},
        "device": "fixture" if study.simulated else device,
    }
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != run_meta:
            raise ValueError("Run manifest mismatch. Use a separate output directory.")
    else:
        write_json(manifest_path, run_meta)
    done = {key_of(row) for row in read_results(study, recover=True)}
    previous = len(done)
    print(
        f"{study.output} | simulated={study.simulated} | resume={previous}/{study.expected}", flush=True
    )
    for model in study.models:
        todo = list(pending(study, model, done))
        if not todo:
            continue
        print(f"Loading {'fixture for ' if study.simulated else ''}{model['id']}", flush=True)
        source = sources[model["id"]]
        backend: Backend | None = None
        if not study.simulated:
            backend = HFBackend(source, model["revision"], device, local_files_only or bool(models_dir))
        with (study.output / "predictions.jsonl").open("a", encoding="utf-8", newline="\n") as output:
            for question, form, seed in todo:
                if study.simulated:
                    backend = FixtureBackend(question, int(fingerprint([model["id"], seed])[:8], 16))
                assert backend is not None
                start = time.perf_counter()
                result = evaluate(backend, question, form, study.prompts, study.config["samples"], seed)
                if set(result["scores"]) != set(study.methods):
                    raise ValueError("Unexpected method names. See configs/methods.yaml")
                row = {
                    **result,
                    "elapsed_seconds": time.perf_counter() - start,
                    **{k: question[k] for k in ("question_id", "grade", "standard", "split")},
                    "form": form,
                    "seed": seed,
                    "sample_count": study.config["samples"],
                    "simulated": study.simulated,
                    "run_id": study.manifest["run_id"],
                    "model_id": model["id"],
                    "revision": model["revision"],
                    "family": model["family"],
                    "size": model["size"],
                    "timestamp": now(),
                }
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                output.flush()
                done.add(key_of(row))
                if len(done) % 50 == 0 or len(done) == study.expected:
                    print(f"{len(done)}/{study.expected}", flush=True)
        del backend
        gc.collect()
    return len(done) - previous


def report(study: Study) -> None:
    from littlelearner_calib.analysis import analyze

    rows = read_results(study)
    if len(rows) != study.expected:
        raise ValueError(f"Incomplete predictions: {len(rows)}/{study.expected}. Resume run_eval first.")
    folder = study.output / "report"
    folder.mkdir(exist_ok=True)
    analyze(
        rows,
        folder,
        bootstrap=study.config["bootstrap"],
        seed=study.config["seed"],
        simulated=study.simulated,
    )
    cost: dict[str, dict[str, Any]] = {}
    for row in rows:
        name = f"{row['model_id']}/{row['form']}"
        group = cost.setdefault(name, {"records": 0, "elapsed_seconds": 0.0})
        group["records"] += 1
        group["elapsed_seconds"] += row["elapsed_seconds"]
        for k, value in row["cost"].items():
            group[k] = group.get(k, 0) + value
    write_json(folder / "cost.json", {"simulated": study.simulated, "per_model_form": cost})
    print(folder / "report.md")
