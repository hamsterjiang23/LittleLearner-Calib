"""Deterministically build the pre-registered Stage 4 stratified Main-512 split (zero model inspection)."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from littlelearner_calib.audit.parsing import is_equation_standard
from littlelearner_calib.study import ROOT, Record


def _det_key(qid: str, salt: str = "main512-v1") -> bytes:
    return sha256(f"{salt}\0{qid}".encode()).digest()


def _round_robin_sample(rows: list[Record], target: int) -> list[Record]:
    by_std: dict[str, list[Record]] = defaultdict(list)
    for r in rows:
        by_std[str(r["standard"])].append(r)
    for std in by_std:
        by_std[std].sort(key=lambda r: _det_key(str(r["question_id"])))
    std_names = sorted(by_std)
    picked: list[Record] = []
    idx = 0
    while len(picked) < target:
        progressed = False
        for std in std_names:
            if len(picked) >= target:
                break
            bucket = by_std[std]
            if idx < len(bucket):
                picked.append(bucket[idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return picked


def build_main512(
    src_path: Path = ROOT / "data/processed/questions.jsonl",
    out_path: Path = ROOT / "data/processed/questions_main512.jsonl",
    manifest_path: Path = ROOT / "data/processed/main512_manifest.json",
) -> dict[str, object]:
    """Build exact 512-item stratified Main split: 256 K-5 + 204 Grades 6-7 + all 52 Grade 8."""
    all_rows = [
        json.loads(line) for line in src_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    main_rows = [r for r in all_rows if r.get("split") == "main"]
    k5_rows = [r for r in main_rows if int(r["grade"]) <= 5]
    eq8_rows = [
        r for r in main_rows if int(r["grade"]) >= 6 and is_equation_standard(str(r["standard"]))
    ]
    n67_rows = [
        r for r in main_rows if int(r["grade"]) >= 6 and not is_equation_standard(str(r["standard"]))
    ]

    sel_k5 = _round_robin_sample(k5_rows, 256)
    sel_eq8 = sorted(eq8_rows, key=lambda r: _det_key(str(r["question_id"])))
    sel_n67 = _round_robin_sample(n67_rows, 256 - len(sel_eq8))
    selected = sorted(
        sel_k5 + sel_n67 + sel_eq8,
        key=lambda r: (int(r["grade"]), str(r["standard"]), str(r["question_id"])),
    )

    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected).encode("utf-8")
    out_path.write_bytes(payload)
    manifest: dict[str, object] = {
        "name": "mathcamps-main512-v1",
        "source_sha256": sha256(src_path.read_bytes()).hexdigest(),
        "salt": "main512-v1",
        "total": len(selected),
        "k5_count": len(sel_k5),
        "near67_count": len(sel_n67),
        "eq8_count": len(sel_eq8),
        "grades": dict(sorted(Counter(str(r["grade"]) for r in selected).items())),
        "n_standards": len({str(r["standard"]) for r in selected}),
        "questions_sha256": sha256(payload).hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    info = build_main512()
    print(json.dumps(info, indent=2))
