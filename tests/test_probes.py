"""Offline unit tests for frozen-backbone linear probes (Experiment 6C)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from littlelearner_calib.audit.probes import run_probe_suite


def test_probe_suite_recovers_separable_signal_without_topic_leakage(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 40
    dim = 24
    # Direction u encodes true correctness across ALL grades (generalizes K-5 -> beyond!)
    u = rng.normal(size=dim)
    u /= np.linalg.norm(u)

    gen_rows = []
    pre_vecs = []
    ret_vecs = []
    vg_vecs = []
    vn_vecs = []
    qids = []
    for i in range(n):
        grade = 3 + (i % 3) if i < 24 else 6 + (i % 3)
        std = f"{grade}.STD.{i % 4}" if grade < 8 else "8.EE.C.7"
        qid = f"q-{i}"
        qids.append(qid)
        correct = (i % 2) == 0
        sign = 1.0 if correct else -1.0
        pre_vecs.append(rng.normal(scale=0.5, size=dim) + 1.5 * sign * u)
        ret_vecs.append(rng.normal(scale=0.5, size=dim) + 2.0 * sign * u)
        vg_vecs.append(rng.normal(scale=0.5, size=dim) + 1.8 * u)
        vn_vecs.append(rng.normal(scale=0.5, size=dim) - 1.8 * u)
        gen_rows.append(
            {
                "size": "0.6b",
                "family": "littlelearner",
                "question_id": qid,
                "grade": grade,
                "standard": std,
                "correct": correct,
                "format_ok": True,
                "tokens": 20,
                "ans_tokens": 2,
                "answer_raw": "Answer: 10",
                "scores": {"agreement": 1.0},
            }
        )

    (tmp_path / "generations.jsonl").write_text(
        "\n".join(json.dumps(r) for r in gen_rows) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        tmp_path / "hidden_states_0.6b_littlelearner.npz",
        question_ids=np.asarray(qids, dtype=object),
        pre_L10=np.asarray(pre_vecs, dtype=np.float16),
        ret_L10=np.asarray(ret_vecs, dtype=np.float16),
    )
    np.savez_compressed(
        tmp_path / "hidden_states_verify_0.6b_littlelearner.npz",
        question_ids=np.asarray(qids, dtype=object),
        vgold_L10=np.asarray(vg_vecs, dtype=np.float16),
        vneg_L10=np.asarray(vn_vecs, dtype=np.float16),
    )

    res = run_probe_suite(tmp_path, reg=10.0, seed=42)
    by_task = {r["probe_task"]: r for r in res}
    assert by_task["pre_generation_competence"]["group_cv_auroc"] > 0.90
    assert by_task["post_generation_correctness"]["k5_to_beyond_transfer_auroc"] > 0.90
    assert by_task["post_generation_correctness"]["within_S1_auroc"] > 0.90
    assert by_task["verification_gold_vs_neg"]["k5_to_beyond_win_rate"] > 0.90
    assert by_task["verification_gold_vs_neg"]["k5_to_beyond_wrong_gen_win_rate"] > 0.90
