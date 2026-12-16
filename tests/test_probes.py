"""Offline unit tests for frozen-backbone linear probes (Experiment 6C)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from littlelearner_calib.audit.probes import (
    run_cross_checkpoint_probe_transfer,
    run_probe_suite,
    run_science_probe_suite,
)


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
    assert by_task["pre_generation_competence"]["resid_cv_auroc"] > 0.85
    assert by_task["post_generation_correctness"]["k5_to_beyond_transfer_auroc"] > 0.90
    assert by_task["post_generation_correctness"]["resid_k5_to_beyond_transfer_auroc"] > 0.85
    assert by_task["post_generation_correctness"]["within_S1_auroc"] > 0.90
    assert by_task["post_generation_correctness"]["resid_within_S1_auroc"] > 0.85
    assert by_task["verification_gold_vs_neg"]["k5_to_beyond_win_rate"] > 0.90
    assert by_task["verification_gold_vs_neg"]["k5_to_beyond_wrong_gen_win_rate"] > 0.90


def test_residualization_removes_pure_length_confound(tmp_path: Path) -> None:
    """If hidden states ONLY encode length (a pure confound), residualized AUROC drops to ~chance."""
    rng = np.random.default_rng(11)
    n = 48
    dim = 16
    u = rng.normal(size=dim)
    u /= np.linalg.norm(u)
    gen_rows = []
    vecs = []
    qids = []
    for i in range(n):
        correct = (i % 2) == 0
        toks = 120 if correct else 20  # Pure confound: length perfectly predicts correctness
        grade = 3 if i < 24 else 7
        qid = f"q-{i}"
        qids.append(qid)
        vecs.append(rng.normal(scale=0.3, size=dim) + (toks / 30.0) * u)
        gen_rows.append(
            {
                "size": "0.6b",
                "family": "littlelearner",
                "question_id": qid,
                "grade": grade,
                "standard": f"{grade}.STD.{i % 4}",
                "correct": correct,
                "format_ok": True,
                "tokens": toks,
                "ans_tokens": 2,
                "answer_raw": "x" * toks,
                "scores": {"agreement": 1.0},
            }
        )
    (tmp_path / "generations.jsonl").write_text(
        "\n".join(json.dumps(r) for r in gen_rows) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        tmp_path / "hidden_states_0.6b_littlelearner.npz",
        question_ids=np.asarray(qids, dtype=object),
        ret_L10=np.asarray(vecs, dtype=np.float32),
    )
    res = run_probe_suite(tmp_path, reg=10.0, seed=42)
    row = res[0]
    assert row["group_cv_auroc"] > 0.95
    assert row["resid_cv_auroc"] < 0.70


def test_science_probe_suite_handles_fp16_outlier_and_residualization(tmp_path: Path) -> None:
    rng = np.random.default_rng(13)
    n = 40
    dim = 16
    u = rng.normal(size=dim)
    u /= np.linalg.norm(u)
    rows = []
    vecs = []
    qids = []
    for i in range(n):
        grade = 3 if i < 20 else 7
        correct = (i % 2) == 0
        qid = f"sqa-{i}"
        qids.append(qid)
        v = rng.normal(scale=0.5, size=dim) + (1.5 if correct else -1.5) * u
        vecs.append(v)
        rows.append(
            {
                "size": "5b",
                "family": "littlelearner",
                "question_id": qid,
                "grade": grade,
                "standard": f"g{grade}.topic{i % 4}",
                "n_choices": 3,
                "gold_text": "answer",
                "correct": correct,
            }
        )
    mat = np.asarray(vecs, dtype=np.float32)
    mat[0, 0] = np.inf  # Simulate legacy 5B Layer-33 fp16 overflow channel
    (tmp_path / "science_mcq.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        tmp_path / "science_hs_5b_littlelearner.npz",
        question_ids=np.asarray(qids, dtype=object),
        pre_L33=mat,
    )
    res = run_science_probe_suite(tmp_path, reg=10.0, seed=42)
    assert len(res) == 1
    assert res[0]["bad_fp16_cols"] == 1
    assert res[0]["cv_auroc"] > 0.85
    assert res[0]["resid_cv_auroc"] > 0.80


def test_cross_checkpoint_probe_transfer(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    n, dim = 32, 16
    u = rng.normal(size=dim)
    u /= np.linalg.norm(u)
    b = rng.normal(size=dim)
    b /= np.linalg.norm(b)
    for sub_name in ("src_run", "tgt_run"):
        rdir = tmp_path / sub_name
        rdir.mkdir()
        qids, vecs, rows = [], [], []
        for i in range(n):
            grade = 3 if i < 16 else 7
            corr = (i % 2) == 0
            qids.append(f"q-{i}")
            vecs.append(
                rng.normal(scale=0.3, size=dim)
                + (1.5 if corr else -1.5) * u
                + (1.2 if grade >= 6 else -1.2) * b
            )
            rows.append(
                {
                    "size": "5b",
                    "family": "littlelearner",
                    "question_id": f"q-{i}",
                    "grade": grade,
                    "standard": f"{grade}.STD.1",
                    "correct": corr,
                }
            )
        (rdir / "generations.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        np.savez_compressed(
            rdir / "hidden_states_5b_littlelearner.npz",
            question_ids=np.asarray(qids, dtype=object),
            ret_L22=np.asarray(vecs, dtype=np.float32),
        )
    res = run_cross_checkpoint_probe_transfer(
        tmp_path / "src_run", tmp_path / "tgt_run", size="5b", reg=10.0
    )
    assert len(res) == 1
    assert res[0]["corr_src_to_tgt_auroc"] > 0.90
    assert res[0]["cos_corr_weights"] > 0.70
    assert res[0]["boundary_src_to_tgt_auroc"] > 0.90
