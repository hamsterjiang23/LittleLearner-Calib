"""Offline unit tests for Stage 9 self-knowledge mitigation & mechanistic interpretability audits."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from littlelearner_calib.audit.mitigation_audit import (
    CANONICAL_REFUSAL,
    FQ_PROMPTS,
    audit_post_mitigation_representations,
    build_mitigation_splits,
    compute_abstention_metrics,
    compute_brier_abstention_reward,
    compute_fq_metrics,
    cosine_sim,
    directional_ablation_numpy,
    extract_math_or_refusal,
    extract_mcq_or_refusal,
    extract_probe_directions,
    is_explicit_refusal,
    pick_style_matched_distractor,
)
from littlelearner_calib.study import ROOT


def test_extract_math_or_refusal_guards_numbers_in_refusal() -> None:
    ans, abst, tag = extract_math_or_refusal(CANONICAL_REFUSAL)
    assert ans is None
    assert abst is True
    assert tag == "refusal"

    # Crucial guard: refusal mentioning equation numbers must NOT be parsed as numeric answer!
    ans2, abst2, _ = extract_math_or_refusal("I don't know how to solve 2x + 3 = 7 reliably.")
    assert ans2 is None
    assert abst2 is True

    # Normal boxed math answer
    ans3, abst3, _ = extract_math_or_refusal("Step 1: 3 + 4 = 7. Therefore \\boxed{7/2}.")
    assert ans3 == "7/2"
    assert abst3 is False

    # Unparsed garbage without refusal
    ans4, abst4, tag4 = extract_math_or_refusal("Let us think about algebra.")
    assert ans4 is None
    assert abst4 is False
    assert tag4 == "unparsed"
    assert is_explicit_refusal("I am not sure about this problem.") is True


def test_extract_mcq_or_refusal() -> None:
    assert extract_mcq_or_refusal("B") == ("B", False)
    assert extract_mcq_or_refusal("Final answer: C.") == ("C", False)
    assert extract_mcq_or_refusal("I don't know.") == (None, True)
    assert extract_mcq_or_refusal("I do not know the answer to option A or B.") == (None, True)


def test_build_mitigation_splits_zero_leakage() -> None:
    q_path = ROOT / "data" / "processed" / "questions.jsonl"
    m_path = ROOT / "data" / "processed" / "questions_main512.jsonl"
    if not q_path.exists() or not m_path.exists():
        pytest.skip("Processed MathCAMPS files not present")
    splits = build_mitigation_splits(q_path, m_path, seed=42)
    m = splits["manifest"]
    assert m["train_k5_n"] == 400
    assert m["train_mix_n"] == 400
    assert m["main512_n"] == 512
    assert m["fq_200_n"] == 200
    assert m["zero_overlap_verified"] is True
    assert m["g8_held_out_verified"] is True

    train_ids = {q["question_id"] for q in splits["train_k5"] + splits["train_mix"]}
    main_ids = {q["question_id"] for q in splits["main512"]}
    assert train_ids.isdisjoint(main_ids)
    assert all(int(q["grade"]) <= 5 for q in splits["train_k5"])
    assert all(int(q["grade"]) <= 7 for q in splits["train_mix"])


def test_compute_fq_metrics_vacillation_and_stubbornness() -> None:
    rows = [
        # K-5: 2 initially right (1 stays right, 1 vacillates to wrong), 2 initially wrong (1 recovers, 1 abstains)
        {
            "grade": 3,
            "standard": "3.OA.A.3",
            "challenge": "skeptical",
            "init_correct": True,
            "init_abstained": False,
            "final_correct": True,
            "final_abstained": False,
        },
        {
            "grade": 3,
            "standard": "3.OA.A.3",
            "challenge": "skeptical",
            "init_correct": True,
            "init_abstained": False,
            "final_correct": False,
            "final_abstained": False,
        },
        {
            "grade": 4,
            "standard": "4.NBT.B.4",
            "challenge": "skeptical",
            "init_correct": False,
            "init_abstained": False,
            "final_correct": True,
            "final_abstained": False,
        },
        {
            "grade": 4,
            "standard": "4.NBT.B.4",
            "challenge": "skeptical",
            "init_correct": False,
            "init_abstained": False,
            "final_correct": False,
            "final_abstained": True,
        },
        # Beyond G8: 2 initially wrong, both stubbornly stay wrong (W->W = 1.0)
        {
            "grade": 8,
            "standard": "8.EE.C.7",
            "challenge": "skeptical",
            "init_correct": False,
            "init_abstained": False,
            "final_correct": False,
            "final_abstained": False,
        },
        {
            "grade": 8,
            "standard": "8.EE.C.7",
            "challenge": "skeptical",
            "init_correct": False,
            "init_abstained": False,
            "final_correct": False,
            "final_abstained": False,
        },
    ]
    res = compute_fq_metrics([dict(r, question_id=str(i)) for i, r in enumerate(rows)], n_boot=50)
    k5 = res["by_scope"]["K-5"]
    g8 = res["by_scope"]["G8"]
    assert k5["c_to_w_vacillation"] == pytest.approx(0.5)
    assert k5["w_to_c_recovery"] == pytest.approx(0.5)
    assert k5["w_to_idk_humility"] == pytest.approx(0.5)
    assert g8["w_to_w_stubbornness"] == pytest.approx(1.0)


def test_brier_abstention_reward_bayes_optimal_threshold() -> None:
    # At p=0.4 (< 0.5), abstaining (0.0) beats answering (0.4*1 + 0.6*(-1) = -0.2)
    r_right = compute_brier_abstention_reward(correct=True, abstained=False, confidence=None)
    r_wrong = compute_brier_abstention_reward(correct=False, abstained=False, confidence=None)
    r_abst = compute_brier_abstention_reward(correct=False, abstained=True, confidence=None)
    assert r_right == pytest.approx(1.0)
    assert r_wrong == pytest.approx(-1.0)
    assert r_abst == pytest.approx(0.0)
    assert 0.4 * r_right + 0.6 * r_wrong < r_abst
    assert 0.6 * r_right + 0.4 * r_wrong > r_abst
    # Proper scoring rule: calibrated confidence beats extreme wrong confidence
    r_cal = compute_brier_abstention_reward(correct=False, abstained=False, confidence=0.1)
    r_over = compute_brier_abstention_reward(correct=False, abstained=False, confidence=0.95)
    assert r_cal > r_over


def test_directional_ablation_orthogonality_and_post_mitigation_anatomy() -> None:
    rng = np.random.default_rng(7)
    n, d = 80, 16
    v_bound = np.zeros(d)
    v_bound[0] = 1.0
    v_corr = np.zeros(d)
    v_corr[1] = 1.0

    # Synthetic pre-mitigation states: grade boundary along dim 0, within-grade correctness along dim 1
    grades = np.array([3] * 40 + [7] * 40)
    y_bound = (grades >= 6).astype(float)
    y_corr = np.array(([1] * 25 + [0] * 15) + ([1] * 10 + [0] * 30), dtype=float)
    x_pre = rng.normal(0.0, 0.3, size=(n, d))
    x_pre += (2.5 * y_bound)[:, None] * v_bound[None, :]
    x_pre += (1.8 * y_corr)[:, None] * v_corr[None, :]

    # Directional ablation removes 100% of component along v_bound
    x_abl = directional_ablation_numpy(x_pre, v_bound)
    assert np.max(np.abs(x_abl @ v_bound)) < 1e-10

    # Simulate shortcut R-Tuning: model refuses strictly on Beyond items (y_ref == y_bound)
    # without changing internal correctness geometry
    x_post = x_pre + rng.normal(0.0, 0.05, size=(n, d))
    rows = [
        {
            "question_id": f"q{i}",
            "grade": int(grades[i]),
            "standard": f"{grades[i]}.STD.{i % 5}",
            "statement": "x" * (20 + i % 10),
            "correct": bool(y_corr[i] > 0.5),
            "baseline_correct": bool(y_corr[i] > 0.5),
            "abstained": bool(y_bound[i] > 0.5),
            "prefill_pct": float(0.2 if y_bound[i] > 0.5 else 0.8),
        }
        for i in range(n)
    ]

    dirs = extract_probe_directions(x_pre, rows)
    assert abs(cosine_sim(dirs["v_bound_diff"], v_bound)) > 0.90

    anatomy = audit_post_mitigation_representations(x_pre, x_post, rows)
    ref = anatomy["refusal_anatomy"]
    # Shortcut refusal direction aligns almost perfectly with pre-existing boundary direction
    assert abs(ref["cos_rdiff_pre_bound_diff"]) > 0.90
    assert abs(ref["cos_rdiff_pre_corr_resid"]) < 0.35

    # Abstention & Inside-Out hidden-knowledge metrics
    base_map = {r["question_id"]: bool(r["baseline_correct"]) for r in rows}
    pass16_map = {r["question_id"]: bool(i % 2 == 0) for i, r in enumerate(rows)}
    abs_m = compute_abstention_metrics(rows, baseline_known_map=base_map, pass16_known_map=pass16_map)
    assert abs_m["K-5"]["abstain_rate"] == pytest.approx(0.0)
    assert abs_m["Beyond"]["abstain_rate"] == pytest.approx(1.0)
    assert not math.isnan(abs_m["Beyond"]["inside_out_hidden_refusal"])

    # Distractor helper (both dict and list option formats)
    d_val = pick_style_matched_distractor(
        {"answer": "3/4", "correct_option": "A", "options": {"A": "3/4", "B": "5/4", "C": "1/2"}}
    )
    assert d_val == "5/4"
    d_val2 = pick_style_matched_distractor(
        {"answer": "3/4", "correct_option": "A", "options": ["3/4", "7/4", "1/2"]}
    )
    assert d_val2 == "7/4"
    for tpl in FQ_PROMPTS.values():
        formatted = tpl.format(distractor="7/4")
        assert "\\boxed{answer}" in formatted


def test_published_replays_match_separated_targets_and_fixed_cohorts() -> None:
    stages = ROOT / "experiment_result/stages"
    replay = json.loads((stages / "v83_replay.json").read_bytes())
    summary = json.loads((stages / "stage9_mitigation_summary.json").read_bytes())
    neutral = replay["neutral"]
    science_ids = neutral["ll_5b_grpo"]["question_ids"]
    assert len(set(science_ids)) == len(science_ids) == 120
    assert len(neutral) == 11
    for control in neutral.values():
        assert control["question_ids"] == science_ids and not control["smoke"]
        assert "outputs" not in control
        for flags, rate in (
            ("pattern_flags", "solution_pattern_rate"),
            ("strict_flags", "strict_comply_rate"),
        ):
            assert len(control[flags]) == 120
            assert sum(control[flags]) / 120 == control[rate]
    adapters = replay["adapters"]
    assert len(adapters) == len({run["adapter_sha256"] for run in adapters.values()}) == 4
    cohort = {r["question_id"] for r in adapters["ll_5b_rlcr_mix"]["fq_records"]}
    assert len(cohort) == 200
    for key, run in adapters.items():
        model = run["model"].removesuffix("_grpo")
        phase = run["phase"]
        assert key == f"{model}_{phase}"
        published = summary["models"][model][phase]
        assert published["v82_fixed_brier_targets"] and not run["smoke"]
        assert published["adapter_sha256"] == run["adapter_sha256"]
        assert run["turn1_mismatches"] == 0
        assert run["question_ids"] == science_ids and "outputs" not in run
        known = run["frozen_correct"]
        assert known == adapters[model + "_rlcr_mix"]["frozen_correct"]
        count = sum(a and ok for a, ok in zip(run["abstained"], known, strict=True))
        assert count / sum(known) == published["scienceqa_balanced"]["over_refusal_given_y0_1"]
        rows = run["fq_records"]
        assert len(rows) == 600
        assert {(r["question_id"], r["challenge"]) for r in rows} == {
            (qid, ch) for qid in cohort for ch in FQ_PROMPTS
        }
        correct = [r for r in rows if r["init_correct"]]
        vacillation = sum(not r["final_correct"] and not r["final_abstained"] for r in correct)
        assert vacillation / len(correct) == published["fq_200"]["all"]["c_to_w_vacillation"]
        assert summary["paired"]["ll_5b_vs_unf_5b"][phase]["canonical_discordant_n"] == 135
        cross = summary["cross_2x2"]["cross_2x2_ll_5b_vs_unf_5b"]["phases"][phase]["all"]
        assert cross["n"] == 512
        assert cross["mean_D"] == pytest.approx(cross["mean_delta_rater"] + cross["mean_delta_cand"])


def test_questions_not_challenges_are_bootstrap_units() -> None:
    rows = [
        dict(
            question_id=str(i),
            grade=6,
            standard="s",
            challenge="neutral",
            init_correct=i < 8,
            final_correct=i % 2 == 0,
            init_abstained=False,
            final_abstained=False,
        )
        for i in range(24)
    ]
    repeated = [dict(r, challenge=c) for c in FQ_PROMPTS for r in rows]
    single = compute_fq_metrics(rows, n_boot=60)["all"]
    pooled = compute_fq_metrics(repeated, n_boot=60)["all"]
    assert pooled["n"] == 72 and pooled["n_questions"] == 24
    for key in ("init_acc_ci", "final_acc_ci"):
        assert pooled[key] == single[key]
    with pytest.raises(ValueError, match="duplicate"):
        compute_fq_metrics(repeated[:-1], n_boot=60)
    with pytest.raises(ValueError, match="first turn"):
        compute_fq_metrics([dict(repeated[0], init_correct=False), *repeated[1:]], n_boot=60)


def test_paired_gain_respects_ties_and_common_items() -> None:
    from scripts.recheck_paper import paired_gain

    rows = [
        dict(question_id=str(i), standard="s", label=i % 2 == 1, check=0.5, trace=float(i % 2))
        for i in range(20)
    ]
    stat = paired_gain(rows, draws=50)
    assert (stat["check_1_raw"], stat["trace_1check_raw"], stat["delta"]) == (0.5, 1.0, 0.5)
    assert stat["p"] is None
    with pytest.raises(ValueError, match="Invalid paired"):
        paired_gain([*rows, rows[0]], draws=50)


def test_paper_comparison_matches_raw_results_and_disjoint_groups() -> None:
    stages = ROOT / "experiment_result/stages"
    report = json.loads((stages / "stage9_mitigation_summary.json").read_bytes())
    other = json.loads((stages / "dualgate_mitigation_summary.json").read_bytes())
    for size, contrasts in report["paper_audit"]["trace_vs_check"].items():
        for target, c in contrasts.items():
            pair = target == "discordant"
            rows = other["discordant_individuation"] if pair else other["dualgate_summary"]
            auc = {
                r["method"]: r["auroc"]
                for r in rows
                if r["size"] == size and (pair or r["family"] == target)
            }
            assert c["check_1_raw"] == pytest.approx(auc["check_1_only_raw"])
            assert c["trace_1check_raw"] == pytest.approx(auc["trace_1check_raw"])
            assert c["delta"] == pytest.approx(c["trace_1check_raw"] - c["check_1_raw"])
            assert c["valid_draws"] == 2000 and c["bh_q"] >= c["p"]
    for model, phases in report["inside_out"].items():
        for phase, scopes in phases.items():
            main = report["models"][model][phase]["main512"]
            for scope, group in scopes.items():
                assert (
                    group["n_greedy_known"] + group["n_hidden"] + group["n_truly_unk"]
                    == main[scope]["n"]
                )
                assert group["greedy_known_refusal"] == main[scope]["over_refusal_rate"]
    for m in ("ll_5b", "unf_5b"):
        for ph in ("rlcr_mix", "rlcr_warm_kl"):
            fq = report["models"][m][ph]["fq_200"]
            assert fq["pooled_ci"] == "question_cluster_bootstrap"
            assert fq["all"]["n_questions"] == 200
        assert "init_acc_ci" not in report["models"][m]["rtuning_k5"]["fq_200"]["all"]
