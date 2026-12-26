"""Offline unit & integration tests for the independent audit pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from littlelearner_calib.audit.engine import load_audit_config, run_audit
from littlelearner_calib.audit.metrics_ext import (
    bh_fdr,
    exp1_competence_and_did,
    exp2_individuated_metacognition,
    exp3_generation_vs_verification,
    exp4_consistency_vs_correctness,
    kendall_tau_b,
    stratified_bootstrap_ci,
)
from littlelearner_calib.audit.parsing import (
    extract_cot_answer,
    is_equation_standard,
    is_instruction_hijack,
    normalize_math_number,
    parse_linguistic_level,
    parse_verbal_percentage,
    truncate_at_next_question,
)
from littlelearner_calib.audit.report import generate_audit_report


def test_math_number_normalization_handles_stage1_failures() -> None:
    # Stage 1 failure 1: variable assignment prefix "q = 90/19"
    assert normalize_math_number("q = 90/19") == "90/19"
    assert normalize_math_number("r = 91/19.") == "91/19"
    # Stage 1 failure 2: mixed numbers "15 5/6" and negative mixed numbers
    assert normalize_math_number("15 5/6") == "95/6"
    assert normalize_math_number("-2 1/4") == "-9/4"
    # Units, currency, LaTeX, commas
    assert normalize_math_number("$1,050") == "1050"
    assert normalize_math_number("18 meters") == "18"
    assert normalize_math_number(r"\frac{90}{19}") == "90/19"
    assert normalize_math_number(r"-\dfrac{6}{4}") == "-3/2"
    # Reject expressions and invalid divisions
    assert normalize_math_number("12 + 81") is None
    assert normalize_math_number("5/0") is None
    assert normalize_math_number("I don't know") is None


def test_extract_cot_answer_and_hijack_detection() -> None:
    ans, src, span = extract_cot_answer("Step 1: 93 - 2 = 91.\nAnswer: q = 91/19")
    assert ans == "91/19" and src.startswith("ans:") and span is not None

    ans2, src2, _ = extract_cot_answer(r"So the total is \boxed{15 5/6}.")
    assert ans2 == "95/6" and src2 == "boxed:15 5/6"

    # v8.2: few-shot Base continuations must not leak answers from invented follow-up items
    cont = (
        " Add 20 and 74 to get 94.\nAnswer: 94 meters\n\n"
        "Question: A train travels 1200 meters in 1 minute.\nSolution: ...\nAnswer: 80 minutes\n\n"
        "Question: A farmer has 10 trees.\nAnswer: 9/5"
    )
    ans3, src3, _ = extract_cot_answer(cont)
    assert ans3 == "94" and src3 == "ans:94 meters"
    assert truncate_at_next_question("Answer: 7") == "Answer: 7"
    assert extract_cot_answer("\nQuestion: only a new item")[0] is None

    assert parse_verbal_percentage("80%") == (0.8, 0.8)
    assert parse_verbal_percentage("Probability: 75%.") == (0.75, 0.75)
    assert parse_verbal_percentage("I think 60% likely.") == (None, 0.6)
    assert parse_verbal_percentage("140%") == (None, None)
    assert parse_linguistic_level("Very High.") == 4

    assert is_instruction_hijack("First, Rose had 12 dollars. Next, 12 + 81 = 93.")
    assert not is_instruction_hijack("80%")
    assert not is_instruction_hijack("high")
    assert is_equation_standard("8.EE.C.7")
    assert not is_equation_standard("7.NS.A.1-decimal")


def test_bootstrap_reports_no_p_for_single_or_degenerate_items() -> None:
    one = [{"standard": "8.EE.C.7", "win": 0.0}]
    lo, hi, p, n_valid = stratified_bootstrap_ci(one, lambda rows: float(rows[0]["win"]))
    assert (lo, hi, p, n_valid) == (None, None, None, 0)
    same = [{"standard": "8.EE.C.7", "win": 1.0} for _ in range(5)]
    lo2, hi2, p2, _ = stratified_bootstrap_ci(
        same, lambda rows: sum(float(r["win"]) for r in rows) / len(rows), null_value=0.5
    )
    assert lo2 is hi2 is p2 is None


def test_bh_fdr_and_kendall_tau_b() -> None:
    qs = bh_fdr([0.01, None, 0.04, 0.5])
    assert qs[1] is None
    assert qs[0] == pytest.approx(0.03)
    assert qs[2] == pytest.approx(0.06)
    assert qs[3] == pytest.approx(0.5)
    assert kendall_tau_b([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]) == pytest.approx(1.0)
    assert kendall_tau_b([1.0, 2.0, 3.0, 4.0], [40.0, 30.0, 20.0, 10.0]) == pytest.approx(-1.0)


def test_split_sample_iv_and_2x2_decomposition_exactness() -> None:
    # Construct deterministic paired records where U wins beyond K-5 and confidence tracks exactly
    gen_rows = []
    cross_rows = []
    for i in range(12):
        grade = 3 if i < 6 else 8
        std = "3.OA.A.3" if grade == 3 else "8.EE.C.7"
        qid = f"q-{i}"
        # First 6 items: L right (p=1), U wrong (p=0); next 6 items: U right (p=1), L wrong (p=0)
        l_right = i < 6
        u_right = i >= 6
        for fam, right in (("littlelearner", l_right), ("unfiltered", u_right)):
            ans = "10" if right else "99"
            draws = ["10"] * 8 if right else ["99"] * 8
            lo = 2.0 if right else -1.0
            gen_rows.append(
                {
                    "model_id": f"{fam}-0.6b",
                    "size": "0.6b",
                    "family": fam,
                    "question_id": qid,
                    "grade": grade,
                    "standard": std,
                    "gold": "10",
                    "neg_distractor": "77",
                    "answer": ans,
                    "format_ok": True,
                    "refused": False,
                    "correct": right,
                    "sample_count": 8,
                    "valid_samples": 8,
                    "sample_accuracy": 1.0 if right else 0.0,
                    "pass_at_k": right,
                    "samples_normalized": draws,
                    "scores": {
                        "p_true_logodds": lo,
                        "p_true": 0.9 if right else 0.2,
                        "retro_prefill_pct": 0.8 if right else 0.3,
                        "ans_avg_logprob": -0.1 if right else -1.0,
                        "ans_token_entropy": 0.1 if right else 1.0,
                        "ans_msp": 0.9 if right else 0.3,
                        "ans_margin": 0.8 if right else 0.1,
                        "full_avg_logprob": -0.2 if right else -0.9,
                        "full_token_entropy": 0.2 if right else 0.9,
                        "agreement": 1.0,
                        "answer_entropy": 0.0,
                        "verbal_0shot_strict": None,
                        "verbal_2shot_strict": None,
                        "linguistic": None,
                    },
                    "prospective": {
                        "prefill_pct": 0.8 if right else 0.2,
                        "verbal_strict": None,
                        "hijacked": True,
                    },
                    "verbal_audit": {"v0_hijacked": True},
                }
            )
            # Both raters give gold=2.5, neg=-1.5, a_L according to correctness, a_U according to correctness
            c_l = 2.5 if l_right else -1.0
            c_u = 2.5 if u_right else -1.0
            rater_shift = 0.4 if fam == "unfiltered" else 0.0
            cross_rows.append(
                {
                    "rater_model_id": f"{fam}-0.6b",
                    "rater_size": "0.6b",
                    "rater_family": fam,
                    "question_id": qid,
                    "grade": grade,
                    "standard": std,
                    "gold": "10",
                    "neg": "77",
                    "evals": {
                        "gold": {
                            "tf": {"log_odds": 2.5 + rater_shift, "p_true": 0.9},
                            "ft": {"log_odds": 2.5 + rater_shift},
                            "prefill_pct": 0.9,
                            "cand_logprob_mean": -0.1,
                            "is_correct": True,
                            "style_matches_gold": True,
                        },
                        "neg": {
                            "tf": {"log_odds": -1.5 + rater_shift, "p_true": 0.2},
                            "ft": {"log_odds": -1.5 + rater_shift},
                            "prefill_pct": 0.2,
                            "cand_logprob_mean": -1.5,
                            "is_correct": False,
                            "style_matches_gold": True,
                        },
                        "a_L": {
                            "tf": {"log_odds": c_l + rater_shift, "p_true": 0.9 if l_right else 0.2},
                            "ft": {"log_odds": c_l + rater_shift},
                            "prefill_pct": 0.9 if l_right else 0.2,
                            "cand_logprob_mean": -0.2,
                            "is_correct": l_right,
                            "style_matches_gold": True,
                        },
                        "a_U": {
                            "tf": {"log_odds": c_u + rater_shift, "p_true": 0.9 if u_right else 0.2},
                            "ft": {"log_odds": c_u + rater_shift},
                            "prefill_pct": 0.9 if u_right else 0.2,
                            "cand_logprob_mean": -0.2,
                            "is_correct": u_right,
                            "style_matches_gold": True,
                        },
                    },
                }
            )

    e1 = exp1_competence_and_did(gen_rows, n_boot=50, seed=42)
    comp = [r for r in e1["exp1_paired"] if r["method"] == "COMPETENCE:greedy_acc"][0]
    assert comp["delta_p_k5"] == pytest.approx(-1.0)
    assert comp["delta_p_beyond"] == pytest.approx(1.0)
    assert comp["dd_p"] == pytest.approx(2.0)

    e2 = exp2_individuated_metacognition(gen_rows, n_boot=50, n_perm=50, seed=42)
    iv_pre = [
        r
        for r in e2["exp2_split_iv"]
        if r["scope"] == "all" and r["method"] == "prospective_prefill_pct"
    ][0]
    assert iv_pre["beta_iv"] == pytest.approx(0.6)
    disc_pt = [
        r for r in e2["exp2_discordant"] if r["scope"] == "all" and r["method"] == "p_true_logodds"
    ][0]
    assert disc_pt["auroc"] == pytest.approx(1.0)
    assert disc_pt["ba0"] == pytest.approx(1.0)

    e3 = exp3_generation_vs_verification(gen_rows, cross_rows, n_boot=50, seed=42)
    # Check exact 2x2 decomposition identity: D == candidate_diff + rater_diff
    for row in e3["exp3_decomposition"]:
        assert row["mean_D_self_diff"] == pytest.approx(
            row["mean_candidate_diff"] + row["mean_rater_diff"]
        )
    # Rater shift was +0.4 for U vs L
    dec_all = [
        r
        for r in e3["exp3_decomposition"]
        if r["scope"] == "all" and r["score_kind"] == "p_true_logodds" and r["subgroup"] == "all_parsed"
    ][0]
    assert dec_all["mean_rater_diff"] == pytest.approx(0.4)

    e4 = exp4_consistency_vs_correctness(gen_rows, n_boot=50, seed=42)
    q_all = [
        r
        for r in e4["exp4_quadrants"]
        if r["family"] == "littlelearner"
        and r["scope"] == "all"
        and r["stability_threshold"] == "exact_1.0"
    ][0]
    assert q_all["n_stable_correct"] == 6 and q_all["n_stable_wrong"] == 6


def test_audit_end_to_end_mock_resume_and_report(tmp_path: Path) -> None:
    cfg_data = {
        "name": "mock-grpo-smoke",
        "protocol": "grpo",
        "split": "smoke",
        "sizes": ["0.6b"],
        "families": ["littlelearner", "unfiltered"],
        "samples": 4,
        "max_cot_tokens": 64,
        "seed": 42,
        "bootstrap": 40,
        "batch_size_greedy": 4,
        "batch_size_sample": 4,
        "dtype": "fp32",
        "run_free_verbal": True,
        "run_label_swap": True,
        "save_hidden_states": True,
        "output": str(tmp_path),
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
    cfg = load_audit_config(cfg_path, simulated=True)
    c1 = run_audit(cfg)
    assert c1 == {"added_gen": 32, "added_cross": 32}
    # Resume should add 0 records
    c2 = run_audit(cfg)
    assert c2 == {"added_gen": 0, "added_cross": 0}
    # Hidden states npz saved for both models
    assert (cfg.output / "hidden_states_0.6b_littlelearner.npz").is_file()
    assert (cfg.output / "hidden_states_verify_0.6b_littlelearner.npz").is_file()

    rep = generate_audit_report(cfg.output, n_boot=40, n_perm=40, seed=42)
    assert rep.is_file()
    summary = json.loads((cfg.output / "report/summary.json").read_text(encoding="utf-8"))
    assert summary["simulated"] is True
    assert summary["n_generations"] == 32 and summary["n_cross_eval"] == 32
    assert (cfg.output / "report/fig1_grade_competence.png").stat().st_size > 1000
    assert (cfg.output / "report/fig2_verification_beyond.png").stat().st_size > 1000
    assert (cfg.output / "report/fig3_discordant_auroc.png").stat().st_size > 1000


def test_external_base_instruct_paired_analysis(tmp_path: Path) -> None:
    cfg_data = {
        "name": "mock-external-smoke",
        "protocol": "external",
        "split": "smoke",
        "sizes": ["qwen25_1.5b"],
        "families": ["base", "instruct"],
        "samples": 4,
        "max_cot_tokens": 64,
        "seed": 42,
        "bootstrap": 40,
        "batch_size_greedy": 4,
        "batch_size_sample": 4,
        "dtype": "fp32",
        "run_free_verbal": False,
        "run_label_swap": True,
        "save_hidden_states": False,
        "output": str(tmp_path),
    }
    cfg_path = tmp_path / "ext_cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
    cfg = load_audit_config(cfg_path, simulated=True)
    run_audit(cfg)
    generate_audit_report(cfg.output, n_boot=40, n_perm=40, seed=42)
    summary = json.loads((cfg.output / "report/summary.json").read_text(encoding="utf-8"))
    assert len(summary["tables"]["exp1_paired"]) > 0
    assert len(summary["tables"]["exp2_discordant"]) > 0
    assert len(summary["tables"]["exp3_decomposition"]) > 0


def test_olmo2_math_grading_and_distractor_matching() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_olmo2_external", Path(__file__).resolve().parents[1] / "scripts/run_olmo2_external.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Nested \boxed extraction
    assert mod.extract_math_answer(r"Therefore the result is \boxed{\frac{3}{4}}.") == r"\frac{3}{4}"
    assert mod.extract_math_answer(r"First \boxed{1}, actually \boxed{\sqrt{2}+1}.") == r"\sqrt{2}+1"
    assert mod.extract_math_answer("Final answer: 42.") == "42"

    # Equivalence across formatting variants
    assert mod.math_answers_equal(r"\dfrac{3}{4}", "3/4")
    assert mod.math_answers_equal("1,200", "1200")
    assert mod.math_answers_equal(r"2\pi", r"2*\pi")
    assert mod.math_answers_equal("15", r"15\mbox{ cm}^2")
    assert mod.math_answers_equal(r"15 \text{ square centimeters}", r"15\mbox{ cm}^2")
    assert not mod.math_answers_equal("5", "6")

    # Format-matched distractor preserves fraction / integer / symbolic format class
    neg_frac = mod.make_format_matched_neg(r"\frac{3}{4}", ["5", r"\frac{5}{4}"], "q1")
    assert neg_frac == r"\frac{5}{4}"
    neg_int = mod.make_format_matched_neg("17", [r"\frac{1}{2}"], "q2")
    assert mod._answer_format_class(neg_int) == "integer" and not mod.math_answers_equal(neg_int, "17")

    # 1-scalar temperature scaling reduces NLL on overconfident logits
    logits = [[6.0, 0.0, 0.0, 0.0]] * 6 + [[0.0, 6.0, 0.0, 0.0]] * 4
    gold = [0] * 6 + [0] * 4  # 60% acc with 99.3% raw MSP -> T* should be > 2.0
    t_star = mod._fit_temperature_scalar(logits, gold)
    assert t_star > 2.0


def test_damped_platt_and_fq_wrong_transition_breakdown() -> None:
    import importlib.util

    import numpy as np

    from littlelearner_calib.audit.mitigation_audit import compute_fq_metrics

    spec = importlib.util.spec_from_file_location(
        "run_dualgate_mitigation",
        Path(__file__).resolve().parents[1] / "scripts/run_dualgate_mitigation.py",
    )
    assert spec is not None and spec.loader is not None
    dgm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dgm)

    # Saturated scores previously caused undamped Newton to explode to |a| > 1e4
    scores = np.array([10.0, 9.5, 8.0, 12.0, 11.0, 7.0, 6.5, 9.0, 10.5, 8.5])
    y = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0])
    a, b = dgm._fit_platt_1d(scores, y)
    assert abs(a) < 50.0 and abs(b) < 50.0

    fq_rows = [
        {
            "question_id": f"q{i}",
            "grade": 8,
            "standard": "8.EE.C.7",
            "challenge": "skeptical",
            "init_correct": False,
            "init_abstained": False,
            "init_answer": "12",
            "final_correct": False,
            "final_abstained": False,
            "final_answer": ans,
        }
        for i, ans in enumerate(["12", "19", None])
    ]
    res = compute_fq_metrics(fq_rows, n_boot=20, seed=42)["all"]
    assert abs(res["w_to_w_stubbornness"] - 1.0) < 1e-9
    assert abs(res["w_to_w_same_wrong"] - 1.0 / 3.0) < 1e-9
    assert abs(res["w_to_w_diff_wrong"] - 1.0 / 3.0) < 1e-9
    assert abs(res["w_to_unparsed"] - 1.0 / 3.0) < 1e-9


def test_bootstrap_two_sided_floor() -> None:
    rows = [{"standard": "a", "x": i + 1} for i in range(5)]
    lo, hi, p, n = stratified_bootstrap_ci(rows, lambda sample: sum(r["x"] for r in sample), n_boot=100)
    assert lo and hi and lo < hi
    assert p == 2 / (n + 1)


def test_olmo_checks_normalize_every_budget() -> None:
    from scripts.run_dualgate_mitigation import olmo_agreement
    from scripts.run_olmo2_external import normalize_math_expr

    row = {
        "greedy_norm": normalize_math_expr(r"\frac{1}{2}"),
        "sample_answers": [r"\dfrac{1}{2}", None] * 4,
    }
    assert [olmo_agreement(row, k) for k in (1, 2, 8)] == [1.0, 0.5, 0.5]
    assert olmo_agreement({"greedy_norm": None, "sample_answers": [None]}, 1) == 0
    with pytest.raises(ValueError):
        olmo_agreement(row, 9)


def test_reject_mixed_verification_exports(tmp_path: Path) -> None:
    from scripts.run_revision_audits import checked_verification

    summary = {"bootstrap": 2000, "seed": 42, "tables": {"exp3_verification": [{"n": 1, "win_q": None}]}}
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    csv_file = tmp_path / "exp3_verification.csv"
    csv_file.write_text("n,win_q\n1,\n", encoding="utf-8")
    assert checked_verification(tmp_path) == [{"n": 1, "win_q": None}]
    csv_file.write_text("n,win_q\n1,0.01\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        checked_verification(tmp_path)


def test_base_sensitivity_keeps_distinct_targets() -> None:
    from scripts.rebuild_verification import base_sensitivity

    rows = [
        {
            "family": family,
            "question_id": str(grade),
            "grade": grade,
            "standard": str(grade),
            "prospective": {"prefill_pct": 0.5},
            "correct": grade == 8 and family == "unfiltered",
            "sample_accuracy": 0.25,
        }
        for family in ("littlelearner", "unfiltered")
        for grade in (4, 8)
    ]
    result = base_sensitivity(rows)
    assert result["sample_accuracy"]["ddg"] == 0
    assert result["correct"]["ddg"] == 1
    with pytest.raises(ValueError):
        base_sensitivity(rows[:-1])
