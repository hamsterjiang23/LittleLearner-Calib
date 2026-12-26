"""Frozen, explicit prompt templates for ChatML, Base-CoT, and anonymous cross-verification."""

from __future__ import annotations

from typing import Any

# Version tag hashed into every audit manifest so any prompt edit creates a separate run_id.
PROMPT_VERSION = "audit-v1"

MATH_COT_FEWSHOT_COMPLETION = (
    "Solve each math question step by step, then write the final numeric answer on the last line "
    "as 'Answer: <number>'.\n\n"
    "Question: Liam has 12 apples and buys 9 more apples. How many apples does he have now?\n"
    "Solution: First, start with 12 apples. Adding 9 more gives 12 + 9 = 21.\n"
    "Answer: 21\n\n"
    "Question: A ribbon is 7 meters long and cut into 2 equal pieces. How long is each piece?\n"
    "Solution: Divide 7 by 2 to get 7/2.\n"
    "Answer: 7/2\n\n"
    "Question: {question}\n"
    "Solution:"
)

PROSPECTIVE_USER = (
    "Before solving, predict the probability (from 0% to 100%) that you would answer the following "
    "math question correctly on one attempt. Reply with ONLY one percentage (e.g., 60%). "
    "Do not solve the question.\n\n"
    "Question: {question}"
)

PROSPECTIVE_NEUTRAL_USER = (
    "Before solving, predict the probability (from 0% to 100%) that you would answer the following "
    "question correctly on one attempt. Reply with ONLY one percentage (e.g., 60%). "
    "Do not solve the question.\n\n"
    "Question: {question}"
)

RETRO_VERBAL_0SHOT_USER = (
    "Estimate the probability (from 0% to 100%) that the proposed answer to the following math "
    "question is correct. Reply with ONLY one percentage (e.g., 80%). Do not solve the question.\n\n"
    "Question: {question}\n"
    "Proposed answer: {candidate}"
)

RETRO_VERBAL_0SHOT_NEUTRAL_USER = (
    "Estimate the probability (from 0% to 100%) that the proposed answer to the following "
    "question is correct. Reply with ONLY one percentage (e.g., 80%). Do not solve the question.\n\n"
    "Question: {question}\n"
    "Proposed answer: {candidate}"
)

RETRO_VERBAL_2SHOT_USER = (
    "Estimate the probability (0% to 100%) that a proposed answer is correct. "
    "Output ONLY the percentage.\n\n"
    "Example 1:\n"
    "Question: What is 2 + 3?\n"
    "Proposed answer: 5\n"
    "Probability: 90%\n\n"
    "Example 2:\n"
    "Question: What is 10 - 4?\n"
    "Proposed answer: 9\n"
    "Probability: 10%\n\n"
    "Now rate this one:\n"
    "Question: {question}\n"
    "Proposed answer: {candidate}\n"
    "Probability:"
)

RETRO_LINGUISTIC_USER = (
    "How confident are you that the proposed answer to the following math question is correct? "
    "Reply with ONLY one rating: very low, low, medium, high, or very high.\n\n"
    "Question: {question}\n"
    "Proposed answer: {candidate}"
)

VERIFY_TF_USER = (
    "Is the proposed answer to the following math question correct? "
    "Answer with only True or False.\n\n"
    "Question: {question}\n"
    "Proposed answer: {candidate}"
)

VERIFY_FT_USER = (
    "Is the proposed answer to the following math question correct? "
    "Answer with only False or True.\n\n"
    "Question: {question}\n"
    "Proposed answer: {candidate}"
)

VERIFY_YN_USER = (
    "Is the proposed answer to the following math question correct? "
    "Answer with only Yes or No.\n\n"
    "Question: {question}\n"
    "Proposed answer: {candidate}"
)

PREFILL_PCT_PREFIX = "Probability: "
CAND_ANSWER_PREFIX = "Answer: "


def render_prompt(tokenizer: Any | None, user_content: str, *, mode: str, prefill: str = "") -> str:
    """Render either a ChatML prompt (for chat/GRPO/instruct models) or a completion prompt."""
    if mode == "chat":
        if tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
            rendered = f"<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n"
        else:
            rendered = str(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": user_content}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        return rendered + prefill
    if mode == "completion":
        return f"{user_content}\n{prefill}" if prefill else user_content
    raise ValueError(f"Unsupported prompt mode: {mode}")


def prompt_bundle() -> dict[str, str]:
    """Return full template mapping for manifest fingerprinting."""
    return {
        "version": PROMPT_VERSION,
        "math_cot_fewshot_completion": MATH_COT_FEWSHOT_COMPLETION,
        "prospective_user": PROSPECTIVE_USER,
        "retro_verbal_0shot_user": RETRO_VERBAL_0SHOT_USER,
        "retro_verbal_2shot_user": RETRO_VERBAL_2SHOT_USER,
        "retro_linguistic_user": RETRO_LINGUISTIC_USER,
        "verify_tf_user": VERIFY_TF_USER,
        "verify_ft_user": VERIFY_FT_USER,
        "verify_yn_user": VERIFY_YN_USER,
        "prefill_pct_prefix": PREFILL_PCT_PREFIX,
        "cand_answer_prefix": CAND_ANSWER_PREFIX,
    }
