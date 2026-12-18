"""Phase 3: turn a raw response into correct / incorrect."""

import re

# Tolerates markdown bold around the label, e.g. "**Answer:** 12" or "**Answer: 12**"
_ANSWER = r"\**Answer\**:\**\s*"
_NUMBER = r"-?[\d,]*\.?\d+"


def _last_number(text: str) -> str | None:
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def numeric_match(response: str, target: str) -> bool:
    gold = target.split("####")[-1].strip().replace(",", "")  # GSM8K puts the answer after ####
    found = re.findall(_ANSWER + r"\$?(" + _NUMBER + ")", response, re.IGNORECASE)
    pred = found[-1].replace(",", "") if found else _last_number(response)
    try:
        return float(pred) == float(gold)
    except (TypeError, ValueError):
        return False


def multiple_choice(response: str, target: str) -> bool:
    # \b after the letter stops "Answer: because" from reading as B
    found = re.findall(_ANSWER + r"\(?([A-J])\b", response, re.IGNORECASE)
    return bool(found) and found[-1].upper() == target.strip().upper()


JUDGE_PROMPT = """You are grading an answer against a reference.
Question: {question}
Reference answer: {target}
Model response: {response}
Is the response correct and consistent with the reference? \
Reply with one word: CORRECT or INCORRECT."""


async def llm_judge(response: str, target: str, judge, question: str = "") -> bool:
    verdict = await judge.generate(
        JUDGE_PROMPT.format(question=question, target=target, response=response)
    )
    return verdict.strip().strip("*").upper().startswith("CORRECT")


SCORERS = {"numeric_match": numeric_match, "multiple_choice": multiple_choice}
