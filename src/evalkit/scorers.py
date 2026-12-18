"""Scorers turn a raw response into a score: True/False, or a float between 0 and 1.

Add your own with the decorator, from any file:

    from evalkit import register_scorer

    @register_scorer("exact")
    def exact(response, target):
        return response.strip() == target.strip()

A scorer is called as fn(response, target, **extras), where extras are whichever of these
the function's signature asks for: judge (a ModelClient, needs_judge=True), question (the
sample's input text) and sample (the whole sample dict). Scorers may be async.
"""

import inspect
import re
from collections.abc import Callable
from dataclasses import dataclass

BLOCKED = "[BLOCKED BY PROVIDER]"  # stored as the response when a provider filter refuses


@dataclass(frozen=True)
class Scorer:
    name: str
    fn: Callable
    needs_judge: bool = False


_REGISTRY: dict[str, Scorer] = {}


def register_scorer(name: str, *, needs_judge: bool = False):
    """Decorator that makes a function available as `scorer: <name>` in task files."""

    def wrap(fn: Callable) -> Callable:
        _REGISTRY[name] = Scorer(name, fn, needs_judge)  # re-registering replaces
        return fn

    return wrap


def get_scorer(name: str) -> Scorer:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"Unknown scorer '{name}'. Registered: {', '.join(sorted(_REGISTRY))}. "
            "Custom scorers must be loaded via the task's `plugins:` list."
        ) from None


def list_scorers() -> list[Scorer]:
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]


async def apply_scorer(scorer: Scorer, response: str, sample: dict, judge=None):
    available = {"judge": judge, "question": sample.get("input", ""), "sample": sample}
    params = inspect.signature(scorer.fn).parameters
    takes_all = any(p.kind is p.VAR_KEYWORD for p in params.values())
    extras = {k: v for k, v in available.items() if takes_all or k in params}
    result = scorer.fn(response, sample["target"], **extras)
    if inspect.isawaitable(result):
        result = await result
    return result


# ---- Built-in scorers ---------------------------------------------------------------

# Tolerates markdown bold around the label, e.g. "**Answer:** 12" or "**Answer: 12**"
_ANSWER = r"\**Answer\**:\**\s*"
_NUMBER = r"-?[\d,]*\.?\d+"


def _last_number(text: str) -> str | None:
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


@register_scorer("numeric_match")
def numeric_match(response: str, target: str) -> bool:
    gold = target.split("####")[-1].strip().replace(",", "")  # GSM8K puts the answer after ####
    found = re.findall(_ANSWER + r"\$?(" + _NUMBER + ")", response, re.IGNORECASE)
    pred = found[-1].replace(",", "") if found else _last_number(response)
    try:
        return float(pred) == float(gold)
    except (TypeError, ValueError):
        return False


@register_scorer("multiple_choice")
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


@register_scorer("llm_judge", needs_judge=True)
async def llm_judge(response: str, target: str, judge, question: str = "") -> bool:
    verdict = await judge.generate(
        JUDGE_PROMPT.format(question=question, target=target, response=response)
    )
    return verdict.strip().strip("*").upper().startswith("CORRECT")
