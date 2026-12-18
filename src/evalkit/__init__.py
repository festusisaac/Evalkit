"""EvalKit: evaluate and benchmark LLMs with honest statistics.

    from evalkit import Task, run_task, load_results, summary

    task = Task(name="arith", loader=lambda: [{"id": 0, "input": "2+2?", "target": "4"}],
                prompt_template='{input} End with "Answer: <number>".',
                scorer="numeric_match")
    await run_task(task, "groq/openai/gpt-oss-20b")   # in a notebook
    summary(load_results())
"""

from .models import Cache, ModelClient
from .plugins import load_plugin
from .runner import run_task
from .scorers import BLOCKED, Scorer, get_scorer, list_scorers, register_scorer
from .stats import (
    bootstrap_ci,
    judge_agreement,
    load_results,
    paired_diff,
    paired_task_diff,
    summary,
)
from .tasks import Task, load_samples, load_task

__version__ = "0.1.0"

__all__ = [
    "BLOCKED",
    "Cache",
    "ModelClient",
    "Scorer",
    "Task",
    "bootstrap_ci",
    "get_scorer",
    "judge_agreement",
    "list_scorers",
    "load_plugin",
    "load_results",
    "load_samples",
    "load_task",
    "paired_diff",
    "paired_task_diff",
    "register_scorer",
    "run_task",
    "summary",
]
