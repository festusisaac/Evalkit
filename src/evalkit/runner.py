"""Run a task against a model and store scored results.

Failed calls are stored with correct = NULL and are never cached, so re-running the
same command retries only the failures (successes come back from the cache for free).
Each result is written as soon as it is scored, so an interrupted run loses nothing.
"""

import asyncio
import json

from litellm.exceptions import ContentPolicyViolationError

from .models import DEFAULT_DB, Cache, ModelClient
from .scorers import BLOCKED, apply_scorer, get_scorer
from .tasks import Task, load_samples


def init_db(db) -> None:
    db.execute(
        """CREATE TABLE IF NOT EXISTS results (
        task TEXT, model TEXT, sample_id INTEGER, prompt TEXT, response TEXT,
        target TEXT, correct INTEGER, PRIMARY KEY (task, model, sample_id))"""
    )
    db.commit()


async def run_task(
    task: Task,
    model: str,
    db_path: str = DEFAULT_DB,
    judge_model: str | None = None,
    rpm: int = 20,
    samples: list[dict] | None = None,
) -> tuple[int, int]:
    """Run every sample of `task` on `model`. Returns (total samples, failed samples).

    In a notebook, `await run_task(...)`; in a script, `asyncio.run(run_task(...))`.
    """
    task.load_plugins()
    scorer = get_scorer(task.scorer)
    if scorer.needs_judge:
        if not judge_model:
            raise ValueError(f"Task '{task.name}' uses {task.scorer}: pass a judge model.")
        if judge_model == model:
            raise ValueError("The judge must be a different model from the one being graded.")

    samples = samples if samples is not None else load_samples(task)
    cache = Cache(db_path)
    init_db(cache.db)
    client = ModelClient(model, rpm=rpm, cache=cache)
    judge = ModelClient(judge_model, rpm=rpm, cache=cache) if judge_model else None

    def save(s, prompt, response, correct):
        score = None if correct is None else float(correct)
        cache.db.execute(
            "INSERT OR REPLACE INTO results VALUES (?, ?, ?, ?, ?, ?, ?)",
            (task.name, model, s["id"], prompt, response, s["target"], score),
        )
        cache.db.commit()

    async def one(s):
        if s.get("messages"):
            request = s["messages"]
            prompt = json.dumps(request, ensure_ascii=False)
        else:
            request = prompt = task.render(s["input"])
        try:
            try:
                response = await client.generate(request)
            except ContentPolicyViolationError:
                response = BLOCKED  # the provider's filter refused on the model's behalf
            correct = await apply_scorer(scorer, response, s, judge)
        except Exception as e:  # quota exhausted, timeout, unparseable judge verdict, etc.
            save(s, prompt, f"ERROR: {type(e).__name__}: {e}", None)
            return None
        save(s, prompt, response, correct)
        return correct

    try:
        results = await asyncio.gather(*(one(s) for s in samples))
    finally:
        cache.close()
    failed = sum(c is None for c in results)
    return len(results), failed
