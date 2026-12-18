"""Tests for the cache, runner, tasks and stats that need no network or API keys."""

import asyncio

import pytest

from evalkit import models
from evalkit.models import Cache, ModelClient
from evalkit.runner import run_task
from evalkit.stats import bootstrap_ci, load_results, paired_diff, summary
from evalkit.tasks import Task, format_row


class _Msg:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content):
        self.message = _Msg(content)


class _Resp:
    def __init__(self, content):
        self.choices = [_Choice(content)]


@pytest.fixture
def fake_llm(monkeypatch):
    calls = []

    async def fake_acompletion(model, messages, temperature, timeout):
        calls.append(messages[0]["content"])
        if "FAIL" in messages[0]["content"]:
            raise RuntimeError("boom")
        return _Resp("Answer: 12")

    monkeypatch.setattr(models, "acompletion", fake_acompletion)
    return calls


def test_cache_hit_skips_api(tmp_path, fake_llm):
    client = ModelClient("fake/model", rpm=6000, cache=Cache(str(tmp_path / "t.db")))

    async def go():
        a = await client.generate("hi")
        b = await client.generate("hi")
        return a, b

    assert asyncio.run(go()) == ("Answer: 12", "Answer: 12")
    assert len(fake_llm) == 1


def _task(**kw):
    base = dict(name="t", dataset="x.jsonl", input_field="q", target_field="a",
                prompt_template="Q: {input}", scorer="numeric_match")
    return Task(**(base | kw))


def test_render_tolerates_braces():
    assert _task().render("set {x}") == "Q: set {x}"


def test_format_row_multiple_choice():
    t = _task(choices_field="c", scorer="multiple_choice")
    s = format_row(t, {"q": "Pick", "a": 1, "c": ["x", "y"]}, 0)
    assert s["target"] == "B" and "A. x\nB. y" in s["input"]


def test_run_task_stores_results_and_failures(tmp_path, fake_llm):
    db = str(tmp_path / "r.db")
    samples = [
        {"id": 0, "input": "6+6", "target": "#### 12"},
        {"id": 1, "input": "6+7", "target": "#### 13"},
        {"id": 2, "input": "FAIL", "target": "#### 1"},
    ]
    total, failed = asyncio.run(
        run_task(_task(), "fake/model", db_path=db, rpm=6000, samples=samples)
    )
    assert (total, failed) == (3, 1)
    df = load_results(db, include_failed=True)
    assert len(df) == 3 and df.correct.isna().sum() == 1
    s = summary(load_results(db))
    assert s.iloc[0]["n"] == 2 and s.iloc[0]["accuracy"] == 0.5


def test_llm_judge_requires_judge(tmp_path):
    with pytest.raises(ValueError):
        asyncio.run(run_task(_task(scorer="llm_judge"), "m", db_path=str(tmp_path / "x.db"),
                             samples=[]))


def test_load_results_missing_db(tmp_path):
    assert load_results(str(tmp_path / "nope.db")).empty


def test_bootstrap_ci_bounds():
    acc, lo, hi = bootstrap_ci([1] * 70 + [0] * 30)
    assert acc == pytest.approx(0.7) and lo < 0.7 < hi


def test_paired_diff():
    import pandas as pd

    df = pd.DataFrame({
        "task": ["t"] * 6, "model": ["a"] * 3 + ["b"] * 3,
        "sample_id": [0, 1, 2] * 2, "correct": [1, 1, 1, 0, 0, 0],
    })
    d, lo, hi, n = paired_diff(df, "t", "a", "b")
    assert (d, lo, hi, n) == (1.0, 1.0, 1.0, 3)
