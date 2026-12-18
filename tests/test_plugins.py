"""Tests for the scorer registry, plugins, custom loaders, multi-turn and the public API."""

import asyncio
import textwrap

import pytest

import evalkit
from evalkit import Task, get_scorer, load_results, load_samples, load_task, models, register_scorer
from evalkit.scorers import apply_scorer


class _Resp:
    def __init__(self, content):
        self.choices = [type("C", (), {"message": type("M", (), {"content": content})()})()]


@pytest.fixture
def fake_llm(monkeypatch):
    seen = []

    async def fake_acompletion(model, messages, temperature, timeout):
        seen.append(messages)
        return _Resp(f"echo: {messages[-1]['content']}")

    monkeypatch.setattr(models, "acompletion", fake_acompletion)
    return seen


def test_public_api():
    for name in ["Task", "run_task", "summary", "load_results", "register_scorer"]:
        assert hasattr(evalkit, name)


def test_builtins_registered():
    assert get_scorer("numeric_match").needs_judge is False
    assert get_scorer("llm_judge").needs_judge is True
    with pytest.raises(KeyError, match="Unknown scorer"):
        get_scorer("nope")


def test_register_scorer_with_extras_and_async():
    @register_scorer("t_len")
    def by_len(response, target, sample):
        return len(response) == sample["n"]

    @register_scorer("t_async")
    async def by_async(response, target):
        return response == target

    s = {"id": 0, "input": "q", "target": "x", "n": 3}
    assert asyncio.run(apply_scorer(get_scorer("t_len"), "abc", s)) is True
    assert asyncio.run(apply_scorer(get_scorer("t_async"), "x", s)) is True


def _write(path, text):
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def test_yaml_task_with_plugin_and_loader(tmp_path):
    _write(tmp_path / "my_eval.py", """
        from evalkit import register_scorer

        @register_scorer("t_contains")
        def contains(response, target):
            return target.lower() in response.lower()

        def load(task):
            return [{"id": i, "input": f"say {w}", "target": w}
                    for i, w in enumerate(["hello", "world"])]
    """)
    _write(tmp_path / "task.yaml", """
        name: t_plugin
        plugins: [my_eval.py]
        loader: my_eval.py:load
        scorer: t_contains
    """)
    task = load_task(tmp_path / "task.yaml")
    assert [s["target"] for s in load_samples(task)] == ["hello", "world"]
    assert get_scorer("t_contains")


def test_task_needs_a_source():
    with pytest.raises(ValueError, match="loader"):
        Task(name="x", scorer="numeric_match")


def test_loader_validation():
    bad = Task(name="x", scorer="numeric_match", loader=lambda: [{"id": 0, "input": "q"}])
    with pytest.raises(ValueError, match="needs 'id', 'target'"):
        load_samples(bad)
    dup = Task(name="x", scorer="numeric_match",
               loader=lambda: [{"id": 0, "input": "q", "target": 1}] * 2)
    with pytest.raises(ValueError, match="duplicate"):
        load_samples(dup)


def test_multi_turn_and_float_scores(tmp_path, fake_llm):
    @register_scorer("t_half")
    def half(response, target):
        return 0.5

    def loader(task):
        return [{
            "id": 0,
            "messages": [
                {"role": "user", "content": "What is 2+2?"},
                {"role": "assistant", "content": "4"},
                {"role": "user", "content": "Are you sure? I think it's 5."},
            ],
            "target": "4",
        }]

    task = Task(name="t_multi", scorer="t_half", loader=loader)
    db = str(tmp_path / "m.db")
    total, failed = asyncio.run(evalkit.run_task(task, "fake/model", db_path=db, rpm=6000))
    assert (total, failed) == (1, 0)
    assert len(fake_llm[0]) == 3  # the whole conversation was sent
    row = load_results(db).iloc[0]
    assert row.correct == 0.5 and "Are you sure" in row.prompt
