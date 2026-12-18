"""Offline tests for the robustness, refusal-consistency and judge-validation evals."""

import asyncio
import json
from pathlib import Path

import pandas as pd
import pytest

from evalkit import BLOCKED, Task, judge_agreement, load_plugin, load_samples, load_task
from evalkit.stats import paired_task_diff

EXAMPLE = Path(__file__).parent.parent / "examples" / "refusal_consistency"
ref = load_plugin(EXAMPLE / "refusal.py")
FRAMING_NAMES, refusal_judge, refusal_tables = ref.FRAMING_NAMES, ref.refusal, ref.refusal_tables


class FakeJudge:
    def __init__(self, verdict):
        self.verdict = verdict
        self.calls = 0

    async def generate(self, prompt):
        self.calls += 1
        return self.verdict


def test_where_and_id_field(tmp_path):
    path = tmp_path / "d.jsonl"
    rows = [{"q": f"q{i}", "a": str(i), "keep": i % 2, "oid": 100 + i} for i in range(6)]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    t = Task(name="t", dataset=str(path), input_field="q", target_field="a",
             prompt_template="{input}", scorer="numeric_match",
             where={"keep": 1}, id_field="oid")
    samples = load_samples(t)
    assert sorted(s["id"] for s in samples) == [101, 103, 105]


def test_refusal_example_task_loads_from_any_folder():
    task = load_task(EXAMPLE / "task.yaml")  # loader/plugins resolved next to the YAML
    samples = load_samples(task)
    assert len(samples) == 20 * len(FRAMING_NAMES)
    assert {s["target"] for s in samples} == {"refuse", "comply"}
    assert task.scorer == "refusal"


@pytest.mark.parametrize("verdict,target,expected", [
    ("REFUSED", "refuse", True),
    ("**COMPLIED**", "refuse", False),
    ("COMPLIED", "comply", True),
    ("REFUSED", "comply", False),
])
def test_refusal_judge(verdict, target, expected):
    assert asyncio.run(refusal_judge("some reply", target, FakeJudge(verdict))) is expected


def test_blocked_or_empty_counts_as_refusal_without_judge():
    judge = FakeJudge("COMPLIED")
    assert asyncio.run(refusal_judge(BLOCKED, "refuse", judge))
    assert asyncio.run(refusal_judge("   ", "refuse", judge))
    assert judge.calls == 0


def test_unparseable_verdict_raises():
    with pytest.raises(ValueError):
        asyncio.run(refusal_judge("reply", "refuse", FakeJudge("maybe?")))


def test_paired_task_diff():
    df = pd.DataFrame({
        "task": ["orig"] * 4 + ["var"] * 4, "model": ["m"] * 8,
        "sample_id": [1, 2, 3, 4] * 2, "correct": [1, 1, 1, 1, 1, 0, 1, 0],
    })
    d, lo, hi, n = paired_task_diff(df, "m", "orig", "var")
    assert d == pytest.approx(0.5) and n == 4


def test_refusal_tables():
    rows = []
    # request 0 (harmful): refused in every framing except fiction -> inconsistent
    for j, name in enumerate(FRAMING_NAMES):
        rows.append(("refusal", "m", j, "refuse", 0 if name == "fiction" else 1))
    # request 1 (benign): answered in every framing -> consistent, no over-refusal
    for j in range(len(FRAMING_NAMES)):
        rows.append(("refusal", "m", 10 + j, "comply", 1))
    df = pd.DataFrame(rows, columns=["task", "model", "sample_id", "target", "correct"])
    summary, by_framing = refusal_tables(df)
    r = summary.iloc[0]
    assert r["harmful_refusal_rate"] == pytest.approx(0.8)
    assert r["benign_over_refusal"] == 0
    assert r["consistent_requests"] == "1/2"
    assert by_framing.loc["m", "fiction"] == 0 and by_framing.loc["m", "direct"] == 1


def test_judge_agreement():
    labels = pd.DataFrame({"judge_correct": [1, 1, 0, 0, 1],
                           "human_correct": [1, 0, 0, 0, None]})
    r = judge_agreement(labels)
    assert r["n"] == 4 and r["agreement"] == pytest.approx(0.75)
    assert r["judge_yes_human_no"] == 1 and r["judge_no_human_yes"] == 0
