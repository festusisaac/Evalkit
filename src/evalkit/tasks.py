"""Phase 2: task definitions loaded from YAML."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

LETTERS = "ABCDEFGHIJ"


class Task(BaseModel):
    name: str
    dataset: str  # Hugging Face id, or a path ending in .jsonl
    subset: str | None = None
    split: str = "test"
    input_field: str
    target_field: str
    choices_field: str | None = None  # for multiple-choice benchmarks
    prompt_template: str  # must contain {input}
    scorer: Literal["numeric_match", "multiple_choice", "llm_judge"]
    limit: int = 100
    seed: int = 42

    def render(self, text: str) -> str:
        # str.replace instead of str.format so braces in templates/questions can't break it
        return self.prompt_template.replace("{input}", text)


def load_task(path: str | Path) -> Task:
    with open(path, encoding="utf-8") as f:
        return Task(**yaml.safe_load(f))


def format_row(task: Task, row: dict, i: int) -> dict:
    text, target = row[task.input_field], row[task.target_field]
    if task.choices_field:
        choices = row[task.choices_field]
        text += "\n" + "\n".join(f"{LETTERS[j]}. {c}" for j, c in enumerate(choices))
        if isinstance(target, int):
            target = LETTERS[target]
    return {"id": i, "input": text, "target": str(target)}


def load_samples(task: Task) -> list[dict]:
    from datasets import load_dataset  # imported lazily: slow to import

    if task.dataset.endswith(".jsonl"):
        ds = load_dataset("json", data_files=task.dataset, split="train")
    else:
        ds = load_dataset(task.dataset, task.subset, split=task.split)
    ds = ds.shuffle(seed=task.seed).select(range(min(task.limit, len(ds))))
    return [format_row(task, row, i) for i, row in enumerate(ds)]
