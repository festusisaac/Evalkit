"""Task definitions, loaded from YAML or built in Python.

A task gets its samples either from a dataset (Hugging Face id or .jsonl file) or from a
custom loader function: `loader: path/to/file.py:function` (or `package.module:function`).
A loader receives the Task and returns a list of samples:

    {"id": 0, "input": "question text", "target": "expected answer"}

A sample may carry "messages" (a list of {"role", "content"} dicts) instead of / as well as
"input": the messages are then sent as-is, which is how multi-turn evals work.
"""

import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, model_validator

from .plugins import load_plugin, resolve, split_ref

LETTERS = "ABCDEFGHIJ"


class Task(BaseModel):
    name: str
    scorer: str  # a registered scorer name, e.g. numeric_match, multiple_choice, llm_judge
    prompt_template: str = "{input}"  # applied to sample["input"]; not to "messages"
    # Dataset-backed tasks
    dataset: str | None = None  # Hugging Face id, or a path ending in .jsonl
    subset: str | None = None
    split: str = "test"
    input_field: str | None = None
    target_field: str | None = None
    choices_field: str | None = None  # for multiple-choice benchmarks
    where: dict[str, Any] | None = None  # keep only rows whose fields equal these values
    id_field: str | None = None  # use this column as the sample id (for pairing/grouping)
    # Custom tasks
    loader: str | Callable | None = None  # "file.py:function", "module:function" or a callable
    plugins: list[str] = []  # .py files or modules imported first (e.g. to register scorers)
    limit: int = 100
    seed: int = 42

    @model_validator(mode="after")
    def _check_source(self):
        if self.loader is None and not (self.dataset and self.input_field and self.target_field):
            raise ValueError(
                f"Task '{self.name}': set either `loader`, or `dataset` + `input_field` + "
                "`target_field`."
            )
        return self

    def render(self, text: str) -> str:
        # str.replace instead of str.format so braces in templates/questions can't break it
        return self.prompt_template.replace("{input}", text)

    def load_plugins(self) -> None:
        for p in self.plugins:
            load_plugin(p)


def _near(path: str, base: Path) -> str:
    """Resolve a relative path against the task file's folder when it exists there."""
    p = Path(path)
    if not p.is_absolute() and (base / p).exists():
        return str(base / p)
    return path


def load_task(path: str | Path) -> Task:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = path.parent
    if isinstance(cfg.get("dataset"), str) and cfg["dataset"].endswith(".jsonl"):
        cfg["dataset"] = _near(cfg["dataset"], base)
    cfg["plugins"] = [_near(p, base) if p.endswith(".py") else p for p in cfg.get("plugins", [])]
    if isinstance(cfg.get("loader"), str):
        module, fn = split_ref(cfg["loader"])
        if module.endswith(".py"):
            cfg["loader"] = f"{_near(module, base)}:{fn}"
    task = Task(**cfg)
    task.load_plugins()
    return task


def format_row(task: Task, row: dict, i: int) -> dict:
    text, target = row[task.input_field], row[task.target_field]
    if task.choices_field:
        choices = row[task.choices_field]
        text += "\n" + "\n".join(f"{LETTERS[j]}. {c}" for j, c in enumerate(choices))
        if isinstance(target, int):
            target = LETTERS[target]
    sample_id = int(row[task.id_field]) if task.id_field else i
    return {"id": sample_id, "input": text, "target": str(target)}


def _check_samples(task: Task, samples: list[dict]) -> list[dict]:
    seen = set()
    for s in samples:
        if "id" not in s or "target" not in s or not ("input" in s or "messages" in s):
            raise ValueError(
                f"Task '{task.name}': each sample needs 'id', 'target' and 'input' or "
                f"'messages'. Got keys {sorted(s)}"
            )
        if s["id"] in seen:
            raise ValueError(f"Task '{task.name}': duplicate sample id {s['id']!r}")
        seen.add(s["id"])
        s["target"] = str(s["target"])
        if "input" not in s:  # give judges/scorers the last user turn as the question
            users = [m["content"] for m in s["messages"] if m.get("role") == "user"]
            s["input"] = users[-1] if users else ""
    return samples


def load_samples(task: Task) -> list[dict]:
    if task.loader is not None:
        task.load_plugins()
        fn = resolve(task.loader)
        takes_task = len(inspect.signature(fn).parameters) > 0
        return _check_samples(task, list(fn(task) if takes_task else fn()))

    from datasets import load_dataset  # imported lazily: slow to import

    if task.dataset.endswith(".jsonl"):
        ds = load_dataset("json", data_files=task.dataset, split="train")
    else:
        ds = load_dataset(task.dataset, task.subset, split=task.split)
    if task.where:
        where = task.where
        ds = ds.filter(lambda r: all(r[k] == v for k, v in where.items()))
    ds = ds.shuffle(seed=task.seed).select(range(min(task.limit, len(ds))))
    return [format_row(task, row, i) for i, row in enumerate(ds)]
