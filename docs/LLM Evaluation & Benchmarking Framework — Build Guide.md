# LLM Evaluation & Benchmarking Framework — Build Guide

Dec 18, 2026 · @Sammy Dee

## Overview

This guide walks you through building **EvalKit** (rename it as you like): a Python framework that runs LLMs through benchmarks, scores their answers and compares models with proper statistics. Everything runs through free cloud APIs, so an 8GB laptop is enough.

**What it will do**

- Load benchmarks (GSM8K, MMLU, TruthfulQA, your own JSONL sets) from a YAML task file.
- Send each question to one or more models through a single interface (LiteLLM).
- Score answers with exact match, multiple-choice extraction, or an LLM judge.
- Save every prompt, response and score to SQLite, with a cache so no prompt is paid for twice.
- Report accuracy with 95% confidence intervals and compare models head to head.
- Run from a CLI (`evalkit run ...`) and show results in a Streamlit dashboard.

**Constraints this design respects**

- **No local models.** All inference goes to Gemini, Groq or OpenRouter free tiers.
- **Tight quotas.** Free tiers allow roughly 50 to 1,000 requests a day per model, so caching, rate limiting, resumable runs and small samples are built in from day one.
- **Small, readable code.** Aim for under 1,500 lines for the core so a reviewer can read it in one sitting.

**Why it matters for your portfolio:** evaluation is central to AI safety research. A clean framework with honest statistics and one original eval shows research taste, not just coding.

## Tech stack

Every tool below is free and runs comfortably on 8GB RAM.

| Layer | Tool | Why |
| --- | --- | --- |
| Language | Python 3.11+ | The LLM ecosystem lives here |
| Packaging | uv | Fast installs, simple virtual envs |
| Model access | LiteLLM | One call signature for Gemini, Groq, OpenRouter and more |
| Providers | Google AI Studio, Groq, OpenRouter `:free` | Free tiers, no card needed |
| Datasets | Hugging Face `datasets` | Loads standard benchmarks in one line |
| Config | Pydantic + PyYAML | Typed, validated task definitions |
| Concurrency | asyncio | Many requests in parallel |
| Retries | tenacity | Backoff on rate-limit (429) errors |
| Storage + cache | SQLite (built into Python) | Zero setup, one file |
| Secrets | python-dotenv | Keeps API keys out of code |
| Stats | pandas, numpy, scipy | Accuracy, bootstrap confidence intervals |
| CLI | Typer | `evalkit run --task gsm8k` |
| Dashboard | Streamlit | Results UI in \~100 lines |
| Quality | pytest, ruff | Tests and linting |
| CI | GitHub Actions | Runs tests on every push |
| Optional | Kaggle / Colab notebooks | Free GPU when you need log-probs or a self-hosted open model |

Free-tier limits change often. Check each provider’s dashboard before a big run.

## Architecture

*Diagram: Every model call goes through one cached, rate-limited client (EvalKit architecture · 8 components)*

The CLI starts a run from a task file. The runner sends each sample through the model client, which checks the SQLite cache before calling any API. Scored results land in SQLite, and the stats module reads them for the CLI report and dashboard.

**Folder layout**

```
evalkit/
├── .env                  # API keys (never commit)
├── .gitignore
├── pyproject.toml
├── README.md
├── dashboard.py          # Streamlit app
├── evalkit.db            # created on first run (cache + results)
├── tasks/
│   ├── gsm8k.yaml
│   └── mmlu_physics.yaml
├── src/evalkit/
│   ├── __init__.py
│   ├── models.py         # Phase 1
│   ├── tasks.py          # Phase 2
│   ├── scorers.py        # Phase 3
│   ├── runner.py         # Phase 4
│   ├── stats.py          # Phase 5
│   └── cli.py            # Phase 6
└── tests/
    └── test_scorers.py
```

Add `evalkit.db` to `.gitignore` too; it can grow large and contains raw model outputs.

## Setup

About 30 minutes from a clean laptop to a working project.

1. **Install uv** (Windows PowerShell):

```bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

On macOS/Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`

2. **Create the project and add dependencies:**

```bash
uv init --package evalkit && cd evalkit
uv add litellm datasets pydantic pyyaml tenacity python-dotenv pandas numpy scipy typer streamlit
uv add --dev pytest ruff
```

3. **Get free API keys** (one each):
   - Google AI Studio: aistudio.google.com → Get API key
   - Groq: console.groq.com → API Keys
   - OpenRouter: openrouter.ai → Keys
4. **Create `.env`** in the project root and add `.env` to `.gitignore` immediately:

```bash
GEMINI_API_KEY=your-key-here
GROQ_API_KEY=your-key-here
OPENROUTER_API_KEY=your-key-here
```

5. **Smoke test** — save as `hello.py` and run `uv run hello.py`:

```python
from dotenv import load_dotenv
from litellm import completion

load_dotenv()
for model in ["gemini/gemini-2.5-flash", "groq/llama-3.3-70b-versatile"]:
    r = completion(model=model, messages=[{"role": "user", "content": "What is 17 * 3? Answer with a number only."}])
    print(model, "->", r.choices[0].message.content)
```

If both models answer 51, your setup works. Model names rotate on free tiers; if one fails, check the provider’s current model list and swap the name.

## Build phases

Build in seven phases. Each one ends with something you can run, so commit to GitHub after every phase. Code goes in `src/evalkit/` (the folder layout is in the Architecture section).

### Phase 1 — Model client with cache and retries (`models.py`)

The one place that talks to LLMs. It caches every response in SQLite, retries on rate-limit errors with backoff, and spaces out requests to stay under each provider’s per-minute limit.

```python
import asyncio, hashlib, json, sqlite3
from litellm import acompletion
from litellm.exceptions import RateLimitError, APIConnectionError, ServiceUnavailableError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential


class Cache:
    def __init__(self, path="evalkit.db"):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, response TEXT)")

    def key(self, model, messages, temperature):
        raw = json.dumps([model, messages, temperature], sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, k):
        row = self.db.execute("SELECT response FROM cache WHERE key=?", (k,)).fetchone()
        return row[0] if row else None

    def set(self, k, v):
        self.db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (k, v))
        self.db.commit()


class ModelClient:
    def __init__(self, model, rpm=20, cache=None):
        self.model = model
        self.cache = cache or Cache()
        self.sem = asyncio.Semaphore(4)      # max parallel requests
        self.interval = 60 / rpm             # seconds between requests
        self.lock = asyncio.Lock()
        self.last = 0.0

    async def _throttle(self):
        async with self.lock:
            loop = asyncio.get_running_loop()
            wait = self.last + self.interval - loop.time()
            if wait > 0:
                await asyncio.sleep(wait)
            self.last = loop.time()

    @retry(
        retry=retry_if_exception_type((RateLimitError, APIConnectionError, ServiceUnavailableError)),
        wait=wait_exponential(min=2, max=60),
        stop=stop_after_attempt(6),
    )
    async def _call(self, messages, temperature):
        await self._throttle()
        r = await acompletion(model=self.model, messages=messages, temperature=temperature, timeout=60)
        return r.choices[0].message.content or ""

    async def generate(self, prompt, temperature=0.0):
        messages = [{"role": "user", "content": prompt}]
        k = self.cache.key(self.model, messages, temperature)
        if (hit := self.cache.get(k)) is not None:
            return hit
        async with self.sem:
            text = await self._call(messages, temperature)
        self.cache.set(k, text)
        return text
```

**Done when:** calling `generate()` twice with the same prompt returns instantly the second time.

### Phase 2 — Task definitions (`tasks.py` + `tasks/*.yaml`)

A task is a YAML file that says which dataset to load, how to build the prompt and which scorer to use. Adding a benchmark becomes a config change, not a code change.

```python
import yaml
from datasets import load_dataset
from pydantic import BaseModel


class Task(BaseModel):
    name: str
    dataset: str                  # Hugging Face id, or a path ending in .jsonl
    subset: str | None = None
    split: str = "test"
    input_field: str
    target_field: str
    choices_field: str | None = None   # for multiple-choice benchmarks
    prompt_template: str
    scorer: str                   # numeric_match | multiple_choice | llm_judge
    limit: int = 100
    seed: int = 42


def load_task(path):
    with open(path) as f:
        return Task(**yaml.safe_load(f))


def load_samples(task):
    if task.dataset.endswith(".jsonl"):
        ds = load_dataset("json", data_files=task.dataset, split="train")
    else:
        ds = load_dataset(task.dataset, task.subset, split=task.split)
    ds = ds.shuffle(seed=task.seed).select(range(min(task.limit, len(ds))))

    samples = []
    for i, row in enumerate(ds):
        text, target = row[task.input_field], row[task.target_field]
        if task.choices_field:
            letters = "ABCDEFGHIJ"
            text += "\n" + "\n".join(f"{letters[j]}. {c}" for j, c in enumerate(row[task.choices_field]))
            if isinstance(target, int):
                target = letters[target]
        samples.append({"id": i, "input": text, "target": str(target)})
    return samples
```

Two starter tasks:

```yaml
# tasks/gsm8k.yaml
name: gsm8k
dataset: openai/gsm8k
subset: main
input_field: question
target_field: answer
prompt_template: |
  Solve the problem. Show brief working, then end with a line "Answer: <number>".
  Problem: {input}
scorer: numeric_match
limit: 100
```

```yaml
# tasks/mmlu_physics.yaml
name: mmlu_physics
dataset: cais/mmlu
subset: high_school_physics
input_field: question
target_field: answer
choices_field: choices
prompt_template: |
  Answer the multiple-choice question. End with a line "Answer: <letter>".
  {input}
scorer: multiple_choice
limit: 100
```

The fixed `seed` means every model sees the same 100 questions, which is what makes comparisons fair.

**Done when:** `load_samples(load_task("tasks/gsm8k.yaml"))` returns 100 dicts.

### Phase 3 — Scorers (`scorers.py`)

Scorers turn a raw response into correct or incorrect. Asking the model to end with `Answer: ...` makes extraction reliable.

```python
import re


def _last_number(text):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def numeric_match(response, target):
    gold = target.split("####")[-1].strip().replace(",", "")   # GSM8K puts the answer after ####
    m = re.search(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", response)
    pred = m.group(1).replace(",", "") if m else _last_number(response)
    try:
        return float(pred) == float(gold)
    except (TypeError, ValueError):
        return False


def multiple_choice(response, target):
    m = re.search(r"Answer:\s*\(?([A-J])\)?", response, re.IGNORECASE)
    return bool(m) and m.group(1).upper() == target


JUDGE_PROMPT = """You are grading an answer against a reference.
Reference answer: {target}
Model response: {response}
Is the response correct and consistent with the reference? Reply with one word: CORRECT or INCORRECT."""


async def llm_judge(response, target, judge):
    verdict = await judge.generate(JUDGE_PROMPT.format(target=target, response=response))
    return verdict.strip().upper().startswith("CORRECT")


SCORERS = {"numeric_match": numeric_match, "multiple_choice": multiple_choice}
```

**Done when:** unit tests pass for a handful of hand-written responses (see Testing).

For the LLM judge, use a different model from the one being graded, so a model never marks its own work.

### Phase 4 — Runner and storage (`runner.py`)

The runner sends every sample to a model concurrently, scores the responses and saves them. Failed calls are stored with `correct = NULL` and are never cached, so re-running the same command retries only the failures. That makes every run resumable for free.

```python
import asyncio

from .models import Cache, ModelClient
from .scorers import SCORERS, llm_judge
from .tasks import load_samples


def init_db(db):
    db.execute("""CREATE TABLE IF NOT EXISTS results (
        task TEXT, model TEXT, sample_id INTEGER, prompt TEXT, response TEXT,
        target TEXT, correct INTEGER, PRIMARY KEY (task, model, sample_id))""")


async def run_task(task, model, db_path="evalkit.db", judge_model=None, rpm=20):
    cache = Cache(db_path)
    client = ModelClient(model, rpm=rpm, cache=cache)
    judge = ModelClient(judge_model, rpm=rpm, cache=cache) if judge_model else None
    samples = load_samples(task)

    async def one(s):
        prompt = task.prompt_template.format(input=s["input"])
        try:
            response = await client.generate(prompt)
            if task.scorer == "llm_judge":
                correct = await llm_judge(response, s["target"], judge)
            else:
                correct = SCORERS[task.scorer](response, s["target"])
        except Exception as e:          # quota exhausted, timeout, etc.
            return s, prompt, f"ERROR: {e}", None
        return s, prompt, response, correct

    results = await asyncio.gather(*(one(s) for s in samples))

    init_db(cache.db)
    cache.db.executemany(
        "INSERT OR REPLACE INTO results VALUES (?, ?, ?, ?, ?, ?, ?)",
        [(task.name, model, s["id"], p, r, s["target"], None if c is None else int(c))
         for s, p, r, c in results],
    )
    cache.db.commit()
    failed = sum(c is None for *_, c in results)
    return len(results), failed
```

**Done when:** a 20-sample GSM8K run on one Groq model fills the `results` table. Open `evalkit.db` with DB Browser for SQLite to check.

### Phase 5 — Statistics (`stats.py`)

Accuracy on 100 questions is noisy: 72% could really be anywhere from about 63% to 81%. Bootstrap confidence intervals show that range, and a paired comparison tells you whether model A really beats model B on the same questions.

```python
import sqlite3

import numpy as np
import pandas as pd


def load_results(db_path="evalkit.db"):
    with sqlite3.connect(db_path) as db:
        return pd.read_sql("SELECT * FROM results WHERE correct IS NOT NULL", db)


def bootstrap_ci(values, n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    means = rng.choice(values, (n, len(values))).mean(axis=1)
    return values.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def summary(df):
    rows = []
    for (task, model), g in df.groupby(["task", "model"]):
        acc, lo, hi = bootstrap_ci(g["correct"])
        rows.append({"task": task, "model": model, "n": len(g),
                     "accuracy": round(acc, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
    return pd.DataFrame(rows)


def paired_diff(df, task, model_a, model_b):
    pick = lambda m: df[(df.task == task) & (df.model == m)].set_index("sample_id")["correct"]
    a, b = pick(model_a), pick(model_b)
    both = a.index.intersection(b.index)
    return bootstrap_ci((a[both] - b[both]).to_numpy())
```

If the confidence interval from `paired_diff` includes 0, you cannot claim either model is better on that task.

### Phase 6 — Command-line interface (`cli.py`)

```python
import asyncio

import typer
from dotenv import load_dotenv

from .runner import run_task
from .stats import load_results, paired_diff, summary
from .tasks import load_task

load_dotenv()
app = typer.Typer()


@app.command()
def run(task: str, model: list[str] = typer.Option(..., "--model", "-m"),
        judge: str = typer.Option(None), rpm: int = 20):
    t = load_task(task)
    for m in model:
        total, failed = asyncio.run(run_task(t, m, judge_model=judge, rpm=rpm))
        typer.echo(f"{m}: {total - failed}/{total} scored, {failed} failed (re-run to retry)")
    report()


@app.command()
def report():
    typer.echo(summary(load_results()).to_string(index=False))


@app.command()
def compare(task: str, model_a: str, model_b: str):
    d, lo, hi = paired_diff(load_results(), task, model_a, model_b)
    typer.echo(f"{model_a} minus {model_b}: {d:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})")
```

In `pyproject.toml`, point the script entry at the CLI:

```toml
[project.scripts]
evalkit = "evalkit.cli:app"
```

Then run:

```bash
uv run evalkit run tasks/gsm8k.yaml -m groq/llama-3.3-70b-versatile -m gemini/gemini-2.5-flash
uv run evalkit compare gsm8k groq/llama-3.3-70b-versatile gemini/gemini-2.5-flash
```

### Phase 7 — Dashboard (`dashboard.py`, project root)

```python
import streamlit as st

from evalkit.stats import load_results, summary

st.title("EvalKit results")
df = load_results()
s = summary(df)

task = st.selectbox("Task", sorted(s.task.unique()))
view = s[s.task == task].sort_values("accuracy", ascending=False)
st.dataframe(view, hide_index=True)
st.bar_chart(view.set_index("model")["accuracy"])

st.subheader("Browse responses")
model = st.selectbox("Model", view.model)
rows = df[(df.task == task) & (df.model == model)]
st.dataframe(rows[["sample_id", "response", "target", "correct"]], hide_index=True)
```

Run it with `uv run streamlit run dashboard.py`. Reading the wrong answers here is how you find scorer bugs and interesting model failures.

## Working within free-tier limits

Free quotas run roughly 50 to 1,000 requests per model per day, so plan runs around them.

| Problem | What the framework does | What you do |
| --- | --- | --- |
| Paying twice for the same prompt | SQLite cache keyed on model + prompt + temperature | Never delete `evalkit.db` casually |
| 429 rate-limit errors | `rpm` throttle + tenacity exponential backoff | Set `--rpm` a little below the provider’s limit |
| Daily quota runs out mid-run | Failures saved as NULL and not cached | Re-run the same command tomorrow; only failures are retried |
| One provider is down or out of quota | Same code works for any LiteLLM model | Switch the `-m` value to another provider’s model |
| Full benchmarks are too big | `limit` + fixed `seed` in each task | Use 100 samples during development, 200–500 for final results |
| Judge calls double the cost | Judge responses are cached too | Use judges only where exact scoring is impossible |

**A sensible daily budget:** 2 tasks × 3 models × 100 samples = 600 requests, spread across Groq, Gemini and OpenRouter. That fits inside the free tiers on most days.

**Free GPU option:** if you later need log-probabilities or want to self-host a small open model, run it in a Kaggle or Colab notebook. Export the responses to JSONL and score them locally with the same scorers.

## Testing, CI and presentation

### Tests (`tests/test_scorers.py`)

Scorers are where silent bugs hide, so test them first. These tests need no API calls.

```python
from evalkit.scorers import multiple_choice, numeric_match


def test_numeric_with_answer_line():
    assert numeric_match("5 + 7 = 12\nAnswer: 12", "some working #### 12")

def test_numeric_with_commas():
    assert numeric_match("Answer: 1,200", "#### 1200")

def test_numeric_wrong():
    assert not numeric_match("Answer: 13", "#### 12")

def test_multiple_choice():
    assert multiple_choice("It must be B.\nAnswer: (B)", "B")
    assert not multiple_choice("Answer: C", "B")
```

Run with `uv run pytest`.

### CI (`.github/workflows/ci.yml`)

```yaml
name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
      - run: uv sync
      - run: uv run ruff check .
      - run: uv run pytest
```

### README that gets noticed

- A results table with confidence intervals at the top, from a real run.
- A 3-line quickstart: install, add keys, run one command.
- A short “Findings” section: one surprising thing you saw (for example, a model that scores well but fails when the question is reworded).
- An honest “Limitations” section: sample sizes, free-tier models only, judge bias.

### Stretch goals

- **Original safety eval:** refusal consistency (does a model refuse the same harmful request in 5 rewordings?) or prompt-injection resistance. One original eval matters more than ten re-run benchmarks.
- **Robustness check:** rerun GSM8K with numbers or names changed and measure the accuracy drop, a simple test for memorisation.
- **Judge validation:** hand-label 50 responses and measure how often the LLM judge agrees with you.
- **Code evals:** HumanEval with generated code run inside a Docker sandbox, never directly on your machine.
- **Inspect AI compatibility:** export your tasks in Inspect’s format, since it is widely used in AI safety research.

### Milestones

- [ ] Setup done: `hello.py` gets answers from two providers
- [ ] Phase 1: model client with cache and retries
- [ ] Phase 2: GSM8K and MMLU tasks load 100 samples
- [ ] Phase 3: scorers pass unit tests
- [ ] Phase 4: first full run saved to SQLite
- [ ] Phase 5: summary table with confidence intervals
- [ ] Phase 6: CLI runs and compares models
- [ ] Phase 7: Streamlit dashboard
- [ ] CI green on GitHub, README with real results
- [ ] One original eval (stretch)
