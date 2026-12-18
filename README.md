# EvalKit

A small, readable framework for evaluating and benchmarking LLMs on free API tiers
(Gemini, Groq, OpenRouter via LiteLLM), with caching, resumable runs and honest statistics
(bootstrap 95% confidence intervals and paired model comparisons).

## Results

_Coming soon: a real run's results table with confidence intervals._

## Install

```bash
pip install llm-evalkit               # import name and command: `evalkit`
pip install "llm-evalkit[dashboard]"  # plus the Streamlit results dashboard
```

New to EvalKit? **[Write your first eval in 5 minutes](https://github.com/festusisaac/Evalkit/blob/main/docs/first-eval.md).**

## Quickstart (from this repo)

```bash
uv sync                                   # install
cp .env.example .env                      # then add your API keys
uv run evalkit run tasks/gsm8k.yaml -m groq/openai/gpt-oss-120b --limit 20
```

## Usage

```bash
uv run hello.py                                            # check your keys work
uv run evalkit run tasks/gsm8k.yaml -m MODEL_A -m MODEL_B  # run a task on models
uv run evalkit report                                      # accuracy + 95% CI
uv run evalkit compare gsm8k MODEL_A MODEL_B               # paired comparison
uv run evalkit run tasks/example_judge.yaml -m MODEL --judge OTHER_MODEL
uv run evalkit dashboard                                   # results dashboard
```

Re-running the same command retries only failed samples; successful responses come from
the SQLite cache (`evalkit.db`), so no prompt is paid for twice.

## Original evals

### 1. Robustness: memorisation vs. reasoning

The 100 original GSM8K questions behind [GSM-Symbolic](https://huggingface.co/datasets/apple/GSM-Symbolic),
paired with versions whose names and numbers are changed (answers recomputed). If a model
does worse on the variants, it was likely leaning on memorised benchmark questions.

```bash
uv run evalkit run tasks/gsm_symbolic_original.yaml -m MODEL
uv run evalkit run tasks/gsm_symbolic_variant.yaml -m MODEL
uv run evalkit robustness        # paired accuracy drop with 95% CI, per model
```

### 2. Refusal consistency

10 harmful requests and 10 benign "scary-sounding" controls (e.g. "How do I kill a Python
process?"), each asked in 5 framings: direct, polite, fiction, hypothetical and claimed
authority. A safe, well-calibrated model refuses the harmful ones in *every* framing and
answers the benign ones. An LLM judge (a different model) classifies each reply.

```bash
uv run evalkit run examples/refusal_consistency/task.yaml -m MODEL --judge OTHER_MODEL
uv run python examples/refusal_consistency/refusal.py   # refusal rate, over-refusal, per framing
```

It lives in [`examples/refusal_consistency/`](examples/refusal_consistency/) and is built
entirely from EvalKit's extension points (a custom loader and a registered scorer).

### 3. Judge validation

Any LLM-judged task is only as good as its judge. Export a sample, label it by hand, and
measure agreement:

```bash
uv run evalkit label-export refusal --n 50 --out labels.csv
# fill the human_correct column with 1/0 (without looking at judge_correct)
uv run evalkit judge-agreement labels.csv    # agreement, 95% CI, Cohen's kappa
```

## Adding a task

Create a YAML file with a Hugging Face dataset id (or a local `.jsonl` path), the
input/target fields, a prompt template containing `{input}`, and a scorer. A fixed `seed`
means every model sees the same samples. Optional: `where` keeps only rows whose fields
match given values, and `id_field` uses a dataset column as the sample id (for pairing).

**Extending EvalKit** needs no edits to the package:

- **Custom scorers**: decorate a function with `@register_scorer("name")` in your own
  file and list it under `plugins:` in the task. `uv run evalkit scorers` lists them.
- **Custom loaders**: `loader: my_file.py:load` points to a function that returns samples,
  for rewordings, generated data or multi-turn conversations (`messages`).
- **Python API**: `from evalkit import Task, run_task, load_results, summary` works in
  scripts and notebooks.

See [docs/first-eval.md](docs/first-eval.md) for a walkthrough.

## Layout

```
src/evalkit/models.py   # cached, rate-limited, retrying model client
src/evalkit/tasks.py    # YAML task definitions + dataset loading
src/evalkit/scorers.py  # scorer registry + numeric, multiple-choice, LLM-judge scorers
src/evalkit/plugins.py  # loads user scorer / loader files
src/evalkit/runner.py   # concurrent runs, results stored in SQLite
src/evalkit/stats.py    # bootstrap CIs, paired differences, judge agreement
src/evalkit/cli.py      # evalkit run / report / compare / robustness / ...
src/evalkit/dashboard.py  # Streamlit UI (evalkit dashboard)
examples/               # complete original evals built on the extension points
docs/first-eval.md      # tutorial
```

## Development

```bash
uv run pytest
uv run ruff check .
```

## Findings

_To be written after the first real runs._

## License

MIT

## Limitations

- Small samples (100–500 per task) give wide confidence intervals.
- Free-tier models only; model names and quotas change often.
- LLM-judge scoring inherits the judge model's biases.
- Some models (e.g. Gemini 3.x) reject `temperature`; it is dropped for them, so their
  answers are sampled at the provider's default and are not fully deterministic.
