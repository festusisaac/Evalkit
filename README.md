# EvalKit

A small, readable framework for evaluating and benchmarking LLMs on free API tiers
(Gemini, Groq, OpenRouter via LiteLLM), with caching, resumable runs and honest statistics
(bootstrap 95% confidence intervals and paired model comparisons).

## Results

_Coming soon: a real run's results table with confidence intervals._

## Quickstart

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
uv run streamlit run dashboard.py                          # results dashboard
```

Re-running the same command retries only failed samples; successful responses come from
the SQLite cache (`evalkit.db`), so no prompt is paid for twice.

## Adding a task

Create a YAML file in `tasks/` with a Hugging Face dataset id (or a local `.jsonl` path),
the input/target fields, a prompt template containing `{input}`, and a scorer
(`numeric_match`, `multiple_choice` or `llm_judge`). A fixed `seed` means every model
sees the same samples.

## Layout

```
src/evalkit/models.py   # cached, rate-limited, retrying model client
src/evalkit/tasks.py    # YAML task definitions + dataset loading
src/evalkit/scorers.py  # numeric, multiple-choice and LLM-judge scorers
src/evalkit/runner.py   # concurrent runs, results stored in SQLite
src/evalkit/stats.py    # bootstrap CIs and paired differences
src/evalkit/cli.py      # evalkit run / report / compare
dashboard.py            # Streamlit UI
```

## Development

```bash
uv run pytest
uv run ruff check .
```

## Findings

_To be written after the first real runs._

## Limitations

- Small samples (100–500 per task) give wide confidence intervals.
- Free-tier models only; model names and quotas change often.
- LLM-judge scoring inherits the judge model's biases.
- Some models (e.g. Gemini 3.x) reject `temperature`; it is dropped for them, so their
  answers are sampled at the provider's default and are not fully deterministic.
