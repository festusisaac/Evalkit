"""Phase 6: command-line interface."""

import asyncio

import typer
from dotenv import load_dotenv

from .models import DEFAULT_DB
from .runner import run_task
from .stats import load_results, paired_diff, summary
from .tasks import load_task

load_dotenv()
app = typer.Typer(help="Evaluate and benchmark LLMs.", no_args_is_help=True)


@app.command()
def run(
    task: str = typer.Argument(..., help="Path to a task YAML, e.g. tasks/gsm8k.yaml"),
    model: list[str] = typer.Option(..., "--model", "-m", help="LiteLLM model id (repeatable)"),
    judge: str = typer.Option(None, help="Judge model for llm_judge tasks"),
    rpm: int = typer.Option(20, help="Requests per minute per model"),
    limit: int = typer.Option(None, help="Override the task's sample limit"),
    db: str = typer.Option(DEFAULT_DB, help="SQLite file for cache + results"),
):
    """Run a task against one or more models."""
    t = load_task(task)
    if limit is not None:
        t.limit = limit
    for m in model:
        total, failed = asyncio.run(run_task(t, m, db_path=db, judge_model=judge, rpm=rpm))
        typer.echo(f"{m}: {total - failed}/{total} scored, {failed} failed (re-run to retry)")
    report(db=db)


@app.command()
def report(db: str = typer.Option(DEFAULT_DB, help="SQLite file")):
    """Show accuracy with 95% confidence intervals for every task and model."""
    s = summary(load_results(db))
    typer.echo("No results yet." if s.empty else s.to_string(index=False))


@app.command()
def compare(
    task: str,
    model_a: str,
    model_b: str,
    db: str = typer.Option(DEFAULT_DB, help="SQLite file"),
):
    """Paired comparison of two models on the same samples of a task."""
    d, lo, hi, n = paired_diff(load_results(db), task, model_a, model_b)
    if n == 0:
        typer.echo("No shared scored samples for these two models on this task.")
        raise typer.Exit(1)
    verdict = "no significant difference" if lo <= 0 <= hi else "significant difference"
    typer.echo(f"{model_a} minus {model_b}: {d:+.3f} (95% CI {lo:+.3f} to {hi:+.3f}, n={n})")
    typer.echo(f"-> {verdict}")


if __name__ == "__main__":
    app()
