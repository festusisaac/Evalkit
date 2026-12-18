"""Command-line interface."""

import asyncio

import typer
from dotenv import find_dotenv, load_dotenv

from .models import DEFAULT_DB
from .plugins import load_plugin
from .runner import run_task
from .scorers import list_scorers
from .stats import (
    judge_agreement,
    load_results,
    paired_diff,
    paired_task_diff,
    summary,
)
from .tasks import load_task

load_dotenv(find_dotenv(usecwd=True))  # .env in the folder you run evalkit from
app = typer.Typer(help="Evaluate and benchmark LLMs.", no_args_is_help=True)


@app.command()
def run(
    task: str = typer.Argument(..., help="Path to a task YAML, e.g. tasks/gsm8k.yaml"),
    model: list[str] = typer.Option(..., "--model", "-m", help="LiteLLM model id (repeatable)"),
    judge: str = typer.Option(None, help="Judge model, for scorers that need one"),
    rpm: int = typer.Option(20, help="Requests per minute per model"),
    limit: int = typer.Option(None, help="Override the task's sample limit"),
    db: str = typer.Option(DEFAULT_DB, help="SQLite file for cache + results"),
    plugin: list[str] = typer.Option(
        [], "--plugin", "-p", help="Extra .py file or module to import (repeatable)"
    ),
):
    """Run a task against one or more models."""
    for p in plugin:
        load_plugin(p)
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


@app.command()
def robustness(
    original_task: str = typer.Argument("gsm_symbolic_original"),
    variant_task: str = typer.Argument("gsm_symbolic_variant"),
    db: str = typer.Option(DEFAULT_DB, help="SQLite file"),
):
    """Accuracy drop from original questions to perturbed variants, per model (paired)."""
    df = load_results(db)
    originals = set(df[df.task == original_task].model)
    models = sorted(originals & set(df[df.task == variant_task].model))
    if not models:
        typer.echo(f"No model has results on both {original_task} and {variant_task}.")
        raise typer.Exit(1)
    for m in models:
        d, lo, hi, n = paired_task_diff(df, m, original_task, variant_task)
        verdict = "significant drop" if lo > 0 else "no significant drop"
        typer.echo(f"{m}: original minus variant {d:+.3f} "
                   f"(95% CI {lo:+.3f} to {hi:+.3f}, n={n}) -> {verdict}")


@app.command()
def dashboard():
    """Open the results dashboard in your browser (reads evalkit.db in this folder)."""
    import subprocess
    import sys
    from pathlib import Path

    try:
        import streamlit  # noqa: F401
    except ImportError:
        typer.echo('The dashboard needs Streamlit: pip install "llm-evalkit[dashboard]"')
        raise typer.Exit(1) from None
    app_file = Path(__file__).with_name("dashboard.py")
    raise typer.Exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app_file)]))


@app.command()
def scorers(
    plugin: list[str] = typer.Option([], "--plugin", "-p", help="Also load these plugins"),
):
    """List registered scorers (built-in plus any loaded plugins)."""
    for p in plugin:
        load_plugin(p)
    for sc in list_scorers():
        judge = "  (needs --judge)" if sc.needs_judge else ""
        typer.echo(f"{sc.name}{judge}")


@app.command("label-export")
def label_export(
    task: str,
    out: str = typer.Option("labels.csv", help="CSV to write for hand-labelling"),
    n: int = typer.Option(50, help="Number of responses to sample"),
    seed: int = typer.Option(0),
    db: str = typer.Option(DEFAULT_DB, help="SQLite file"),
):
    """Export judge-scored responses for hand labelling (fill in human_correct with 1/0)."""
    df = load_results(db)
    d = df[df.task == task]
    if d.empty:
        typer.echo(f"No scored results for task '{task}'.")
        raise typer.Exit(1)
    d = d.sample(n=min(n, len(d)), random_state=seed)
    d = d.rename(columns={"correct": "judge_correct"}).assign(human_correct="")
    cols = ["task", "model", "sample_id", "prompt", "response", "target",
            "human_correct", "judge_correct"]
    d[cols].to_csv(out, index=False, encoding="utf-8-sig")
    typer.echo(f"Wrote {len(d)} rows to {out}. Fill human_correct (1/0) without looking "
               "at judge_correct, then run: evalkit judge-agreement " + out)


@app.command("judge-agreement")
def judge_agreement_cmd(labels: str = typer.Argument("labels.csv")):
    """How often the LLM judge agrees with your hand labels (agreement + Cohen's kappa)."""
    import pandas as pd

    r = judge_agreement(pd.read_csv(labels, encoding="utf-8-sig"))
    typer.echo(f"n={r['n']}  agreement {r['agreement']:.3f} "
               f"(95% CI {r['ci_low']:.3f} to {r['ci_high']:.3f})  "
               f"Cohen's kappa {r['cohen_kappa']:.3f}")
    typer.echo(f"judge said correct, you said wrong: {r['judge_yes_human_no']}  |  "
               f"judge said wrong, you said correct: {r['judge_no_human_yes']}")


if __name__ == "__main__":
    app()
