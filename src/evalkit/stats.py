"""Accuracy with bootstrap confidence intervals, and paired model comparison."""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .models import DEFAULT_DB

COLUMNS = ["task", "model", "sample_id", "prompt", "response", "target", "correct"]


def load_results(db_path: str = DEFAULT_DB, include_failed: bool = False) -> pd.DataFrame:
    if not Path(db_path).exists():
        return pd.DataFrame(columns=COLUMNS)
    with sqlite3.connect(db_path) as db:
        exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='results'"
        ).fetchone()
        if not exists:
            return pd.DataFrame(columns=COLUMNS)
        where = "" if include_failed else " WHERE correct IS NOT NULL"
        return pd.read_sql("SELECT * FROM results" + where, db)


def bootstrap_ci(values, n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (n, len(values))).mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (task, model), g in df.groupby(["task", "model"]):
        acc, lo, hi = bootstrap_ci(g["correct"])
        rows.append({"task": task, "model": model, "n": len(g),
                     "accuracy": round(acc, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
    return pd.DataFrame(rows, columns=["task", "model", "n", "accuracy", "ci_low", "ci_high"])


def _scores(df: pd.DataFrame, task: str, model: str) -> pd.Series:
    return df[(df.task == task) & (df.model == model)].set_index("sample_id")["correct"]


def paired_diff(df: pd.DataFrame, task: str, model_a: str, model_b: str):
    """Mean accuracy difference A - B on the samples both models answered, with a 95% CI.

    Returns (diff, ci_low, ci_high, n_shared).
    """
    a, b = _scores(df, task, model_a), _scores(df, task, model_b)
    both = a.index.intersection(b.index)
    d, lo, hi = bootstrap_ci((a[both] - b[both]).to_numpy())
    return d, lo, hi, len(both)


def paired_task_diff(df: pd.DataFrame, model: str, task_a: str, task_b: str):
    """Accuracy of one model on task A minus task B, paired on shared sample ids.

    Used for robustness: original questions (A) vs perturbed variants (B) with the same ids.
    Returns (diff, ci_low, ci_high, n_shared).
    """
    a, b = _scores(df, task_a, model), _scores(df, task_b, model)
    both = a.index.intersection(b.index)
    d, lo, hi = bootstrap_ci((a[both] - b[both]).to_numpy())
    return d, lo, hi, len(both)


def judge_agreement(labels: pd.DataFrame) -> dict:
    """Agreement between judge verdicts and hand labels (columns judge_correct, human_correct)."""
    lab = labels.dropna(subset=["human_correct"])
    j = lab["judge_correct"].astype(int).to_numpy()
    h = lab["human_correct"].astype(int).to_numpy()
    if len(h) == 0:
        raise ValueError("No hand labels found: fill the human_correct column with 1 or 0.")
    agree = (j == h).astype(float)
    acc, lo, hi = bootstrap_ci(agree)
    p_yes = j.mean() * h.mean() + (1 - j.mean()) * (1 - h.mean())  # chance agreement
    kappa = (acc - p_yes) / (1 - p_yes) if p_yes < 1 else float("nan")
    return {
        "n": len(h), "agreement": acc, "ci_low": lo, "ci_high": hi, "cohen_kappa": kappa,
        "judge_yes_human_no": int(((j == 1) & (h == 0)).sum()),
        "judge_no_human_yes": int(((j == 0) & (h == 1)).sum()),
    }
