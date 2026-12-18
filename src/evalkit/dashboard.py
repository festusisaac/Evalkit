"""Streamlit dashboard. Launch with: evalkit dashboard  (needs the [dashboard] extra)."""

import streamlit as st

from evalkit.stats import load_results, summary

st.set_page_config(page_title="EvalKit", layout="wide")
st.title("EvalKit results")

df = load_results(include_failed=True)
scored = df[df.correct.notna()]
s = summary(scored)

if s.empty:
    st.info("No results yet. Run `uv run evalkit run tasks/gsm8k.yaml -m <model>` first.")
    st.stop()

task = st.selectbox("Task", sorted(s.task.unique()))
view = s[s.task == task].sort_values("accuracy", ascending=False)
st.dataframe(view, hide_index=True)
st.bar_chart(view.set_index("model")["accuracy"])

st.subheader("Browse responses")
model = st.selectbox("Model", view.model)
only_wrong = st.checkbox("Only incorrect answers", value=False)
rows = df[(df.task == task) & (df.model == model)]
if only_wrong:
    rows = rows[rows.correct == 0]
st.dataframe(rows[["sample_id", "prompt", "response", "target", "correct"]], hide_index=True)

failed = df[(df.task == task) & df.correct.isna()]
if not failed.empty:
    st.warning(f"{len(failed)} failed calls on this task (re-run the same command to retry).")
