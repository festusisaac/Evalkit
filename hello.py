"""Setup smoke test: uv run hello.py  (both models should answer 51)."""

from dotenv import load_dotenv
from litellm import completion

load_dotenv()

MODELS = ["gemini/gemini-2.5-flash", "groq/llama-3.3-70b-versatile"]
PROMPT = "What is 17 * 3? Answer with a number only."

for model in MODELS:
    try:
        r = completion(model=model, messages=[{"role": "user", "content": PROMPT}])
        print(f"{model} -> {r.choices[0].message.content}")
    except Exception as e:  # missing key, renamed model, quota...
        print(f"{model} -> FAILED: {type(e).__name__}: {e}")
