"""The one place that talks to LLMs.

Every call goes through a SQLite cache, a per-client requests-per-minute throttle,
a concurrency cap, and exponential backoff on transient errors.
"""

import asyncio
import hashlib
import json
import sqlite3

import litellm
from litellm import acompletion
from litellm.exceptions import (
    APIConnectionError,
    InternalServerError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

litellm.suppress_debug_info = True
# Some newer models (e.g. Gemini 3.x) reject `temperature`; drop unsupported params
# instead of failing. Those models then run at their default sampling settings.
litellm.drop_params = True

DEFAULT_DB = "evalkit.db"
TRANSIENT_ERRORS = (
    RateLimitError,
    APIConnectionError,
    ServiceUnavailableError,
    InternalServerError,
    Timeout,
)


class Cache:
    """Response cache keyed on (model, messages, temperature). Also owns the DB connection."""

    def __init__(self, path: str = DEFAULT_DB):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, response TEXT)")
        self.db.commit()

    @staticmethod
    def key(model: str, messages: list[dict], temperature: float) -> str:
        raw = json.dumps([model, messages, temperature], sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, k: str) -> str | None:
        row = self.db.execute("SELECT response FROM cache WHERE key=?", (k,)).fetchone()
        return row[0] if row else None

    def set(self, k: str, v: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (k, v))
        self.db.commit()

    def close(self) -> None:
        self.db.close()


class ModelClient:
    def __init__(
        self,
        model: str,
        rpm: int = 20,
        cache: Cache | None = None,
        max_concurrency: int = 4,
        timeout: float = 120,
    ):
        self.model = model
        self.cache = cache or Cache()
        self.sem = asyncio.Semaphore(max_concurrency)
        self.interval = 60 / rpm  # seconds between request starts
        self.timeout = timeout
        self.lock = asyncio.Lock()
        self.last = 0.0
        self.api_calls = 0  # real (non-cached) calls made, useful for budgeting

    async def _throttle(self) -> None:
        async with self.lock:
            loop = asyncio.get_running_loop()
            wait = self.last + self.interval - loop.time()
            if wait > 0:
                await asyncio.sleep(wait)
            self.last = loop.time()

    @retry(
        retry=retry_if_exception_type(TRANSIENT_ERRORS),
        wait=wait_exponential(min=2, max=60),
        stop=stop_after_attempt(6),
        reraise=True,
    )
    async def _call(self, messages: list[dict], temperature: float) -> str:
        await self._throttle()
        self.api_calls += 1
        r = await acompletion(
            model=self.model, messages=messages, temperature=temperature, timeout=self.timeout
        )
        return r.choices[0].message.content or ""

    async def generate(self, prompt: str | list[dict], temperature: float = 0.0) -> str:
        """Send a single user prompt, or a full list of chat messages for multi-turn."""
        if isinstance(prompt, str):
            messages = [{"role": "user", "content": prompt}]
        else:
            messages = list(prompt)
        k = self.cache.key(self.model, messages, temperature)
        if (hit := self.cache.get(k)) is not None:
            return hit
        async with self.sem:
            text = await self._call(messages, temperature)
        self.cache.set(k, text)
        return text
