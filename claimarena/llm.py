"""One small door to any AI model that offers an OpenAI-style chat API.

Run  python connect_ai.py  once, or set these in your terminal. Never write them in code:
  CLAIMARENA_API_KEY, CLAIMARENA_MODEL, and CLAIMARENA_BASE_URL (only if the provider is not OpenAI)
  CLAIMARENA_THINKING is optional: none, low (default), medium or high. More thinking is slower.
"""
import json
import os
import threading
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
MAX_REPLY_TOKENS = 6000


class AIUnavailable(Exception):
    """The model could not give a usable answer. Callers fall back to the rules."""


def load_env_file() -> None:
    """Reads the private .env file, if there is one. Terminal settings win over it."""
    if ENV_FILE.exists():
        for row in ENV_FILE.read_text(encoding="utf-8").splitlines():
            name, sep, value = row.partition("=")
            if sep and name.strip().startswith("CLAIMARENA_"):
                os.environ.setdefault(name.strip(), value.strip())


class AIClient:
    def __init__(self, model: str, client, thinking: str | None = None):
        self.model, self.client, self.thinking = model, client, thinking
        self.calls = self.tokens_in = self.tokens_out = 0  # measured, not estimated
        self.last_problem = ""  # a short code such as "401", never the full message
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls) -> "AIClient | None":
        load_env_file()
        key, model = os.getenv("CLAIMARENA_API_KEY"), os.getenv("CLAIMARENA_MODEL")
        if not key or not model:
            return None
        from openai import OpenAI
        return cls(model, OpenAI(api_key=key, base_url=os.getenv("CLAIMARENA_BASE_URL") or None,
                                 timeout=60, max_retries=1),
                   os.getenv("CLAIMARENA_THINKING") or "low")

    def _send(self, messages: list[dict], **extra) -> str:
        if self.thinking:
            extra["reasoning_effort"] = self.thinking
        try:
            reply = self.client.chat.completions.create(model=self.model, messages=messages, **extra)
        except Exception as error:
            self.last_problem = str(getattr(error, "status_code", "") or type(error).__name__)
            raise AIUnavailable(str(error)) from error
        self.last_problem = ""
        usage = getattr(reply, "usage", None)
        with self._lock:
            self.calls += 1
            self.tokens_in += getattr(usage, "prompt_tokens", 0) or 0
            self.tokens_out += getattr(usage, "completion_tokens", 0) or 0
        return reply.choices[0].message.content or ""

    def check(self) -> None:
        """One tiny question, so a wrong key or model name shows up in seconds."""
        self._send([{"role": "user", "content": "Reply with the word ready."}], max_tokens=200)

    def ask(self, system: str, user: str, shape: type[T]) -> T:
        messages = [{"role": "system", "content": system +
                     "\nReply with one JSON object only, matching this schema:\n" + json.dumps(shape.model_json_schema())},
                    {"role": "user", "content": user}]
        for _ in range(2):  # one repair attempt
            text = self._send(messages, max_tokens=MAX_REPLY_TOKENS)
            try:
                return shape.model_validate_json(text[text.index("{"): text.rindex("}") + 1])
            except (ValueError, ValidationError) as error:
                messages += [{"role": "assistant", "content": text},
                             {"role": "user", "content": f"That was not valid: {str(error)[:500]}. Send corrected JSON only."}]
        raise AIUnavailable("The model did not return valid JSON.")
