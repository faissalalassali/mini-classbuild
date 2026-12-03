import os
import re
from typing import Any, Optional

from groq import Groq

from ..config import get_settings

_GROQ_KEY_PATTERN = re.compile(r"gsk_[A-Za-z0-9_\-]+")


def redact_secrets(text: str) -> str:
    if not text:
        return text
    return _GROQ_KEY_PATTERN.sub("[redacted]", text)


class GroqClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        max_retries: Optional[int] = None,
        http_client: Optional[Any] = None,
    ):
        settings = get_settings()
        resolved_key = api_key if api_key is not None else settings.groq_api_key
        resolved_model = model or os.getenv("GROQ_MODEL") or settings.groq_model
        resolved_retries = (
            max_retries if max_retries is not None else settings.max_retries
        )
        resolved_retries = max(0, min(3, int(resolved_retries)))

        self.model = resolved_model
        self.max_retries = resolved_retries

        client_kwargs: dict[str, Any] = {"max_retries": resolved_retries}
        if resolved_key:
            client_kwargs["api_key"] = resolved_key
        if timeout_seconds is not None:
            client_kwargs["timeout"] = timeout_seconds
        if http_client is not None:
            client_kwargs["http_client"] = http_client

        self.client = Groq(**client_kwargs)

    @staticmethod
    def _error_detail(exc: Exception) -> str:
        raw = str(exc)
        body = getattr(exc, "body", None)
        if isinstance(body, dict) and "message" in body:
            raw = f"{body['message']} ({raw})" if raw else str(body["message"])
        elif body:
            raw = f"{body} ({raw})" if raw else str(body)
        return redact_secrets(raw)

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.3) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                messages=messages,
            )
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:
            raise RuntimeError(self._error_detail(exc)) from exc
