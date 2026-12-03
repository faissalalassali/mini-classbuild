import os
from dataclasses import dataclass

DEFAULT_MAX_RETRIES = 1
MIN_ALLOWED_RETRIES = 0
MAX_ALLOWED_RETRIES = 3


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None
    groq_model: str
    max_retries: int = DEFAULT_MAX_RETRIES


def _parse_max_retries(raw_value: str | None) -> int:
    if raw_value is None or not raw_value.strip():
        return DEFAULT_MAX_RETRIES
    try:
        parsed = int(raw_value.strip())
    except ValueError:
        return DEFAULT_MAX_RETRIES
    return max(MIN_ALLOWED_RETRIES, min(MAX_ALLOWED_RETRIES, parsed))


def get_settings() -> Settings:
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        max_retries=_parse_max_retries(os.getenv("GROQ_MAX_RETRIES")),
    )
