from dataclasses import dataclass
from typing import List

T = "tests."


@dataclass(frozen=True)
class Scenario:
    number: int
    name: str
    category: str
    checks: str
    tests: List[str]


SCENARIOS: List[Scenario] = [
    Scenario(
        1,
        "Duplicate lesson titles rejected",
        "Outlines",
        "Rejects repeated lesson titles ignoring case and extra whitespace.",
        [T + "test_reliability.ReliabilityTests.test_duplicate_lesson_titles_rejected_case_and_spacing_insensitive"],
    ),
    Scenario(
        2,
        "Uncited page mentions rejected",
        "RAG Citations",
        "Rejects grounded lessons that mention page numbers absent from cited sources.",
        [T + "test_reliability.ReliabilityTests.test_uncited_page_mention_rejected_in_grounded_lesson"],
    ),
    Scenario(
        3,
        "API key redaction in errors",
        "Errors and Retries",
        "Redacts Groq API keys from error messages before surfacing them.",
        [T + "test_reliability.ReliabilityTests.test_redact_secrets_masks_groq_keys"],
    ),
    Scenario(
        4,
        "Bounded SDK retries",
        "Errors and Retries",
        "Clamps GROQ_MAX_RETRIES and bounds temporary failure retry attempts.",
        [T + "test_reliability.ReliabilityTests.test_sdk_retries_bounded_by_max_retries_and_clamped"],
    ),
]
