from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SourceReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(..., min_length=1)
    source_filename: str = Field(..., min_length=1)
    page_number: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    similarity: float = Field(..., ge=0.0, le=1.0)
    text: str = Field(..., min_length=1)


class LessonSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_ids: List[str] = Field(default_factory=list)
    heading: str = Field(..., min_length=1)
    explanation: str = Field(..., min_length=1)
    example: str = Field(..., min_length=1)


class LessonExercise(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1)
    hint: str = Field(..., min_length=1)


class LessonGrounding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_fingerprint: str = Field(..., min_length=1)
    source_filename: str = Field(..., min_length=1)
    retrieval_query: str = Field(..., min_length=1)
    sources: List[SourceReference] = Field(..., min_length=1)


class LessonContent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lesson_number: int = Field(..., ge=1)
    title: str = Field(..., min_length=1)
    introduction: str = Field(..., min_length=1)
    sections: List[LessonSection] = Field(..., min_length=1)
    summary: str = Field(..., min_length=1)
    exercises: List[LessonExercise] = Field(..., min_length=2)
    grounding: Optional[LessonGrounding] = None

    @model_validator(mode="before")
    @classmethod
    def _ensure_minimum_exercises_before(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        payload = dict(data)
        raw_title = payload.get("title")
        title = (
            raw_title.strip()
            if isinstance(raw_title, str) and raw_title.strip()
            else "this lesson"
        )

        raw_exercises = payload.get("exercises")
        items: List[Dict[str, str]] = []

        if isinstance(raw_exercises, list):
            for entry in raw_exercises:
                if isinstance(entry, LessonExercise):
                    q = entry.question.strip()
                    h = entry.hint.strip()
                    if q:
                        items.append(
                            {
                                "question": q,
                                "hint": h or "Review the lesson explanation and reference material.",
                            }
                        )
                elif isinstance(entry, dict):
                    q = str(entry.get("question") or "").strip()
                    h = str(entry.get("hint") or "").strip()
                    if q:
                        items.append(
                            {
                                "question": q,
                                "hint": h or "Review the lesson explanation and reference material.",
                            }
                        )

        fallbacks = [
            {
                "question": f"Summarize the core concept of '{title}' and explain how it works.",
                "hint": "Revisit the main explanation and key points covered in the lesson.",
            },
            {
                "question": f"Give a practical example applying '{title}' to a realistic scenario.",
                "hint": "Look at the examples in the lesson sections for a similar structure.",
            },
        ]

        idx = 0
        while len(items) < 2 and idx < len(fallbacks):
            items.append(fallbacks[idx])
            idx += 1

        payload["exercises"] = items
        return payload

    @model_validator(mode="after")
    def _validate_grounding_citations(self) -> "LessonContent":
        if self.grounding is not None:
            allowed_ids = {src.chunk_id for src in self.grounding.sources}
            for sec in self.sections:
                for sid in sec.source_ids:
                    if sid not in allowed_ids:
                        raise ValueError(
                            f"Section '{sec.heading}' cites unknown source_id '{sid}'."
                        )
        return self


def validate_lesson(
    payload: Dict[str, Any],
    expected_lesson_number: Optional[int] = None,
    expected_title: Optional[str] = None,
    allowed_sources: Optional[List[SourceReference]] = None,
    expected_fingerprint: Optional[str] = None,
) -> LessonContent:
    data = dict(payload)

    if expected_lesson_number is not None and "lesson_number" not in data:
        data["lesson_number"] = expected_lesson_number

    if expected_title is not None and not str(data.get("title") or "").strip():
        data["title"] = expected_title

    lesson = LessonContent.model_validate(data)

    if expected_lesson_number is not None and lesson.lesson_number != expected_lesson_number:
        raise ValueError(
            f"Expected lesson_number {expected_lesson_number}, got {lesson.lesson_number}."
        )

    if (
        expected_title is not None
        and lesson.title.strip().lower() != expected_title.strip().lower()
    ):
        raise ValueError(
            f"Expected lesson title '{expected_title}', got '{lesson.title}'."
        )

    if lesson.grounding is not None:
        if (
            expected_fingerprint is not None
            and lesson.grounding.document_fingerprint != expected_fingerprint
        ):
            raise ValueError("Grounding document fingerprint mismatch.")

        if allowed_sources is not None:
            allowed_map = {s.chunk_id: s for s in allowed_sources}
            for src in lesson.grounding.sources:
                if src.chunk_id not in allowed_map:
                    raise ValueError(
                        f"Grounding source '{src.chunk_id}' is not in allowed sources."
                    )

    return lesson
