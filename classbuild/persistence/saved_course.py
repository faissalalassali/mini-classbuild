import hashlib
import json
import re
import secrets
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator

from ..models.course import CourseOutline
from ..models.lesson import LessonContent
from ..models.quiz import Question

SCHEMA_VERSION = 1
APP_NAME = "Mini ClassBuild"
COURSE_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_course_id() -> str:
    return secrets.token_hex(16)


class SourceDocument(BaseModel):
    filename: str = Field(..., min_length=1)
    fingerprint: str = Field(..., min_length=1)


class SavedCourse(BaseModel):
    schema_version: int = Field(default=SCHEMA_VERSION)
    app: str = Field(default=APP_NAME)
    course_id: str = Field(..., pattern=r"^[0-9a-f]{32}$")
    created_at: str = Field(..., min_length=1)
    updated_at: str = Field(..., min_length=1)
    topic: str = Field(..., min_length=1)
    difficulty: str = Field(default="Intermediate")
    outline: CourseOutline
    lessons: List[LessonContent] = Field(default_factory=list)
    quizzes: Dict[str, List[Question]] = Field(default_factory=dict)
    source_document: Optional[SourceDocument] = None
    selected_lesson: Optional[int] = None

    @model_validator(mode="after")
    def check_consistency(self) -> "SavedCourse":
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema_version: {self.schema_version}")

        outline_numbers = [idx + 1 for idx, _ in enumerate(self.outline.lessons)]
        seen_lesson_nums = set()
        for lesson in self.lessons:
            if lesson.lesson_number in seen_lesson_nums:
                raise ValueError(f"Duplicate lesson_number {lesson.lesson_number} in saved lessons.")
            seen_lesson_nums.add(lesson.lesson_number)
            if lesson.lesson_number not in outline_numbers:
                raise ValueError(
                    f"Saved lesson {lesson.lesson_number} does not match outline lesson numbers."
                )

            if lesson.grounding is not None:
                if self.source_document is None:
                    raise ValueError(
                        f"Grounded lesson {lesson.lesson_number} requires source_document metadata."
                    )
                if lesson.grounding.document_fingerprint != self.source_document.fingerprint:
                    raise ValueError(
                        f"Lesson {lesson.lesson_number} fingerprint does not match source_document."
                    )

        for key in self.quizzes.keys():
            try:
                lesson_num = int(key)
            except ValueError as exc:
                raise ValueError(f"Invalid quiz lesson key '{key}'.") from exc
            if lesson_num not in outline_numbers:
                raise ValueError(f"Quiz references non-existent lesson {lesson_num}.")

        if self.selected_lesson is not None and self.selected_lesson not in outline_numbers:
            raise ValueError(f"selected_lesson {self.selected_lesson} is not in outline.")

        return self

    def lessons_by_number(self) -> Dict[int, LessonContent]:
        return {lesson.lesson_number: lesson for lesson in self.lessons}

    def quizzes_by_number(self) -> Dict[int, List[Question]]:
        result: Dict[int, List[Question]] = {}
        for key, q_list in self.quizzes.items():
            result[int(key)] = list(q_list)
        return result

    def content_hash(self) -> str:
        payload = {
            "schema_version": self.schema_version,
            "app": self.app,
            "topic": self.topic,
            "difficulty": self.difficulty,
            "outline": self.outline.model_dump(mode="json"),
            "lessons": [item.model_dump(mode="json") for item in self.lessons],
            "quizzes": {
                str(k): [q.model_dump(mode="json") for q in v]
                for k, v in sorted(self.quizzes.items(), key=lambda kv: int(kv[0]))
            },
            "source_document": self.source_document.model_dump(mode="json") if self.source_document else None,
            "selected_lesson": self.selected_lesson,
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_saved_course(
    *,
    course_id: Optional[str] = None,
    topic: str,
    difficulty: str = "Intermediate",
    outline: CourseOutline | Dict[str, Any],
    lessons: Dict[int, LessonContent | Dict[str, Any]] | List[LessonContent | Dict[str, Any]],
    quizzes: Dict[int | str, List[Question | Dict[str, Any]]],
    created_at: Optional[str] = None,
    updated_at: Optional[str] = None,
    selected_lesson: Optional[int] = None,
    source_document: Optional[SourceDocument | Dict[str, Any]] = None,
) -> SavedCourse:
    cid = course_id or new_course_id()
    now_iso = _utc_now_iso()
    created = created_at or now_iso
    updated = updated_at or now_iso

    outline_obj = outline if isinstance(outline, CourseOutline) else CourseOutline.model_validate(outline)

    raw_lessons = lessons.values() if isinstance(lessons, dict) else lessons
    lesson_objs: List[LessonContent] = []
    for item in raw_lessons:
        lesson_objs.append(item if isinstance(item, LessonContent) else LessonContent.model_validate(item))
    lesson_objs.sort(key=lambda l: l.lesson_number)

    normalized_quizzes: Dict[str, List[Question]] = {}
    for raw_key, q_items in (quizzes or {}).items():
        key_str = str(int(raw_key))
        parsed_qs: List[Question] = []
        for q in q_items or []:
            parsed_qs.append(q if isinstance(q, Question) else Question.model_validate(q))
        normalized_quizzes[key_str] = parsed_qs

    derived_doc: Optional[SourceDocument] = None
    if isinstance(source_document, SourceDocument):
        derived_doc = source_document
    elif isinstance(source_document, dict):
        derived_doc = SourceDocument.model_validate(source_document)
    else:
        for lesson_obj in lesson_objs:
            if lesson_obj.grounding is not None:
                derived_doc = SourceDocument(
                    filename=lesson_obj.grounding.source_filename,
                    fingerprint=lesson_obj.grounding.document_fingerprint,
                )
                break

    return SavedCourse(
        schema_version=SCHEMA_VERSION,
        app=APP_NAME,
        course_id=cid,
        created_at=created,
        updated_at=updated,
        topic=topic.strip() or outline_obj.course_title,
        difficulty=difficulty or outline_obj.difficulty_level,
        outline=outline_obj,
        lessons=lesson_objs,
        quizzes=normalized_quizzes,
        source_document=derived_doc,
        selected_lesson=selected_lesson,
    )
