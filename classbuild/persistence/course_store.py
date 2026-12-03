import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from pydantic import ValidationError

from .saved_course import COURSE_ID_PATTERN, SCHEMA_VERSION, SavedCourse

DEFAULT_SAVE_DIR = "saved_courses"
SAVE_DIR_ENV = "MINICLASSBUILD_SAVE_DIR"
MAX_COURSE_FILE_BYTES = 2 * 1024 * 1024


class CourseStorageError(Exception):
    pass


class InvalidCourseIdError(CourseStorageError):
    pass


class CourseNotFoundError(CourseStorageError):
    pass


class CourseFileTooLargeError(CourseStorageError):
    pass


class CorruptedCourseFileError(CourseStorageError):
    pass


class UnsupportedSchemaVersionError(CourseStorageError):
    pass


@dataclass(frozen=True)
class SavedCourseSummary:
    course_id: str
    title: str
    topic: str
    difficulty: str
    lessons_count: int
    total_outline_lessons: int
    quizzes_count: int
    pdf_based: bool
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class CourseListing:
    courses: List[SavedCourseSummary]
    warnings: List[str]


class CourseStore:
    def __init__(
        self,
        directory: Optional[str | Path] = None,
        max_bytes: int = MAX_COURSE_FILE_BYTES,
    ):
        raw_dir = directory if directory is not None else os.getenv(SAVE_DIR_ENV) or DEFAULT_SAVE_DIR
        self.directory = Path(raw_dir).resolve()
        self.max_bytes = max_bytes

    def ensure_directory(self) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        return self.directory

    def path_for(self, course_id: str) -> Path:
        if not isinstance(course_id, str) or not COURSE_ID_PATTERN.match(course_id):
            raise InvalidCourseIdError(
                f"Invalid course ID '{course_id}'. Expected 32 lowercase hexadecimal characters."
            )
        target = (self.directory / f"course-{course_id}.json").resolve()
        if target.parent != self.directory:
            raise InvalidCourseIdError("Resolved course path escapes the storage directory.")
        return target

    def save(self, course: SavedCourse) -> Path:
        validated = SavedCourse.model_validate(course.model_dump(mode="json"))
        target_path = self.path_for(validated.course_id)
        self.ensure_directory()

        serialized = json.dumps(validated.model_dump(mode="json"), indent=2, ensure_ascii=False)
        raw_bytes = serialized.encode("utf-8")
        if len(raw_bytes) > self.max_bytes:
            raise CourseFileTooLargeError(
                f"Course payload ({len(raw_bytes)} bytes) exceeds limit ({self.max_bytes} bytes)."
            )

        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_course_", suffix=".json", dir=str(self.directory))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(raw_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(str(tmp_path), str(target_path))
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

        return target_path

    def load(self, course_id: str) -> SavedCourse:
        target_path = self.path_for(course_id)
        if not target_path.exists() or not target_path.is_file():
            raise CourseNotFoundError(f"Saved course '{course_id}' was not found.")

        file_size = target_path.stat().st_size
        if file_size > self.max_bytes:
            raise CourseFileTooLargeError(
                f"Saved course file exceeds maximum size ({self.max_bytes} bytes)."
            )

        try:
            raw_text = target_path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CorruptedCourseFileError(f"Unable to read or parse course JSON: {exc}") from exc

        if not isinstance(data, dict):
            raise CorruptedCourseFileError("Saved course JSON root must be an object.")

        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(
                f"Unsupported schema_version '{version}' (expected {SCHEMA_VERSION})."
            )

        try:
            course = SavedCourse.model_validate(data)
        except ValidationError as exc:
            raise CorruptedCourseFileError(f"Saved course failed validation: {exc}") from exc

        if course.course_id != course_id:
            raise CorruptedCourseFileError(
                f"Course ID inside file ('{course.course_id}') does not match filename ID ('{course_id}')."
            )

        return course

    def list_courses(self) -> CourseListing:
        if not self.directory.exists():
            return CourseListing(courses=[], warnings=[])

        summaries: List[SavedCourseSummary] = []
        warnings: List[str] = []

        for entry in sorted(self.directory.iterdir()):
            if not entry.is_file():
                continue
            name = entry.name
            if name.startswith(".") or name.endswith(".tmp") or not name.startswith("course-") or not name.endswith(".json"):
                continue

            cid = name[len("course-") : -len(".json")]
            try:
                course = self.load(cid)
                quiz_total = sum(len(qs) for qs in course.quizzes.values())
                summaries.append(
                    SavedCourseSummary(
                        course_id=course.course_id,
                        title=course.outline.course_title,
                        topic=course.topic,
                        difficulty=course.difficulty,
                        lessons_count=len(course.lessons),
                        total_outline_lessons=len(course.outline.lessons),
                        quizzes_count=quiz_total,
                        pdf_based=course.source_document is not None,
                        created_at=course.created_at,
                        updated_at=course.updated_at,
                    )
                )
            except CourseStorageError as exc:
                warnings.append(f"{name}: {exc}")

        summaries.sort(key=lambda s: s.updated_at, reverse=True)
        return CourseListing(courses=summaries, warnings=warnings)
