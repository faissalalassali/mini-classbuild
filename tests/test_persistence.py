import json
import tempfile
import unittest
from pathlib import Path

from classbuild.export import course_filename, course_to_markdown
from classbuild.models.course import CourseOutline
from classbuild.models.lesson import LessonContent, LessonGrounding, SourceReference
from classbuild.models.quiz import Question
from classbuild.persistence import (
    CourseFileTooLargeError,
    CourseStore,
    CorruptedCourseFileError,
    InvalidCourseIdError,
    SourceDocument,
    UnsupportedSchemaVersionError,
    build_saved_course,
    new_course_id,
)


def _sample_outline() -> CourseOutline:
    return CourseOutline(
        course_title="Intro to Python",
        difficulty_level="Beginner",
        lessons=[
            {"title": "Variables", "objective": "Understand variables"},
            {"title": "Loops", "objective": "Write loops"},
        ],
    )


def _sample_lesson() -> LessonContent:
    src = SourceReference(
        chunk_id="chunk-1",
        source_filename="python_guide.pdf",
        page_number=3,
        chunk_index=0,
        similarity=0.88,
        text="Variables store data values.",
    )
    return LessonContent(
        lesson_number=1,
        title="Variables",
        introduction="Intro to variables.",
        sections=[
            {
                "source_ids": ["chunk-1"],
                "heading": "Assignment",
                "explanation": "Assign values using =.",
                "example": "x = 10",
            },
            {
                "source_ids": ["chunk-1"],
                "heading": "Naming",
                "explanation": "Use descriptive names.",
                "example": "count = 5",
            },
        ],
        summary="Variables hold values.",
        exercises=[
            {"question": "What does = do?", "hint": "Assignment"},
            {"question": "Name a valid variable.", "hint": "Letters and underscores"},
        ],
        grounding=LessonGrounding(
            document_fingerprint="fp_abc",
            source_filename="python_guide.pdf",
            retrieval_query="variables",
            sources=[src],
        ),
    )


def _sample_quiz() -> list[Question]:
    return [
        Question(
            question="Which operator assigns a value?",
            options=["=", "==", "!=", "==="],
            correct_answer=0,
            explanation="The single equals sign assigns values.",
        )
    ]


class PersistenceAndExportTests(unittest.TestCase):
    def test_save_load_update_and_list_preserves_content_and_no_secrets(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = CourseStore(directory=tmpdir)
            cid = new_course_id()
            course = build_saved_course(
                course_id=cid,
                topic="Python Fundamentals",
                difficulty="Beginner",
                outline=_sample_outline(),
                lessons={1: _sample_lesson()},
                quizzes={1: _sample_quiz()},
                selected_lesson=1,
            )
            saved_path = store.save(course)
            self.assertTrue(saved_path.exists())

            raw_text = saved_path.read_text(encoding="utf-8")
            self.assertNotIn("gsk_", raw_text)
            self.assertNotIn("embeddings", raw_text)

            loaded = store.load(cid)
            self.assertEqual(loaded.course_id, cid)
            self.assertEqual(loaded.content_hash(), course.content_hash())
            self.assertEqual(loaded.source_document, SourceDocument(filename="python_guide.pdf", fingerprint="fp_abc"))

            listing = store.list_courses()
            self.assertEqual(len(listing.courses), 1)
            self.assertEqual(listing.courses[0].title, "Intro to Python")
            self.assertTrue(listing.courses[0].pdf_based)

    def test_rejects_traversal_corrupted_schema_and_size_limit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = CourseStore(directory=tmpdir)
            with self.assertRaises(InvalidCourseIdError):
                store.path_for("../../etc/passwd")

            bad_cid = new_course_id()
            bad_file = Path(tmpdir) / f"course-{bad_cid}.json"
            bad_file.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(CorruptedCourseFileError):
                store.load(bad_cid)

            v2_cid = new_course_id()
            v2_course = build_saved_course(
                course_id=v2_cid,
                topic="Topic",
                outline=_sample_outline(),
                lessons={},
                quizzes={},
            )
            v2_dict = v2_course.model_dump(mode="json")
            v2_dict["schema_version"] = 99
            (Path(tmpdir) / f"course-{v2_cid}.json").write_text(json.dumps(v2_dict), encoding="utf-8")
            with self.assertRaises(UnsupportedSchemaVersionError):
                store.load(v2_cid)

            small_store = CourseStore(directory=tmpdir, max_bytes=120)
            big_course = build_saved_course(
                topic="Topic",
                outline=_sample_outline(),
                lessons={1: _sample_lesson()},
                quizzes={},
            )
            with self.assertRaises(CourseFileTooLargeError):
                small_store.save(big_course)

    def test_markdown_export_includes_outline_lessons_sources_and_answer_key(self):
        md = course_to_markdown(
            _sample_outline(),
            "Python Fundamentals",
            {1: _sample_lesson()},
            {1: _sample_quiz()},
        )
        self.assertIn("# Intro to Python", md)
        self.assertIn("Lesson 2: Loops", md)
        self.assertIn("_Lesson content not generated yet._", md)
        self.assertIn("python_guide.pdf (p. 3, chunk-1)", md)
        self.assertIn("## Answer Key", md)
        self.assertIn("**Lesson 1, Q1:** A", md)
        self.assertEqual(course_filename("Intro to Python!"), "intro-to-python.md")


if __name__ == "__main__":
    unittest.main()
