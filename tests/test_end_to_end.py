import json
import tempfile
import unittest
from unittest import mock

import numpy as np

from classbuild.export import course_filename, course_to_markdown
from classbuild.models.course import CourseOutline
from classbuild.models.quiz import Question
from classbuild.persistence import CourseStore, build_saved_course
from classbuild.rag.models import DocumentChunk, ProcessedDocument
from classbuild.rag.retriever import DocumentIndex, SearchResult
from classbuild.services.grounded_lesson_generator import GroundedLessonGenerator
from classbuild.services.lesson_chat import LessonChatService, LessonChatState


class EndToEndWorkflowTests(unittest.TestCase):
    def test_full_student_workflow_offline_with_fakes(self):
        outline = CourseOutline(
            course_title="Python Data Structures",
            difficulty_level="Beginner",
            lessons=[
                {"title": "Lists", "objective": "Work with Python lists"},
                {"title": "Dictionaries", "objective": "Map keys to values"},
            ],
        )
        self.assertEqual(len(outline.lessons), 2)

        outline_payload = {
            "course_title": outline.course_title,
            "difficulty_level": outline.difficulty_level,
            "lessons": [
                {"number": idx + 1, "title": item.title, "objective": item.objective}
                for idx, item in enumerate(outline.lessons)
            ],
        }

        doc = ProcessedDocument(
            filename="ds_notes.pdf",
            fingerprint="fp_ds_001",
            num_pages=4,
            chunks=[
                DocumentChunk(
                    chunk_id="chunk_1",
                    source_filename="ds_notes.pdf",
                    page_number=1,
                    chunk_index=0,
                    text="Lists are ordered mutable sequences in Python.",
                ),
                DocumentChunk(
                    chunk_id="chunk_2",
                    source_filename="ds_notes.pdf",
                    page_number=2,
                    chunk_index=1,
                    text="Dictionaries store key-value pairs for fast lookup.",
                ),
            ],
        )
        index = DocumentIndex(
            document_fingerprint="fp_ds_001",
            source_filename="ds_notes.pdf",
            chunk_ids=["chunk_1", "chunk_2"],
            embeddings=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        )

        class FakeCompletions:
            def create(self, **kwargs):
                payload = {
                    "lesson_number": 1,
                    "title": "Lists",
                    "introduction": "Lists hold ordered items.",
                    "sections": [
                        {
                            "source_ids": ["chunk_1"],
                            "heading": "Mutability",
                            "explanation": "Elements can be modified in place.",
                            "example": "items = [1, 2]; items.append(3)",
                        },
                        {
                            "source_ids": ["chunk_1"],
                            "heading": "Indexing",
                            "explanation": "Zero-based indexing accesses elements.",
                            "example": "items[0]",
                        },
                    ],
                    "summary": "Lists are versatile ordered collections.",
                    "exercises": [
                        {"question": "How do you append an item?", "hint": "Use .append()"},
                        {"question": "What is the first index?", "hint": "Starts at 0"},
                    ],
                    "evidence_relevant": True,
                }
                msg = type("Msg", (), {"content": json.dumps(payload)})()
                choice = type("Choice", (), {"message": msg})()
                return type("Resp", (), {"choices": [choice]})()

        class FakeChat:
            completions = FakeCompletions()

        class FakeGroqClient:
            chat = FakeChat()

        class FakeEmbedder:
            def embed_query(self, q):
                return np.array([1.0, 0.0], dtype=np.float32)

        gen = GroundedLessonGenerator(
            client=FakeGroqClient(),
            embedding_service=FakeEmbedder(),
            min_similarity=0.1,
        )
        hit = SearchResult(
            chunk_id="chunk_1",
            source_filename="ds_notes.pdf",
            page_number=1,
            chunk_index=0,
            score=0.95,
            text="Lists are ordered mutable sequences in Python.",
        )
        with mock.patch.object(gen, "retrieve", return_value=[hit]):
            lesson_1 = gen.generate_lesson(
                outline_payload,
                1,
                doc,
                index,
            )

        self.assertEqual(lesson_1.lesson_number, 1)
        self.assertIsNotNone(lesson_1.grounding)
        self.assertEqual(lesson_1.grounding.sources[0].page_number, 1)

        questions = [
            Question(
                question="Which method adds an element to the end of a list?",
                options=["append()", "push()", "add()", "insert_end()"],
                correct_answer=0,
                explanation="append() adds a single item to the end of a list.",
            )
        ]
        self.assertEqual(0, questions[0].correct_answer)

        chat_state = LessonChatState()
        session = chat_state.get_or_create_session(
            lesson_number=1,
            lesson_title="Lists",
            document_fingerprint=doc.fingerprint,
            course_title=outline.course_title,
        )

        class FakeChatGroq:
            def chat(self, messages, temperature=0.3):
                return "Lists are mutable, so you can append or update elements."

        chat_svc = LessonChatService(
            client=FakeChatGroq(),
            embedding_service=FakeEmbedder(),
        )
        reply_1 = chat_svc.ask(session=session, question="Why use lists?", lesson=lesson_1)
        reply_2 = chat_svc.ask(session=session, question="Give a short example.", lesson=lesson_1)

        self.assertTrue(len(reply_1.content) > 0)
        self.assertTrue(len(reply_2.content) > 0)
        self.assertEqual(len(session.messages), 4)

        with tempfile.TemporaryDirectory() as tmpdir:
            store = CourseStore(directory=tmpdir)
            saved = build_saved_course(
                topic="Python Data Structures",
                difficulty="Beginner",
                outline=outline,
                lessons=[lesson_1],
                quizzes={1: questions},
                selected_lesson=1,
            )
            file_path = store.save(saved)
            raw_json = file_path.read_text(encoding="utf-8")
            self.assertNotIn("gsk_", raw_json)
            self.assertNotIn("Why use lists?", raw_json)
            self.assertNotIn("embeddings", raw_json)

            reloaded = store.load(saved.course_id)
            self.assertEqual(reloaded.content_hash(), saved.content_hash())

            md_output = course_to_markdown(
                reloaded.outline,
                reloaded.topic,
                reloaded.lessons_by_number(),
                reloaded.quizzes_by_number(),
            )
            self.assertIn("# Python Data Structures", md_output)
            self.assertIn("## Answer Key", md_output)
            self.assertEqual(course_filename(reloaded.outline.course_title), "python-data-structures.md")


if __name__ == "__main__":
    unittest.main()
