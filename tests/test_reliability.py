import json
import os
import unittest
from unittest import mock

import httpx
import numpy as np
from pydantic import ValidationError

from classbuild.config import get_settings
from classbuild.llm.groq_client import GroqClient, redact_secrets
from classbuild.models.course import CourseOutline
from classbuild.rag.models import DocumentChunk, ProcessedDocument
from classbuild.rag.retriever import DocumentIndex, SearchResult
from classbuild.services.grounded_lesson_generator import GroundedLessonGenerator


class ReliabilityTests(unittest.TestCase):
    def test_duplicate_lesson_titles_rejected_case_and_spacing_insensitive(self):
        with self.assertRaises(ValidationError) as ctx:
            CourseOutline(
                course_title="Python Basics",
                difficulty_level="Beginner",
                lessons=[
                    {"title": "Variables and Types", "objective": "Obj 1"},
                    {"title": "  variables   AND types ", "objective": "Obj 2"},
                ],
            )
        self.assertIn("Lesson titles must be different", str(ctx.exception))

    def test_uncited_page_mention_rejected_in_grounded_lesson(self):
        doc = ProcessedDocument(
            filename="notes.pdf",
            fingerprint="fp_123",
            num_pages=5,
            chunks=[
                DocumentChunk(
                    chunk_id="c1",
                    source_filename="notes.pdf",
                    page_number=2,
                    chunk_index=0,
                    text="Variables store values in memory.",
                )
            ],
        )
        index = DocumentIndex(
            document_fingerprint="fp_123",
            source_filename="notes.pdf",
            chunk_ids=["c1"],
            embeddings=np.array([[1.0, 0.0]], dtype=np.float32),
        )

        class FakeCompletions:
            def create(self, **kwargs):
                payload = {
                    "lesson_number": 1,
                    "title": "Variables",
                    "introduction": "See page 9 for extra details.",
                    "sections": [
                        {
                            "source_ids": ["c1"],
                            "heading": "Basics",
                            "explanation": "Explained on p. 2.",
                            "example": "x = 1",
                        },
                        {
                            "source_ids": ["c1"],
                            "heading": "Usage",
                            "explanation": "Reassigning variables.",
                            "example": "x = 2",
                        },
                    ],
                    "summary": "Summary of variables.",
                    "exercises": [
                        {"question": "Q1?", "hint": "H1"},
                        {"question": "Q2?", "hint": "H2"},
                    ],
                    "evidence_relevant": True,
                }
                msg = type("Msg", (), {"content": json.dumps(payload)})()
                choice = type("Choice", (), {"message": msg})()
                return type("Resp", (), {"choices": [choice]})()

        class FakeChat:
            completions = FakeCompletions()

        class FakeGroq:
            chat = FakeChat()

        class FakeEmbedder:
            def embed_query(self, q):
                return np.array([1.0, 0.0], dtype=np.float32)

        gen = GroundedLessonGenerator(
            client=FakeGroq(),
            embedding_service=FakeEmbedder(),
            min_similarity=0.1,
        )
        outline = {
            "course_title": "Python",
            "lessons": [{"number": 1, "title": "Variables", "objective": "Learn variables"}],
        }
        fake_hit = SearchResult(
            chunk_id="c1",
            source_filename="notes.pdf",
            page_number=2,
            chunk_index=0,
            score=0.9,
            text="Variables store values in memory.",
        )
        with mock.patch.object(gen, "retrieve", return_value=[fake_hit]):
            with self.assertRaises(ValueError) as ctx:
                gen.generate_lesson(outline, 1, doc, index)
        self.assertIn("page 9", str(ctx.exception))

    def test_redact_secrets_masks_groq_keys(self):
        secret = "gsk_testSecretKey1234567890"
        msg = f"Authentication failed with key {secret} on endpoint"
        redacted = redact_secrets(msg)
        self.assertNotIn(secret, redacted)
        self.assertIn("[redacted]", redacted)

    def test_sdk_retries_bounded_by_max_retries_and_clamped(self):
        attempts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(
                503,
                json={"error": {"message": "Temporary overload with gsk_leaked_token_999"}},
            )

        transport = httpx.MockTransport(handler)
        http_client = httpx.Client(transport=transport)

        with mock.patch.dict(os.environ, {"GROQ_MAX_RETRIES": "99"}, clear=False):
            settings = get_settings()
            self.assertEqual(settings.max_retries, 3)

        client = GroqClient(
            api_key="gsk_leaked_token_999",
            max_retries=1,
            http_client=http_client,
        )
        with self.assertRaises(RuntimeError) as ctx:
            client.chat([{"role": "user", "content": "hi"}])

        self.assertEqual(attempts, 2)
        self.assertNotIn("gsk_leaked_token_999", str(ctx.exception))
        self.assertIn("[redacted]", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
