import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from groq import Groq

from ..models.lesson import LessonContent
from ..rag.embeddings import EmbeddingService
from ..rag.models import ProcessedDocument
from ..rag.retriever import DEFAULT_TOP_K, DocumentIndex, search

DEFAULT_CHAT_MODEL = "openai/gpt-oss-120b"


@dataclass
class ChatMessage:
    role: str
    content: str
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    cited_chunk_ids: List[str] = field(default_factory=list)


@dataclass
class LessonChatSession:
    lesson_number: int
    lesson_title: str
    course_title: str = ""
    document_fingerprint: Optional[str] = None
    messages: List[ChatMessage] = field(default_factory=list)

    def add_user_message(self, content: str) -> ChatMessage:
        msg = ChatMessage(role="user", content=content.strip())
        self.messages.append(msg)
        return msg

    def add_assistant_message(
        self,
        content: str,
        cited_chunk_ids: Optional[List[str]] = None,
    ) -> ChatMessage:
        msg = ChatMessage(
            role="assistant",
            content=content.strip(),
            cited_chunk_ids=cited_chunk_ids or [],
        )
        self.messages.append(msg)
        return msg

    def clear(self) -> None:
        self.messages.clear()


@dataclass
class LessonChatState:
    sessions: Dict[Tuple[str, int, Optional[str]], LessonChatSession] = field(
        default_factory=dict
    )

    def get_or_create_session(
        self,
        lesson_number: int,
        lesson_title: str = "",
        document_fingerprint: Optional[str] = None,
        course_title: str = "",
    ) -> LessonChatSession:
        norm_course = (course_title or "").strip().lower()
        key = (norm_course, lesson_number, document_fingerprint)
        session = self.sessions.get(key)
        if session is None:
            session = LessonChatSession(
                lesson_number=lesson_number,
                lesson_title=lesson_title,
                course_title=course_title,
                document_fingerprint=document_fingerprint,
            )
            self.sessions[key] = session
        elif lesson_title and not session.lesson_title:
            session.lesson_title = lesson_title
        return session

    def clear_session(
        self,
        lesson_number: int,
        document_fingerprint: Optional[str] = None,
        course_title: str = "",
    ) -> None:
        norm_course = (course_title or "").strip().lower()
        key = (norm_course, lesson_number, document_fingerprint)
        if key in self.sessions:
            self.sessions[key].clear()


class LessonChatService:
    def __init__(
        self,
        client: Optional[Groq] = None,
        embedding_service: Optional[EmbeddingService] = None,
        model: Optional[str] = None,
        top_k: int = 3,
    ):
        self.client = client or Groq()
        self.embedding_service = embedding_service
        self.model = model or os.getenv("GROQ_MODEL", DEFAULT_CHAT_MODEL)
        self.top_k = top_k

    def _build_lesson_context(self, lesson: Optional[LessonContent]) -> str:
        if not lesson:
            return ""
        sections_text = []
        for sec in lesson.sections:
            sections_text.append(
                f"- {sec.heading}: {sec.explanation} (Example: {sec.example})"
            )
        return (
            f"Lesson {lesson.lesson_number}: {lesson.title}\n"
            f"Introduction: {lesson.introduction}\n"
            f"Sections:\n" + "\n".join(sections_text) + "\n"
            f"Summary: {lesson.summary}"
        )

    def _retrieve_pdf_context(
        self,
        question: str,
        document: Optional[ProcessedDocument],
        index: Optional[DocumentIndex],
    ) -> Tuple[str, List[str]]:
        if not document or not index:
            return "", []
        service = self.embedding_service or EmbeddingService()
        self.embedding_service = service
        results = search(
            index=index,
            document=document,
            query=question,
            service=service,
            top_k=min(self.top_k, DEFAULT_TOP_K),
        )
        if not results:
            return "", []
        blocks = []
        ids: List[str] = []
        for r in results:
            ids.append(r.chunk_id)
            blocks.append(f"[{r.chunk_id} | p.{r.page_number}] {r.text}")
        return "\n".join(blocks), ids

    def ask(
        self,
        session: LessonChatSession,
        question: str,
        lesson: Optional[LessonContent] = None,
        document: Optional[ProcessedDocument] = None,
        index: Optional[DocumentIndex] = None,
    ) -> ChatMessage:
        cleaned_q = question.strip()
        if not cleaned_q:
            raise ValueError("Question cannot be empty.")

        session.add_user_message(cleaned_q)

        try:
            lesson_ctx = self._build_lesson_context(lesson)
            pdf_ctx, cited_ids = self._retrieve_pdf_context(cleaned_q, document, index)

            system_prompt = (
                "You are a helpful academic tutor answering student questions about a specific lesson. "
                "Keep explanations clear, accurate, and grounded in the provided lesson and PDF passages "
                "whenever available. If a question is unrelated or unsupported by the lesson/PDF, politely state "
                "what the lesson covers and answer only what is supported. Match the student's language."
            )
            if lesson_ctx:
                system_prompt += f"\n\nCurrent Lesson Context:\n{lesson_ctx}"
            if pdf_ctx:
                system_prompt += f"\n\nRetrieved PDF Passages:\n{pdf_ctx}"

            history_messages = [
                {"role": m.role, "content": m.content}
                for m in session.messages[-10:]
                if m.role in ("user", "assistant")
            ]

            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0.3,
                messages=[{"role": "system", "content": system_prompt}, *history_messages],
            )
            answer = (response.choices[0].message.content or "").strip()
            if not answer:
                answer = "I could not generate a response for that question based on the current lesson."
            return session.add_assistant_message(answer, cited_chunk_ids=cited_ids)
        except Exception as exc:
            return session.add_assistant_message(
                f"⚠️ Unable to answer right now ({exc}). Your conversation history has been preserved."
            )
