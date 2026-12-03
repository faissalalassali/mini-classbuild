import os
import streamlit as st

from classbuild.generator import (
    generate_course_outline,
    generate_lesson_content,
    generate_quiz,
)
from classbuild.models.lesson import LessonContent, LessonExercise, LessonSection
from classbuild.rag.embeddings import EmbeddingService
from classbuild.rag.pdf_processor import process_pdf
from classbuild.rag.retriever import build_index, search
from classbuild.services.grounded_lesson_generator import (
    GroundedLessonGenerator,
    InsufficientEvidenceError,
)
from classbuild.services.lesson_chat import LessonChatService, LessonChatState

st.set_page_config(page_title="Mini ClassBuild", layout="centered")
st.title("Mini ClassBuild 🎓")
st.write("An AI-powered app to generate interactive educational courses and quizzes.")

if "outline" not in st.session_state:
    st.session_state.outline = None
if "lessons" not in st.session_state:
    st.session_state.lessons = {}
if "quizzes" not in st.session_state:
    st.session_state.quizzes = {}
if "quiz_results" not in st.session_state:
    st.session_state.quiz_results = {}
if "chat_state" not in st.session_state:
    st.session_state.chat_state = LessonChatState()
if "rag_doc" not in st.session_state:
    st.session_state.rag_doc = None
if "rag_index" not in st.session_state:
    st.session_state.rag_index = None
if "embed_service" not in st.session_state:
    st.session_state.embed_service = None


def _get_embed_service() -> EmbeddingService:
    if st.session_state.embed_service is None:
        st.session_state.embed_service = EmbeddingService()
    return st.session_state.embed_service


def _lesson_to_dict(lesson: LessonContent) -> dict:
    sources_list = []
    if lesson.grounding is not None:
        for ref in lesson.grounding.sources:
            sources_list.append(
                {
                    "chunk_id": ref.chunk_id,
                    "page_number": ref.page_number,
                    "quote": getattr(ref, "quote", None) or getattr(ref, "text", ""),
                }
            )

    return {
        "introduction": lesson.introduction,
        "sections": [
            {
                "heading": s.heading,
                "explanation": s.explanation,
                "example": s.example,
                "source_ids": s.source_ids,
            }
            for s in lesson.sections
        ],
        "summary": lesson.summary,
        "exercises": [
            {"question": ex.question, "hint": ex.hint}
            for ex in lesson.exercises
        ],
        "sources": sources_list,
    }


def _dict_to_lesson_content(
    lesson_num: int,
    lesson_title: str,
    data: dict,
) -> LessonContent:
    sections = []
    for s in data.get("sections", []):
        sections.append(
            LessonSection(
                heading=s.get("heading") or "Section",
                explanation=s.get("explanation") or "Explanation not provided.",
                example=s.get("example") or "Example not provided.",
                source_ids=s.get("source_ids", []),
            )
        )

    if not sections:
        sections.append(
            LessonSection(
                heading=lesson_title or f"Lesson {lesson_num}",
                explanation=data.get("summary") or "Lesson overview.",
                example="Refer to the lesson content above.",
                source_ids=[],
            )
        )

    exercises: list[LessonExercise] = []
    for ex in data.get("exercises", []):
        if isinstance(ex, LessonExercise):
            exercises.append(ex)
        elif isinstance(ex, dict):
            q = str(ex.get("question") or "").strip()
            h = str(ex.get("hint") or "").strip()
            if q:
                exercises.append(
                    LessonExercise(
                        question=q,
                        hint=h or "Review the lesson explanation and key concepts.",
                    )
                )

    title_str = (lesson_title or f"Lesson {lesson_num}").strip()
    fallbacks = [
        LessonExercise(
            question=f"Summarize the main idea of '{title_str}' in your own words.",
            hint="Review the lesson introduction and summary.",
        ),
        LessonExercise(
            question=f"Provide a practical example or use case for '{title_str}'.",
            hint="Check the examples provided in the lesson sections.",
        ),
    ]
    idx = 0
    while len(exercises) < 2 and idx < len(fallbacks):
        exercises.append(fallbacks[idx])
        idx += 1

    intro_text = str(data.get("introduction") or "").strip() or f"Introduction to {title_str}."
    summary_text = str(data.get("summary") or "").strip() or f"Summary of {title_str}."

    return LessonContent(
        lesson_number=lesson_num,
        title=title_str,
        introduction=intro_text,
        sections=sections,
        summary=summary_text,
        exercises=exercises,
    )


with st.sidebar:
    st.header("📄 PDF Grounding (RAG)")
    uploaded_pdf = st.file_uploader("Upload course PDF", type=["pdf"])
    if uploaded_pdf is not None:
        temp_path = f"_uploaded_{uploaded_pdf.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_pdf.getbuffer())

        if st.button("Process & Index PDF"):
            with st.spinner("Processing PDF and building index..."):
                try:
                    doc = process_pdf(temp_path)
                    idx = build_index(doc, _get_embed_service())
                    st.session_state.rag_doc = doc
                    st.session_state.rag_index = idx
                    st.success(f"Indexed {doc.filename} ({len(doc.chunks)} chunks)")
                except Exception as e:
                    st.session_state.rag_doc = None
                    st.session_state.rag_index = None
                    st.error(f"❌ PDF indexing error: {e}")
                finally:
                    if os.path.exists(temp_path):
                        try:
                            os.remove(temp_path)
                        except OSError:
                            pass

    if st.session_state.rag_doc is not None:
        doc = st.session_state.rag_doc
        page_count = getattr(doc, "page_count", None)
        if page_count is None:
            page_count = len({c.page_number for c in doc.chunks}) if doc.chunks else 0
        st.info(
            f"**File:** `{doc.filename}`\n\n"
            f"**Pages:** {page_count} | **Chunks:** {len(doc.chunks)}\n\n"
            f"**Fingerprint:** `{doc.fingerprint[:12]}...`"
        )
        if st.button("Remove PDF", key="remove_pdf_btn"):
            st.session_state.rag_doc = None
            st.session_state.rag_index = None
            st.rerun()

        with st.expander("🔍 Semantic Search (Top 3)"):
            sem_q = st.text_input("Search uploaded PDF:", key="semantic_search_input")
            if st.button("Search PDF", key="semantic_search_btn") and sem_q.strip():
                hits = search(
                    index=st.session_state.rag_index,
                    document=st.session_state.rag_doc,
                    query=sem_q,
                    service=_get_embed_service(),
                    top_k=3,
                )
                if not hits:
                    st.caption("No matching passages found.")
                for h in hits:
                    st.caption(
                        f"**[{h.chunk_id} | p.{h.page_number} | score={h.score:.3f}]** {h.text[:220]}..."
                    )

doc_fp = st.session_state.rag_doc.fingerprint if st.session_state.rag_doc else None

with st.form("course_form"):
    topic = st.text_input("Course Topic:")
    difficulty = st.radio("Difficulty:", ["Beginner", "Intermediate", "Advanced"])
    lesson_count = st.slider("Number of Lessons:", min_value=2, max_value=5, value=3)
    use_pdf_grounding = st.checkbox(
        "Ground lessons and chat in uploaded PDF (when available)",
        value=True,
    )
    submit_button = st.form_submit_button("Generate Course Outline")

if submit_button:
    if not topic.strip():
        st.warning("⚠️ Please enter a Course Topic first.")
    else:
        with st.spinner("🤖 AI is generating your course outline..."):
            try:
                result = generate_course_outline(topic, difficulty, lesson_count)
                st.session_state.outline = result
                st.session_state.lessons = {}
                st.session_state.quizzes = {}
                st.session_state.quiz_results = {}
                st.session_state.chat_state = LessonChatState()
                st.success("✅ Course generated successfully!")
            except Exception as e:
                st.error(f"❌ An error occurred: {e}")

if st.session_state.outline:
    outline = st.session_state.outline
    course_title = outline.get("course_title") or outline.get("title") or "Untitled Course"

    st.subheader(course_title)
    st.write(f"**Level:** {outline.get('difficulty_level', difficulty)}")

    for i, lesson in enumerate(outline.get("lessons", [])):
        lesson_num = lesson.get("number") or (i + 1)
        lesson_title = lesson.get("title") or f"Lesson {lesson_num}"
        lesson_obj = lesson.get("objective") or ", ".join(lesson.get("objectives", []) or [])

        with st.expander(f"Lesson {lesson_num}: {lesson_title}", expanded=(lesson_num == 1)):
            if lesson_obj:
                st.write(f"**Objective:** {lesson_obj}")

            if lesson_num not in st.session_state.lessons:
                if st.button(
                    f"Generate Lesson {lesson_num} Content", key=f"btn_{lesson_num}"
                ):
                    with st.spinner("Generating lesson content..."):
                        try:
                            can_ground = (
                                use_pdf_grounding
                                and st.session_state.rag_doc is not None
                                and st.session_state.rag_index is not None
                            )
                            if can_ground:
                                grounded_gen = GroundedLessonGenerator(
                                    embedding_service=_get_embed_service()
                                )
                                lesson_obj_model = grounded_gen.generate_lesson(
                                    outline=outline,
                                    lesson_number=lesson_num,
                                    document=st.session_state.rag_doc,
                                    index=st.session_state.rag_index,
                                )
                                lesson_content = _lesson_to_dict(lesson_obj_model)
                            else:
                                lesson_content = generate_lesson_content(
                                    course_title,
                                    difficulty,
                                    lesson_num,
                                    lesson_title,
                                )
                            st.session_state.lessons[lesson_num] = lesson_content
                            st.rerun()
                        except InsufficientEvidenceError as e:
                            st.warning(
                                f"⚠️ Insufficient PDF evidence ({e.reason}). Generating standard lesson instead."
                            )
                            lesson_content = generate_lesson_content(
                                course_title,
                                difficulty,
                                lesson_num,
                                lesson_title,
                            )
                            st.session_state.lessons[lesson_num] = lesson_content
                            st.rerun()
                        except Exception as e:
                            st.error(f"❌ Error generating lesson: {e}")

            if lesson_num in st.session_state.lessons:
                content = st.session_state.lessons[lesson_num]
                st.markdown("---")
                st.write(content.get("introduction", ""))

                for section in content.get("sections", []):
                    st.markdown(f"#### {section.get('heading')}")
                    st.write(section.get("explanation"))
                    if section.get("example"):
                        st.info(f"**Example:** {section.get('example')}")
                    if section.get("source_ids"):
                        st.caption(f"Sources: {', '.join(section['source_ids'])}")

                st.markdown("#### Summary")
                st.write(content.get("summary", ""))

                if content.get("sources"):
                    st.markdown("#### Grounded Sources")
                    for src in content["sources"]:
                        st.caption(
                            f"[{src.get('chunk_id')} | p.{src.get('page_number')}] {src.get('quote')}"
                        )

                if content.get("exercises"):
                    st.markdown("#### Exercises")
                    for ex in content.get("exercises", []):
                        st.success(
                            f"**Task:** {ex.get('question')}\n\n**Hint:** {ex.get('hint')}"
                        )

                st.markdown("---")
                st.subheader("📝 Lesson Quiz")

                if lesson_num not in st.session_state.quizzes:
                    if st.button(
                        f"Generate Quiz for Lesson {lesson_num}",
                        key=f"gen_quiz_{lesson_num}",
                    ):
                        with st.spinner("Generating quiz..."):
                            try:
                                lesson_text = (
                                    content.get("introduction", "")
                                    + "\n"
                                    + "\n".join(
                                        [
                                            s.get("explanation", "")
                                            for s in content.get("sections", [])
                                        ]
                                    )
                                )
                                q_data = generate_quiz(
                                    course_title,
                                    difficulty,
                                    lesson_num,
                                    lesson_title,
                                    lesson_text,
                                )
                                st.session_state.quizzes[lesson_num] = q_data
                                st.rerun()
                            except Exception as e:
                                st.error(f"❌ Error generating quiz: {e}")
                else:
                    quiz_data = st.session_state.quizzes[lesson_num]

                    if lesson_num in st.session_state.quiz_results:
                        res = st.session_state.quiz_results[lesson_num]
                        st.success(
                            f"🎯 Your Score: {res['correct_count']} / {res['total_questions']} ({res['percentage']}%)"
                        )

                        for idx, qr in enumerate(res["details"]):
                            st.write(f"**Q{idx+1}: {qr['question']}**")
                            if qr["is_correct"]:
                                st.success(f"Your answer: {qr['selected_text']} ✅")
                            else:
                                st.error(f"Your answer: {qr['selected_text']} ❌")
                                st.info(f"Correct answer: {qr['correct_text']}")
                            st.write(f"*Explanation:* {qr['explanation']}")
                            st.markdown("---")

                        if st.button("🔄 Retake Quiz", key=f"retake_{lesson_num}"):
                            del st.session_state.quiz_results[lesson_num]
                            st.rerun()
                    else:
                        with st.form(f"quiz_form_{lesson_num}"):
                            user_answers = {}
                            for q_idx, q in enumerate(quiz_data.get("questions", [])):
                                st.write(f"**Q{q_idx+1}: {q.get('question')}**")
                                choice = st.radio(
                                    "Choose an option:",
                                    q.get("options"),
                                    key=f"q_{lesson_num}_{q_idx}",
                                    index=None,
                                )
                                user_answers[q_idx] = choice
                                st.markdown("")

                            submitted = st.form_submit_button("Submit Quiz Answers")
                            if submitted:
                                if None in user_answers.values():
                                    st.warning(
                                        "⚠️ Please answer all questions before submitting."
                                    )
                                else:
                                    total = len(quiz_data.get("questions", []))
                                    details = []
                                    score = 0

                                    for q_idx, q in enumerate(
                                        quiz_data.get("questions", [])
                                    ):
                                        selected_text = user_answers[q_idx]
                                        options = q.get("options")
                                        selected_idx = options.index(selected_text)
                                        correct_idx = q.get("correct_answer")
                                        is_correct = selected_idx == correct_idx

                                        if is_correct:
                                            score += 1

                                        details.append(
                                            {
                                                "question": q.get("question"),
                                                "selected_text": selected_text,
                                                "correct_text": options[correct_idx],
                                                "is_correct": is_correct,
                                                "explanation": q.get("explanation"),
                                            }
                                        )

                                    percentage = int((score / total) * 100)
                                    st.session_state.quiz_results[lesson_num] = {
                                        "correct_count": score,
                                        "total_questions": total,
                                        "percentage": percentage,
                                        "details": details,
                                    }
                                    st.rerun()

                # الشات التفاعلي الخاص بالدرس (معزول حسب الكورس ورقم الدرس وبصمة الملف)
                st.markdown("---")
                st.subheader("💬 Lesson Chat")
                active_doc_fp = doc_fp if use_pdf_grounding else None
                session = st.session_state.chat_state.get_or_create_session(
                    lesson_number=lesson_num,
                    lesson_title=lesson_title or "",
                    document_fingerprint=active_doc_fp,
                    course_title=course_title,
                )

                for msg in session.messages:
                    with st.chat_message(msg.role):
                        st.write(msg.content)
                        if msg.role == "assistant" and msg.cited_chunk_ids:
                            st.caption(f"Cited chunks: {', '.join(msg.cited_chunk_ids)}")

                col_q, col_clr = st.columns([5, 1])
                with col_q:
                    user_q = st.text_input(
                        "Ask a question about this lesson:",
                        key=f"chat_input_{course_title}_{lesson_num}_{active_doc_fp}",
                    )
                with col_clr:
                    st.write("")
                    if st.button("Clear", key=f"clear_chat_{course_title}_{lesson_num}_{active_doc_fp}"):
                        st.session_state.chat_state.clear_session(
                            lesson_number=lesson_num,
                            document_fingerprint=active_doc_fp,
                            course_title=course_title,
                        )
                        st.rerun()

                if st.button("Send", key=f"send_chat_{course_title}_{lesson_num}_{active_doc_fp}"):
                    if not user_q.strip():
                        st.warning("⚠️ Please type a question first.")
                    else:
                        with st.spinner("Thinking..."):
                            try:
                                chat_svc = LessonChatService(
                                    embedding_service=_get_embed_service()
                                )
                                lesson_ctx_obj = _dict_to_lesson_content(
                                    lesson_num, lesson_title or "", content
                                )
                                chat_doc = st.session_state.rag_doc if use_pdf_grounding else None
                                chat_idx = st.session_state.rag_index if use_pdf_grounding else None
                                chat_svc.ask(
                                    session=session,
                                    question=user_q,
                                    lesson=lesson_ctx_obj,
                                    document=chat_doc,
                                    index=chat_idx,
                                )
                                st.rerun()
                            except Exception as e:
                                st.error(f"❌ Chat error: {e}")
