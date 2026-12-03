import os
import uuid
import streamlit as st

from classbuild.export import course_filename, course_to_markdown
from classbuild.generator import (
    generate_course_outline,
    generate_lesson_content,
    generate_quiz,
)
from classbuild.models.course import CourseOutline
from classbuild.models.lesson import LessonContent, LessonExercise, LessonGrounding, LessonSection, SourceReference
from classbuild.models.quiz import Question
from classbuild.persistence import (
    CourseStorageError,
    CourseStore,
    SavedCourse,
    SourceDocument,
    build_saved_course,
)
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

if "session_course_id" not in st.session_state:
    st.session_state.session_course_id = uuid.uuid4().hex
if "outline" not in st.session_state:
    st.session_state.outline = None
if "topic" not in st.session_state:
    st.session_state.topic = ""
if "difficulty" not in st.session_state:
    st.session_state.difficulty = "Intermediate"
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
if "saved_course_id" not in st.session_state:
    st.session_state.saved_course_id = None
if "saved_created_at" not in st.session_state:
    st.session_state.saved_created_at = None
if "saved_source_doc" not in st.session_state:
    st.session_state.saved_source_doc = None
if "last_saved_hash" not in st.session_state:
    st.session_state.last_saved_hash = None
if "persistence_notice" not in st.session_state:
    st.session_state.persistence_notice = None


def _get_store() -> CourseStore:
    return CourseStore()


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
                    "source_filename": ref.source_filename,
                    "page_number": ref.page_number,
                    "chunk_index": ref.chunk_index,
                    "similarity": ref.similarity,
                    "text": ref.text,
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
    doc_fingerprint: str | None = None,
    source_filename: str | None = None,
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

    grounding_obj: LessonGrounding | None = None
    raw_sources = data.get("sources") or []
    if raw_sources and doc_fingerprint and source_filename:
        refs: list[SourceReference] = []
        for pos, src in enumerate(raw_sources):
            cid = str(src.get("chunk_id") or f"chunk_{pos}")
            pnum = int(src.get("page_number") or 1)
            cidx = int(src.get("chunk_index") if src.get("chunk_index") is not None else pos)
            sim = float(src.get("similarity") if src.get("similarity") is not None else 0.75)
            txt = str(src.get("text") or src.get("quote") or "Referenced passage.")
            refs.append(
                SourceReference(
                    chunk_id=cid,
                    source_filename=source_filename,
                    page_number=pnum,
                    chunk_index=cidx,
                    similarity=max(0.0, min(1.0, sim)),
                    text=txt,
                )
            )
        if refs:
            grounding_obj = LessonGrounding(
                document_fingerprint=doc_fingerprint,
                source_filename=source_filename,
                retrieval_query=title_str,
                sources=refs,
            )

    return LessonContent(
        lesson_number=lesson_num,
        title=title_str,
        introduction=intro_text,
        sections=sections,
        summary=summary_text,
        exercises=exercises,
        grounding=grounding_obj,
    )


def _normalize_outline_for_save(outline_dict: dict, fallback_difficulty: str) -> CourseOutline:
    title = outline_dict.get("course_title") or outline_dict.get("title") or "Untitled Course"
    diff = outline_dict.get("difficulty_level") or fallback_difficulty or "Intermediate"
    raw_lessons = outline_dict.get("lessons") or []
    parsed_lessons = []
    for i, item in enumerate(raw_lessons):
        l_title = item.get("title") or f"Lesson {i + 1}"
        obj_val = item.get("objective")
        if not obj_val and isinstance(item.get("objectives"), list):
            obj_val = ", ".join(str(x) for x in item["objectives"] if x)
        parsed_lessons.append({"title": str(l_title), "objective": str(obj_val or "Core lesson objective")})
    return CourseOutline(course_title=str(title), difficulty_level=str(diff), lessons=parsed_lessons)


def _build_current_saved_course(course_id_override: str | None = None) -> SavedCourse:
    outline_dict = st.session_state.outline
    topic_val = (st.session_state.topic or outline_dict.get("course_title") or "Untitled Course").strip()
    diff_val = outline_dict.get("difficulty_level") or st.session_state.difficulty or "Intermediate"
    outline_model = _normalize_outline_for_save(outline_dict, diff_val)

    src_doc_meta: SourceDocument | None = None
    if st.session_state.rag_doc is not None:
        src_doc_meta = SourceDocument(
            filename=st.session_state.rag_doc.filename,
            fingerprint=st.session_state.rag_doc.fingerprint,
        )
    elif isinstance(st.session_state.saved_source_doc, SourceDocument):
        src_doc_meta = st.session_state.saved_source_doc
    elif isinstance(st.session_state.saved_source_doc, dict):
        src_doc_meta = SourceDocument.model_validate(st.session_state.saved_source_doc)

    lesson_models: list[LessonContent] = []
    for idx, l_item in enumerate(outline_model.lessons, start=1):
        if idx in st.session_state.lessons:
            lesson_models.append(
                _dict_to_lesson_content(
                    lesson_num=idx,
                    lesson_title=l_item.title,
                    data=st.session_state.lessons[idx],
                    doc_fingerprint=src_doc_meta.fingerprint if src_doc_meta else None,
                    source_filename=src_doc_meta.filename if src_doc_meta else None,
                )
            )

    quiz_models: dict[int, list[Question]] = {}
    for l_num, q_payload in st.session_state.quizzes.items():
        raw_qs = q_payload.get("questions", []) if isinstance(q_payload, dict) else q_payload
        parsed_qs = [
            q if isinstance(q, Question) else Question.model_validate(q)
            for q in (raw_qs or [])
        ]
        if parsed_qs:
            quiz_models[int(l_num)] = parsed_qs

    return build_saved_course(
        course_id=course_id_override or st.session_state.saved_course_id,
        topic=topic_val,
        difficulty=diff_val,
        outline=outline_model,
        lessons=lesson_models,
        quizzes=quiz_models,
        created_at=st.session_state.saved_created_at,
        source_document=src_doc_meta,
    )


def _has_unsaved_changes() -> bool:
    if not st.session_state.outline:
        return False
    try:
        current_hash = _build_current_saved_course().content_hash()
    except Exception:
        return False
    return current_hash != st.session_state.last_saved_hash


def _restore_saved_course(saved: SavedCourse) -> None:
    st.session_state.session_course_id = uuid.uuid4().hex
    st.session_state.saved_course_id = saved.course_id
    st.session_state.saved_created_at = saved.created_at
    st.session_state.saved_source_doc = saved.source_document
    st.session_state.topic = saved.topic
    st.session_state.difficulty = saved.difficulty
    st.session_state.outline = {
        "course_title": saved.outline.course_title,
        "difficulty_level": saved.outline.difficulty_level,
        "lessons": [
            {
                "number": idx,
                "title": item.title,
                "objective": item.objective,
            }
            for idx, item in enumerate(saved.outline.lessons, start=1)
        ],
    }

    restored_lessons: dict[int, dict] = {}
    for l_model in saved.lessons:
        restored_lessons[l_model.lesson_number] = _lesson_to_dict(l_model)
    st.session_state.lessons = restored_lessons

    restored_quizzes: dict[int, dict] = {}
    for l_num, q_list in saved.quizzes_by_number().items():
        lesson_title = saved.outline.lessons[l_num - 1].title if 1 <= l_num <= len(saved.outline.lessons) else f"Lesson {l_num}"
        restored_quizzes[l_num] = {
            "lesson_number": l_num,
            "lesson_title": lesson_title,
            "questions": [q.model_dump(mode="json") for q in q_list],
        }
    st.session_state.quizzes = restored_quizzes

    # Reset transient quiz attempts and chat sessions on load
    st.session_state.quiz_results = {}
    st.session_state.chat_state = LessonChatState()
    st.session_state.last_saved_hash = saved.content_hash()
    st.session_state.persistence_notice = f"Loaded saved course '{saved.outline.course_title}'."


def _required_source_document() -> SourceDocument | None:
    if isinstance(st.session_state.saved_source_doc, SourceDocument):
        return st.session_state.saved_source_doc
    if isinstance(st.session_state.saved_source_doc, dict):
        return SourceDocument.model_validate(st.session_state.saved_source_doc)
    return None


def _pdf_features_allowed() -> bool:
    req_doc = _required_source_document()
    if req_doc is None:
        return st.session_state.rag_doc is not None and st.session_state.rag_index is not None
    if st.session_state.rag_doc is None or st.session_state.rag_index is None:
        return False
    return st.session_state.rag_doc.fingerprint == req_doc.fingerprint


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
                # Replace previous course only after successful generation and validation
                st.session_state.session_course_id = uuid.uuid4().hex
                st.session_state.outline = result
                st.session_state.topic = topic.strip()
                st.session_state.difficulty = difficulty
                st.session_state.lessons = {}
                st.session_state.quizzes = {}
                st.session_state.quiz_results = {}
                st.session_state.chat_state = LessonChatState()
                st.session_state.saved_course_id = None
                st.session_state.saved_created_at = None
                st.session_state.saved_source_doc = None
                st.session_state.last_saved_hash = None
                st.success("✅ Course generated successfully!")
            except Exception as e:
                if st.session_state.outline:
                    st.warning("⚠️ New outline failed; keeping your previous valid course on screen.")
                st.error(f"❌ An error occurred: {e}")

if st.session_state.outline:
    outline = st.session_state.outline
    course_title = outline.get("course_title") or outline.get("title") or "Untitled Course"
    active_diff = outline.get("difficulty_level") or st.session_state.difficulty or difficulty
    active_topic = st.session_state.topic or course_title

    st.subheader(course_title)
    st.write(f"**Level:** {active_diff}")

    try:
        current_course_for_export = _build_current_saved_course()
        md_text = course_to_markdown(
            current_course_for_export.outline,
            active_topic,
            current_course_for_export.lessons_by_number(),
            current_course_for_export.quizzes_by_number(),
        )
        st.download_button(
            label="⬇️ Download Course as Markdown",
            data=md_text.encode("utf-8"),
            file_name=course_filename(course_title),
            mime="text/markdown",
            key="download_markdown_btn",
        )
    except Exception as exc:
        st.caption(f"Markdown export unavailable: {exc}")

    req_doc = _required_source_document()
    pdf_allowed = _pdf_features_allowed()
    if req_doc is not None and not pdf_allowed:
        st.warning(
            f"📄 This saved course references PDF `{req_doc.filename}`. "
            "Upload that exact PDF to re-enable new PDF-grounded generation and PDF chat answers."
        )

    for i, lesson in enumerate(outline.get("lessons", [])):
        lesson_num = lesson.get("number") or (i + 1)
        lesson_title = lesson.get("title") or f"Lesson {lesson_num}"
        lesson_obj = lesson.get("objective") or ", ".join(lesson.get("objectives", []) or [])

        with st.expander(f"Lesson {lesson_num}: {lesson_title}", expanded=(lesson_num == 1)):
            if lesson_obj:
                st.write(f"**Objective:** {lesson_obj}")

            if lesson_num not in st.session_state.lessons:
                if st.button(
                    f"Generate Lesson {lesson_num} Content", key=f"btn_{st.session_state.session_course_id}_{lesson_num}"
                ):
                    with st.spinner("Generating lesson content..."):
                        try:
                            can_ground = bool(use_pdf_grounding and pdf_allowed)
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
                                    active_diff,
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
                                active_diff,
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
                    label = "#### Grounded Sources (Saved History)" if (req_doc is not None and not pdf_allowed) else "#### Grounded Sources"
                    st.markdown(label)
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
                        key=f"gen_quiz_{st.session_state.session_course_id}_{lesson_num}",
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
                                    active_diff,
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

                        if st.button("🔄 Retake Quiz", key=f"retake_{st.session_state.session_course_id}_{lesson_num}"):
                            del st.session_state.quiz_results[lesson_num]
                            st.rerun()
                    else:
                        with st.form(f"quiz_form_{st.session_state.session_course_id}_{lesson_num}"):
                            user_answers = {}
                            for q_idx, q in enumerate(quiz_data.get("questions", [])):
                                st.write(f"**Q{q_idx+1}: {q.get('question')}**")
                                choice = st.radio(
                                    "Choose an option:",
                                    q.get("options"),
                                    key=f"q_{st.session_state.session_course_id}_{lesson_num}_{q_idx}",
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

                # الشات التفاعلي الخاص بالدرس (معزول حسب الجلسة والكورس ورقم الدرس وبصمة الملف)
                st.markdown("---")
                st.subheader("💬 Lesson Chat")
                active_doc_fp = doc_fp if (use_pdf_grounding and pdf_allowed) else None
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
                        key=f"chat_input_{st.session_state.session_course_id}_{lesson_num}_{active_doc_fp}",
                    )
                with col_clr:
                    st.write("")
                    if st.button("Clear", key=f"clear_chat_{st.session_state.session_course_id}_{lesson_num}_{active_doc_fp}"):
                        st.session_state.chat_state.clear_session(
                            lesson_number=lesson_num,
                            document_fingerprint=active_doc_fp,
                            course_title=course_title,
                        )
                        st.rerun()

                if st.button("Send", key=f"send_chat_{st.session_state.session_course_id}_{lesson_num}_{active_doc_fp}"):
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
                                chat_doc = st.session_state.rag_doc if (use_pdf_grounding and pdf_allowed) else None
                                chat_idx = st.session_state.rag_index if (use_pdf_grounding and pdf_allowed) else None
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

# Saved Courses panel
st.markdown("---")
st.header("💾 Saved Courses")
if st.session_state.persistence_notice:
    st.info(st.session_state.persistence_notice)

store = _get_store()
if st.session_state.outline:
    save_label = "Update Saved Course" if st.session_state.saved_course_id else "Save Course"
    if _has_unsaved_changes():
        st.caption("🟡 You have unsaved changes in the current course.")
    if st.button(save_label, key="save_or_update_course_btn"):
        try:
            course_to_save = _build_current_saved_course()
            store.save(course_to_save)
            st.session_state.saved_course_id = course_to_save.course_id
            st.session_state.saved_created_at = course_to_save.created_at
            st.session_state.saved_source_doc = course_to_save.source_document
            st.session_state.last_saved_hash = course_to_save.content_hash()
            st.session_state.persistence_notice = f"Saved course '{course_to_save.outline.course_title}'."
            st.rerun()
        except CourseStorageError as exc:
            st.error(f"❌ Could not save course: {exc}")
        except Exception as exc:
            st.error(f"❌ Unexpected error while saving course: {exc}")

listing = store.list_courses()
for warn in listing.warnings:
    st.warning(f"⚠️ Saved file issue: {warn}")

if not listing.courses:
    st.caption("No saved courses yet.")
else:
    options_map = {
        f"{item.title} ({item.difficulty}) — {item.lessons_count}/{item.total_outline_lessons} lessons": item.course_id
        for item in listing.courses
    }
    selected_label = st.selectbox(
        "Select a saved course:",
        options=list(options_map.keys()),
        key="saved_course_selector",
    )
    if st.button("Load Selected Course", key="load_selected_course_btn"):
        target_id = options_map[selected_label]
        try:
            loaded_course = store.load(target_id)
            _restore_saved_course(loaded_course)
            st.rerun()
        except CourseStorageError as exc:
            st.error(f"❌ Failed to load saved course: {exc}")
