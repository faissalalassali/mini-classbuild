# Validation & Reliability Audit (Step 10)

## 1. Course Outline & Lesson Structure
- **Required fields & non-empty lessons:** Enforced by Pydantic models (`CourseOutline`, `Lesson`, `LessonContent`, `LessonSection`, `LessonExercise`).
- **Unique lesson titles (Step 10 fix):** Enforced via `CourseOutline.check_unique_lesson_titles` (`classbuild/models/course.py`), comparing normalized titles (case-insensitive and whitespace-collapsed) and raising a `ValueError` / `ValidationError` on duplicates.
- **Exercise fallback & validation:** Handled in `classbuild/models/lesson.py` and `app.py` so lessons maintain valid exercises without crashing on missing items.

## 2. Quiz Validation
- Enforced by the quiz Pydantic schema (`classbuild/models/quiz.py`), validating question structure, options, and answer indices.

## 3. RAG & Grounded Lesson Citations
- **Valid chunk references:** Grounded lessons verify cited chunk IDs against retrieved document chunks.
- **No uncited page mentions (Step 10 fix):** Enforced by `uncited_page_mentions()` in `classbuild/services/grounded_lesson_generator.py`, rejecting grounded lessons that mention page numbers (`p. X`, `pp. X`, `page X`) not present in their cited sources.

## 4. API Retries, Secret Redaction & UI State Preservation
- **Bounded SDK retries (Step 10 fix):** Configured via `GROQ_MAX_RETRIES` in `classbuild/config.py` (`DEFAULT_MAX_RETRIES = 1`, clamped to `0..3`) and passed to `GroqClient` in `classbuild/llm/groq_client.py`.
- **Secret redaction (Step 10 fix):** Enforced via `redact_secrets()` in `classbuild/llm/groq_client.py`, replacing `gsk_...` tokens with `[redacted]` before exposing error messages.
- **Previous course preservation:** In `app.py`, existing course state is cleared only after a new outline is generated and validated; failed requests keep the prior course displayed.
