import re
from typing import Dict, Iterable, List, Optional

from ..models.course import CourseOutline
from ..models.lesson import LessonContent
from ..models.quiz import Question

OPTION_LETTERS = "ABCD"


def _one_line(text: str) -> str:
    return " ".join((text or "").split())


def _sources_line(lesson: LessonContent, source_ids: Optional[Iterable[str]] = None) -> str:
    if lesson.grounding is None or not lesson.grounding.sources:
        return ""
    allowed = set(source_ids) if source_ids is not None else None
    parts: List[str] = []
    for src in lesson.grounding.sources:
        if allowed is not None and src.chunk_id not in allowed:
            continue
        parts.append(f"{src.source_filename} (p. {src.page_number}, {src.chunk_id})")
    if not parts:
        return ""
    return "Sources: " + ", ".join(parts)


def course_filename(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (title or "course").lower()).strip("-")
    if not slug:
        slug = "course"
    return f"{slug}.md"


def course_to_markdown(
    outline: CourseOutline | dict,
    topic: str,
    lessons: Dict[int, LessonContent] | List[LessonContent],
    quizzes: Dict[int | str, List[Question]],
) -> str:
    outline_obj = outline if isinstance(outline, CourseOutline) else CourseOutline.model_validate(outline)
    lesson_map: Dict[int, LessonContent] = {}
    if isinstance(lessons, dict):
        for k, v in lessons.items():
            lesson_map[int(k)] = v if isinstance(v, LessonContent) else LessonContent.model_validate(v)
    else:
        for item in lessons:
            parsed = item if isinstance(item, LessonContent) else LessonContent.model_validate(item)
            lesson_map[parsed.lesson_number] = parsed

    quiz_map: Dict[int, List[Question]] = {}
    for k, q_list in (quizzes or {}).items():
        parsed_list = [q if isinstance(q, Question) else Question.model_validate(q) for q in (q_list or [])]
        if parsed_list:
            quiz_map[int(k)] = parsed_list

    lines: List[str] = [
        f"# {outline_obj.course_title}",
        "",
        f"- **Topic:** {_one_line(topic)}",
        f"- **Difficulty:** {_one_line(outline_obj.difficulty_level)}",
        "",
        "## Lesson Outline & Objectives",
        "",
    ]

    for idx, item in enumerate(outline_obj.lessons, start=1):
        lines.append(f"{idx}. **{_one_line(item.title)}** — {_one_line(item.objective)}")

    lines.extend(["", "## Lessons", ""])

    for idx, item in enumerate(outline_obj.lessons, start=1):
        lines.append(f"### Lesson {idx}: {_one_line(item.title)}")
        lines.append("")
        lesson = lesson_map.get(idx)
        if lesson is None:
            lines.append("_Lesson content not generated yet._")
            lines.append("")
            continue

        lines.append(lesson.introduction.strip())
        lines.append("")

        for sec in lesson.sections:
            lines.append(f"#### {_one_line(sec.heading)}")
            lines.append("")
            lines.append(sec.explanation.strip())
            lines.append("")
            lines.append(f"**Example:** {sec.example.strip()}")
            src_line = _sources_line(lesson, sec.source_ids or None)
            if src_line:
                lines.append("")
                lines.append(f"*{src_line}*")
            lines.append("")

        lines.append(f"**Summary:** {lesson.summary.strip()}")
        lines.append("")

        if lesson.exercises:
            lines.append("**Exercises:**")
            for ex in lesson.exercises:
                lines.append(f"- {_one_line(ex.question)} *(Hint: {_one_line(ex.hint)})*")
            lines.append("")

    answer_key_entries: List[str] = []

    if quiz_map:
        lines.extend(["## Quizzes", ""])
        for lesson_num in sorted(quiz_map.keys()):
            q_list = quiz_map[lesson_num]
            lines.append(f"### Lesson {lesson_num} Quiz")
            lines.append("")
            for q_idx, q in enumerate(q_list, start=1):
                lines.append(f"{q_idx}. {_one_line(q.question)}")
                for opt_idx, opt in enumerate(q.options):
                    letter = OPTION_LETTERS[opt_idx] if opt_idx < len(OPTION_LETTERS) else str(opt_idx + 1)
                    lines.append(f"   - {letter}. {_one_line(opt)}")
                lines.append("")

                ans_letter = (
                    OPTION_LETTERS[q.correct_answer]
                    if 0 <= q.correct_answer < len(OPTION_LETTERS)
                    else str(q.correct_answer + 1)
                )
                answer_key_entries.append(
                    f"- **Lesson {lesson_num}, Q{q_idx}:** {ans_letter} — {_one_line(q.explanation)}"
                )

    if answer_key_entries:
        lines.extend(["## Answer Key", ""])
        lines.extend(answer_key_entries)
        lines.append("")

    return "\n".join(lines).strip() + "\n"
