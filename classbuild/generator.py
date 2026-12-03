import json
import os
import re

from groq import Groq

DEFAULT_GENERATOR_MODEL = "openai/gpt-oss-120b"


def _parse_llm_json(raw_text: str) -> dict:
    text = (raw_text or "").strip()

    # إزالة كتل ```json ... ``` إذا وُجدت
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    # استخراج ما بين أول { وآخر }
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]

    # 1. محاولة مباشرة
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2. إزالة الفواصل الزائدة قبل } أو ]
    cleaned = re.sub(r",\s*([}\]])", r"\1", text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # 3. إصلاح الأسطر الجديدة غير المهروبة داخل النصوص
    fixed_newlines = cleaned.replace("\r\n", "\n").replace("\n", "\\n")
    try:
        return json.loads(fixed_newlines)
    except json.JSONDecodeError:
        pass

    # 4. محاولة إصلاح فاصلة مفقودة بين عناصر/حقول متتالية
    fixed_commas = re.sub(r'"\s*\n\s*"', '",\n"', cleaned)
    fixed_commas = re.sub(r"}\s*\n\s*{", "},\n{", fixed_commas)
    return json.loads(fixed_commas)


def generate_course_outline(topic: str, difficulty: str, lesson_count: int) -> dict:
    client = Groq()
    model = os.getenv("GROQ_MODEL", DEFAULT_GENERATOR_MODEL)

    prompt = (
        f"Create a structured course outline for:\n"
        f"- Topic: {topic}\n"
        f"- Difficulty: {difficulty}\n"
        f"- Number of Lessons: {lesson_count}\n\n"
        "Return ONLY valid JSON with this exact structure:\n"
        "{\n"
        '  "course_title": "string",\n'
        '  "difficulty_level": "string",\n'
        '  "lessons": [\n'
        '    {"number": 1, "title": "string", "objective": "string"}\n'
        "  ]\n"
        "}"
    )

    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": "You are an instructional designer. Output valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
    )

    raw_content = response.choices[0].message.content or "{}"
    data = _parse_llm_json(raw_content)

    data.setdefault("course_title", f"{topic} ({difficulty})")
    data.setdefault("difficulty_level", difficulty)
    lessons = data.get("lessons", [])
    for idx, item in enumerate(lessons):
        if isinstance(item, dict):
            item.setdefault("number", idx + 1)
            item.setdefault("title", f"Lesson {idx + 1}")
            item.setdefault("objective", "")
    data["lessons"] = lessons
    return data


def generate_lesson_content(
    course_title: str,
    difficulty: str,
    lesson_number: int,
    lesson_title: str,
) -> dict:
    client = Groq()
    model = os.getenv("GROQ_MODEL", DEFAULT_GENERATOR_MODEL)

    prompt = (
        f"Generate detailed educational lesson content for:\n"
        f"- Course: {course_title}\n"
        f"- Difficulty: {difficulty}\n"
        f"- Lesson {lesson_number}: {lesson_title}\n\n"
        "Use single quotes 'like this' inside text strings instead of double quotes when needed.\n"
        "Always include at least 2 exercises with 'question' and 'hint'.\n"
        "Return ONLY valid JSON with this exact structure:\n"
        "{\n"
        '  "introduction": "string",\n'
        '  "sections": [\n'
        '    {"heading": "string", "explanation": "string", "example": "string"}\n'
        "  ],\n"
        '  "summary": "string",\n'
        '  "exercises": [\n'
        '    {"question": "string", "hint": "string"}\n'
        "  ]\n"
        "}"
    )

    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": "You are an expert academic tutor. Output valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
    )

    raw_content = response.choices[0].message.content or "{}"
    data = _parse_llm_json(raw_content)
    data.setdefault("introduction", "")
    data.setdefault("sections", [])
    data.setdefault("summary", "")

    exercises = data.get("exercises")
    if not isinstance(exercises, list):
        exercises = []

    title_str = lesson_title or f"Lesson {lesson_number}"
    fallbacks = [
        {
            "question": f"Explain the core concept of '{title_str}' in your own words.",
            "hint": "Review the lesson introduction and sections.",
        },
        {
            "question": f"Give a practical example applying '{title_str}'.",
            "hint": "Look at the examples in the lesson sections.",
        },
    ]
    idx = 0
    while len(exercises) < 2 and idx < len(fallbacks):
        exercises.append(fallbacks[idx])
        idx += 1

    data["exercises"] = exercises
    return data


def generate_quiz(
    course_title: str,
    difficulty: str,
    lesson_number: int,
    lesson_title: str,
    lesson_text: str,
) -> dict:
    client = Groq()
    model = os.getenv("GROQ_MODEL", DEFAULT_GENERATOR_MODEL)

    prompt = (
        f"Create a 3-question multiple-choice quiz for:\n"
        f"- Course: {course_title}\n"
        f"- Difficulty: {difficulty}\n"
        f"- Lesson {lesson_number}: {lesson_title}\n"
        f"- Lesson Content:\n{lesson_text[:3500]}\n\n"
        "Return ONLY valid JSON with this exact structure:\n"
        "{\n"
        '  "questions": [\n'
        "    {\n"
        '      "question": "string",\n'
        '      "options": ["opt A", "opt B", "opt C", "opt D"],\n'
        '      "correct_answer": 0,\n'
        '      "explanation": "string"\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": "You are an assessment designer. Output valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
    )

    raw_content = response.choices[0].message.content or "{}"
    data = _parse_llm_json(raw_content)
    data.setdefault("questions", [])
    return data
