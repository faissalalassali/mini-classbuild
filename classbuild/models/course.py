from typing import List
from pydantic import BaseModel, Field, model_validator


class Lesson(BaseModel):
    title: str = Field(description="The title of the lesson")
    objective: str = Field(description="The main objective of this lesson")


class CourseOutline(BaseModel):
    course_title: str = Field(description="The main title of the course")
    difficulty_level: str = Field(description="The difficulty level of the course")
    lessons: List[Lesson] = Field(description="List of lessons in this course")

    @model_validator(mode="after")
    def check_unique_lesson_titles(self) -> "CourseOutline":
        seen = set()
        for lesson in self.lessons:
            normalized = " ".join((lesson.title or "").strip().lower().split())
            if normalized and normalized in seen:
                raise ValueError(f"Lesson titles must be different (duplicate found: '{lesson.title}').")
            seen.add(normalized)
        return self
