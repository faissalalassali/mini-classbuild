# Mini ClassBuild

An AI-powered learning and course-building application built with Python, Streamlit, and Pydantic, integrating the Groq API with PDF grounding, semantic retrieval, a lesson-scoped AI chatbot, JSON course persistence, and Markdown export.

## Key Features

- Structured Course Generation: Generates course outlines, grounded lessons, and quizzes validated with Pydantic schemas.
- PDF Grounding and Semantic Retrieval: Processes course PDFs, chunks text, performs semantic search, and validates lesson citations against document sources.
- Lesson-Scoped AI Chatbot: Provides contextual Q&A isolated to the active lesson.
- Reliability and Retries: Handles malformed JSON, missing fields, duplicate lesson titles, secret redaction, and bounded SDK retries.
- JSON Persistence: Saves and loads course outlines, lessons, and quizzes locally with unique IDs, schema validation, and error handling for missing or corrupted files.
- Markdown Export: Exports the course outline, lessons, quizzes, and a separated Answer Key into a downloadable Markdown file.

## Project Structure

- app.py: Streamlit application entry point and UI workflow.
- classbuild/: Core models, Groq client, RAG retriever, JSON persistence store, and Markdown exporter.
- scripts/: Offline evaluation runner, evaluation scenarios, and final verification script.
- tests/: Unit, reliability, persistence, and end-to-end tests.
- docs/: Validation and verification notes.

## Setup and Environment Configuration

1. Create and activate a virtual environment:

python -m venv venv
.\venv\Scripts\Activate.ps1

2. Install dependencies:

pip install -r requirements.txt

3. Configure environment variables securely:

Copy-Item .env.example .env

Set your GROQ_API_KEY inside .env or in your system environment variables. Never commit .env or real API keys to GitHub.

## Commands

Run the Streamlit application:

python -m streamlit run app.py

Run offline evaluation:

python scripts/run_evaluation.py

Run final verification:

python scripts/final_check.py

Run unit and end-to-end tests:

python -m unittest discover -s tests -t . -v
