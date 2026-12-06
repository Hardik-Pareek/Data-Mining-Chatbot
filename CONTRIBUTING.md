# Contributing and Code Rules

This project is small on purpose. Keep it readable, keep the layers separate,
and prefer a clear name over a clever shortcut.

## 1. Style and tooling

- Target Python **3.10+**.
- Follow PEP 8 with a **100-character** line limit.
- Run the checks before every commit:

  ```bash
  pip install -r requirements-dev.txt
  ruff check .
  pytest
  ```

- Ruff is configured in `pyproject.toml`. Do not disable a rule inline unless
  there is a short comment explaining why.
- Use `.editorconfig` settings: UTF-8, LF line endings, 4-space Python indent.

## 2. Naming rules

| Kind | Convention | Example |
|---|---|---|
| Functions / methods | `snake_case`, start with a verb | `load_documents`, `retrieve`, `build_app` |
| Classes | `PascalCase`, singular noun | `KnowledgeIndex`, `StudyAssistant` |
| Constants | `UPPER_SNAKE_CASE` | `MAX_CONTEXT_CHARS`, `STUDY_MODES` |
| Private helpers | leading underscore | `_read_pages`, `_build_prompt` |
| Booleans | `is_`, `has_`, `can_`, `allow_`, or `use_` | `is_empty`, `use_web`, `allow_pdf_upload` |
| Collections | plural noun | `documents`, `chunks`, `api_keys` |
| Dates / times | `_at` for instants, `_seconds` for durations | `started_at`, `key_cooldown_seconds` |
| Counts | `_count` | `chunk_count`, `page_count` |

Avoid vague names such as `data`, `thing`, `temp`, `info`, `x`, or `res` when a
domain word exists. A reader should not need to open the function to know what a
variable holds.

## 3. Module boundaries

| Module | Owns | Must not do |
|---|---|---|
| `chatbot/config.py` | Environment variables and defaults | Import Gradio, Gemini, or PDF code |
| `chatbot/knowledge.py` | PDF parsing, chunking, BM25, upload validation | Call Gemini or render UI |
| `chatbot/gemini.py` | Gemini clients, key loading, key rotation, web fallback | Parse PDFs or touch Gradio |
| `chatbot/cache.py` | Thread-safe LRU cache | Know about prompts or PDFs |
| `chatbot/assistant.py` | Orchestration: retrieval + prompt + cache | Read environment variables directly |
| `chatbot/ui.py` | Gradio components and event handlers | Contain business logic |

Read application settings **only** in `config.py`. The Gemini key loader in
`gemini.py` is the single exception: it reads API keys from the environment and
never exposes them as configuration values.

## 4. Function and type rules

- Add type hints to public functions and class attributes.
- Keep functions focused: if a function needs the word “and” twice to describe
  what it does, split it.
- Return early instead of nesting deeply.
- Use `from __future__ import annotations` in new modules.
- Prefer `pathlib.Path` over string path concatenation.
- Use `dataclass(frozen=True, slots=True)` for small value objects.

## 5. Error handling

- Raise a specific exception (`PdfIngestError`, `AllKeysCoolingDownError`) when
  the caller can act on it.
- Catch broad exceptions only at the UI or generation boundary, and always log
  them with `logger.exception`.
- Never swallow an exception silently.
- User-facing error strings must not include API keys, file paths, or stack
  traces.
- A single bad PDF must never stop the application from starting.

## 6. Prompt and answer rules

- Retrieved passages are the primary source; the model must say when they do not
  support an answer.
- Never show PDF filenames or page numbers in an answer.
- Include at least one worked example for every topic explained.
- Never invent missing numerical values.
- Web-sourced facts must be labelled as web-sourced.

## 7. Tests

- Put tests in `tests/` and name them `test_<behaviour>.py`.
- Test behaviour, not implementation details.
- Retrieval, caching, and prompt construction should be testable without a real
  Gemini call. Use a stub client pool.
- New features should add at least one test that would fail before the change.

## 8. Security

- Never commit API keys, `.env` files, private PDFs, or notebook outputs with
  secrets.
- Do not log full prompts or uploaded file contents by default.
- Keep upload limits in place (`MAX_PDF_UPLOAD_MB`, `MAX_PDF_PAGES`).
- Validate uploaded files before writing or parsing them.

## 9. Commits and pull requests

- Write commit messages in the imperative mood: `Add PDF upload cache`,
  `Fix BM25 zero-score fallback`.
- Keep unrelated changes in separate commits.
- A pull request should include:
  - what changed and why;
  - how it was tested (`ruff check .`, `pytest`);
  - any new environment variable added to `.env.example` and the README table;
  - screenshots for UI changes.
