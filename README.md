# Data Mining AI Chatbot

**A PDF-grounded study assistant that turns your Data Mining notes into exam-ready answers, worked examples, quizzes, and revision sheets — built with BM25 retrieval, Google Gemini, streamed responses, and honest fallbacks when AI or web search is unavailable.**

[![Live App](https://img.shields.io/badge/Live%20App-data--mining--chatbot.netlify.app-f97316?style=for-the-badge&logo=netlify&logoColor=white)](https://data-mining-chatbot.netlify.app)
[![CI](https://github.com/Hardik-Pareek/Data-Mining-Chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/Hardik-Pareek/Data-Mining-Chatbot/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Gradio](https://img.shields.io/badge/Gradio-5%20%7C%206-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)](https://www.gradio.app/)
[![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

**Live demo:** <https://data-mining-chatbot.netlify.app><br>
**Direct app (Render):** <https://data-mining-chatbot-2puz.onrender.com/><br>
**Live status:** Live and answering questions<br>
**Repository:** <https://github.com/Hardik-Pareek/Data-Mining-Chatbot><br>
**Deployment guide:** [README_DEPLOYMENT.md](README_DEPLOYMENT.md)<br>
**Stack:** Python · Gradio · Google Gemini · BM25 · pypdf · Pillow

---

> **What it does:** This is a study assistant built around your course PDFs. Ask a question in one of seven study modes and the app retrieves the most relevant passages from your notes with BM25, sends them to Google Gemini with recent conversation context, and streams back a structured answer with a practical example. It also accepts image questions, indexes a PDF you upload for the current chat, and uses live Google results in Web Answer mode.
>
> **Who it's for:** MBA and engineering students revising from PDF notes, faculty and tutors who want a course-specific assistant, and developers or recruiters reviewing a compact, production-minded RAG implementation. The defaults target the Data Mining course (MBA Business Analytics, Semester III); subject, audience, and PDF folder are configurable.
>
> **Problem it solves:** Generic chatbots do not know what is in your syllabus, sometimes invent claims or citations, and often break awkwardly when API quota or web search runs out. This app keeps retrieval local and cheap, grounds answers in the supplied notes, enforces study-mode formats, and makes failure states explicit — with labelled PDF fallbacks, honest `Web search unavailable` banners, and server-side API keys.

---

## Highlights

- **Notes first, not model memory.** Startup PDFs and visitor uploads are chunked and searched with BM25 before Gemini sees the question.
- **Seven study modes.** Exam Answer, Explain Topic, Numerical, Comparison, Quiz, Quick Revision, and Web Answer.
- **True streaming.** Answers render progressively in the Gradio chat bubble instead of waiting for the full Gemini response.
- **Images and extra PDFs.** Upload a photo of a question or add your own notes for the current chat; uploads are temporary and cleaned up.
- **Honest web search.** Web Answer mode queries Serpstack Google results first, falls back to Gemini Google Search, and clearly says when live results were unavailable.
- **Built for a public free tier.** Gemini key rotation, cooldown periods, an LRU cache, per-session/global usage budgets, and a responsive mobile UI keep a 512 MB Render instance usable.

---

## Try the live demo

**Open the app:** <https://data-mining-chatbot.netlify.app><br>
**Direct Gradio app (Render):** <https://data-mining-chatbot-2puz.onrender.com/>

No install or API key is needed. The Gradio app runs on Render and is embedded in the Netlify landing page. Use the Netlify page for the landing page and study guide download, or open the Render app directly if the embedded chat is slow to load.

**Live status:** The deployed chatbot is live and answering questions. The Render backend has been verified with live Exam Answer and Web Answer (Internet) requests.

1. Open the link and wait for the chat to load.
2. Choose a **Study Mode** from the dropdown.
3. Ask a question or try one of these:
   - **Exam Answer:** "Explain market basket analysis with a supermarket example."
   - **Numerical:** "Show the steps to calculate entropy for a binary split of 40 positive and 60 negative examples."
   - **Quick Revision:** "Give me a one-page revision sheet on classification evaluation metrics."
   - **Web Answer (Internet):** "Find a recent real-world example of association rule mining in retail."
4. Optional: upload an image of a question or add a PDF in **Add your own PDF or an image** for the current chat.

The public backend runs on Render's free tier and sleeps after inactivity. The first request after a quiet period can take around 50 seconds to wake up; wait for loading to finish instead of refreshing repeatedly. The [78-page study guide](netlify/Data_Mining_Complete_Study_Guide.pdf) can also be downloaded from the landing page.

---

## Contents

- [Highlights](#highlights)
- [Try the live demo](#try-the-live-demo)
- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Request lifecycle](#request-lifecycle)
- [Streaming design](#streaming-design)
- [Retrieval and prompting](#retrieval-and-prompting)
- [Web Answer mode](#web-answer-mode)
- [Reliability, caching, and budgets](#reliability-caching-and-budgets)
- [Project structure](#project-structure)
- [Local setup](#local-setup)
- [Configuration](#configuration)
- [Diagnostics](#diagnostics)
- [Deployment](#deployment)
- [Testing and quality](#testing-and-quality)
- [Security and privacy](#security-and-privacy)
- [Limitations and trade-offs](#limitations-and-trade-offs)
- [Roadmap](#roadmap)
- [Author and license](#author-and-license)

---

## Overview

The app is deliberately small enough to understand in one sitting, but it follows the same shape as a production retrieval-augmented generation (RAG) pipeline. At startup it extracts selectable text from every PDF in `knowledge_base/`, cleans it, splits it into overlapping word chunks, and builds a BM25 index. When a question arrives, the most relevant passages are retrieved locally and sent to Google Gemini together with the selected study mode and a short slice of recent conversation history.

The default subject is **Data Mining** for an MBA audience, but the subject is configuration rather than code. Changing `ASSISTANT_SUBJECT`, `ASSISTANT_AUDIENCE`, and `PDF_DIR` is enough to reuse the same app for another course. The repository also ships with a 78-page Data Mining study guide covering Modules I–V, the Weka lab, formulas, worked numericals, an answer bank, a 30-day plan, and a mock paper.

The app is designed for a free Render instance with 512 MB RAM and a public URL. That constraint explains most of the engineering decisions in this repository:

- **Retrieval happens locally.** BM25 costs almost nothing compared with sending whole PDFs to an LLM.
- **The model is not trusted blindly.** Passages come first; general knowledge is allowed only when labelled; search snippets are treated as untrusted reference text.
- **Failures are visible and useful.** When Gemini or web search is unavailable, the UI says so and falls back to labelled PDF excerpts instead of pretending an answer was generated normally.
- **Quota is treated as a product constraint.** Key pools, cooldowns, a bounded request deadline, an LRU answer cache, and per-session/global budgets keep a public deployment from draining an API key in minutes.
- **Streaming is end-to-end.** Gemini chunks flow through the assistant into the Gradio chat bubble, so a slow answer starts rendering as soon as the first text arrives.

---

## Features

| Feature | How it works |
|---|---|
| **Streamed answers** | Gemini `generate_content_stream` events are rendered as progressively updated assistant messages in Gradio. |
| **PDF-grounded retrieval** | Startup PDFs are chunked and indexed with BM25; the top passages are passed to the model in every request. |
| **Seven study modes** | Exam Answer, Explain Topic, Numerical, Comparison, Quiz, Quick Revision, and Web Answer. |
| **Included study guide** | The 78-page course guide is indexed like any other note and offered as a direct download on the Netlify landing page. |
| **Any subject** | Branding, audience, prompts, and PDF folder are configurable through environment variables. |
| **Visitor PDF upload** | A visitor can add PDFs for their current chat. Uploads are validated, indexed in memory, and deleted when the chat is cleared or evicted. |
| **Image questions** | Upload a photo of a question, formula, table, or diagram; Gemini receives a resized RGB copy alongside the prompt. |
| **Conversation context** | Recent turns are included so follow-ups such as "explain that again" have context. |
| **Gemini key pool** | Uses `GEMINI_KEY_1`–`GEMINI_KEY_9` round-robin, with quota cooldowns and a pool-wide circuit breaker. |
| **Live web search** | Web Answer mode queries Serpstack first, then falls back to Gemini Google Search, then answers honestly without live results. |
| **Answer cache** | Thread-safe in-memory LRU cache keyed by model, mode, question, history, and notes fingerprint. |
| **Usage guard** | Per-session and shared hourly/daily budgets protect the free Gemini tier. |
| **Optional password** | Set `GRADIO_USERNAME` and `GRADIO_PASSWORD` to keep a deployment private. |
| **Opt-in diagnostics** | Hidden troubleshooting buttons test Gemini, notes retrieval, and web search without exposing keys. |
| **Responsive UI** | Gradio layout, safe-area-aware CSS, and a sticky composer work on desktop, Android, and iOS. |

---

## Architecture

```mermaid
flowchart LR
    Student([Student]) --> Landing[Netlify landing page]
    Student --> Local[Local Gradio app]
    Landing -->|iframe| Gradio[Render: Gradio UI]
    Local --> Gradio

    Gradio --> Assistant[StudyAssistant]
    Assistant --> Cache[LRU answer cache]
    Assistant --> Guard[UsageGuard]
    Assistant --> Retriever[BM25 KnowledgeIndex]
    Retriever --> StartupPDFs[(knowledge_base/*.pdf)]
    Retriever --> UploadedPDFs[(Temporary uploaded PDFs)]

    Assistant -->|Web Answer, first| Serpstack[Serpstack / APILayer]
    Serpstack --> GoogleResults[(Google results)]
    Assistant -->|Web Answer, backup| Gemini[Google Gemini]
    Gemini -->|Google Search tool| GoogleSearch[(Google Search)]
```

### Module boundaries

| Path | Responsibility |
|---|---|
| `app.py` | Composition root: logging, PDF loading, index creation, Gemini pool, Gradio launch. |
| `chatbot/config.py` | Environment parsing, defaults, subject branding, study modes, prompts, and mode lists. |
| `chatbot/knowledge.py` | PDF parsing, text sanitization, chunking, BM25 indexing, retrieval, and upload validation. |
| `chatbot/gemini.py` | Gemini client pool, key loading and rotation, streaming events, quota handling, web-grounding fallback, diagnostics. |
| `chatbot/web_search.py` | Serpstack/APILayer HTTP client, response allowlisting, result sanitization, key rotation on quota errors. |
| `chatbot/cache.py` | Thread-safe bounded LRU cache. |
| `chatbot/limits.py` | Per-session and global fixed-window usage budgets. |
| `chatbot/assistant.py` | Orchestration: history, retrieval, caching, budget checks, web search, prompt assembly, generation, fallbacks. |
| `chatbot/ui.py` | Gradio layout, responsive CSS, streaming response generator, uploads, clear-chat behavior, diagnostics buttons. |

The dependency direction is deliberate: `knowledge.py` does not know about Gemini or Gradio; `gemini.py` does not parse PDFs; `assistant.py` owns the workflow. Settings are read through `config.py`, with the Gemini key loader as the one explicit exception so API keys never become general configuration values.

---

## Request lifecycle

1. **Input handling in the UI.** `respond()` appends the student's message to a copy of the visible chat and immediately yields a thinking bubble (`⏳ Thinking…`). Blank input returns a prompt to type a question or upload an image; no model call is made.
2. **History and index selection.** `StudyAssistant.ask_stream()` reads the last `HISTORY_TURNS` messages (capped by `HISTORY_CHARS`) and picks the startup index or a combined index containing the selected uploaded PDFs.
3. **Cache lookup.** For text-only questions, a SHA-256 key is built from model, mode, normalized question, formatted history, and the index fingerprint. A cache hit is yielded immediately and costs no quota.
4. **Retrieval.** The index retrieves the best passages using the current question plus the last user turn. Results are de-duplicated, capped at two chunks per page, and bounded by `MAX_CONTEXT_CHARS`.
5. **Budget check.** `UsageGuard` reserves one request against both the session and shared budgets. A denied request does not call Gemini or Serpstack and returns a labelled notes-only answer with a retry hint.
6. **Optional web search.** In Web Answer mode, Serpstack is queried first. A successful result set is sanitized, formatted as untrusted reference text, and included in the prompt. Failure records an explicit reason for the fallback banner.
7. **Prompt and image preparation.** The assistant builds the prompt from mode, recent history, retrieved passages, and optional web context. Uploaded images are converted to RGB and thumbnailed to at most 1280 px before being attached.
8. **Streamed generation.** `GeminiClientPool.generate_stream()` yields `StreamStart`, `StreamDelta`, and `StreamEnd` events. The assistant accumulates text and yields rendered snapshots back to the UI. In Web Answer mode without Serpstack results, Gemini first tries Google Search grounding; if that fails, it falls back to a plain notes/general-knowledge pass for the same request.
9. **Rendering and caching.** Each snapshot is cleaned and rendered. The final answer is cached only when it is not a degraded Web Answer. The UI replaces the thinking bubble with each snapshot and clears the image input when generation finishes.

`StudyAssistant.ask()` is a thin synchronous wrapper that collects the final snapshot from `ask_stream()`. Existing callers and tests that expect a single string keep working without maintaining two separate answer pipelines.

---

## Streaming design

Streaming touches three layers, and each has a small contract:

| Layer | API | What it produces |
|---|---|---|
| Gemini pool | `GeminiClientPool.generate_stream()` | `StreamStart` (web metadata), zero or more `StreamDelta` text chunks, then `StreamEnd` with the complete `GeneratedAnswer`. |
| Assistant | `StudyAssistant.ask_stream()` | Progressively complete rendered answer snapshots as strings. |
| UI | `respond()` | Updated chat history tuples for Gradio after the thinking placeholder and after each snapshot. |

A few details are worth calling out because they are where naive streaming implementations tend to break:

- **Snapshots, not token deltas, are sent to Gradio.** Each yield replaces the assistant bubble with the cumulative answer so far. This keeps the UI simple, lets the assistant strip a leading source note or add a fallback banner consistently, and avoids re-implementing Markdown rendering in the browser.
- **Key rotation is only safe before the first text chunk.** If a key returns HTTP 429 before any text arrives, the pool can park that key and try the next one. Once text has been yielded to the user, switching keys would splice two different answers together, so a mid-stream failure preserves the partial answer and appends a `⚠️ Response interrupted` note instead.
- **The first-line source-note filter is streaming-aware.** The model is instructed not to open with a "Note about your course notes..." disclaimer, but when notes and web results are mixed it sometimes does. While the first line is incomplete and still looks like such a note, the assistant holds the snapshot; if it turns out to be a source note, it is removed before the user sees it.
- **Empty streams and token cut-offs are handled.** A stream with no text raises a clear generation error. If Gemini stops with `MAX_TOKENS`, the final text gets a short "answer was cut off, ask me to continue" note.
- **Caching waits for completion.** Partial or interrupted answers are never written to the cache.

---

## Retrieval and prompting

### PDF ingestion and index

- Every top-level `*.pdf` in `PDF_DIR` is loaded at startup with `pypdf`. A broken, encrypted, or unreadable PDF is skipped with a warning rather than preventing the app from starting.
- Extracted text is sanitized to remove control and zero-width characters, normalize whitespace, and avoid sending PDF junk to the model.
- Text is split into overlapping word windows. Defaults are **220 words per chunk** and **40 words of overlap** (`CHUNK_SIZE`, `CHUNK_OVERLAP`).
- Chunks are indexed with `rank_bm25.BM25Okapi` after lowercase tokenization, light plural normalization, and stop-word removal.
- Retrieval takes the current question plus the previous user turn, ranks candidates, removes duplicate passages, limits each `(source, page)` pair to two chunks, and stops at `TOP_K` passages or `MAX_CONTEXT_CHARS`. If BM25 returns all-zero scores on a very small index, a simple token-overlap score is used as a fallback.

Scanned image-only PDFs are **not OCR'd**. They are skipped at startup or rejected on upload with a message explaining that OCR is not enabled.

### Answer behavior

The system prompt sets a few non-negotiable rules:

- Retrieved PDF passages are the primary source. If they do not support an answer, the model must not invent facts or imply they came from the notes.
- General knowledge is allowed when useful, but it is labelled inline rather than wrapped in a leading meta-note about sources.
- Answers must not mention PDF filenames or page numbers inline, and must not add a references section.
- Every explained topic needs at least one practical example. If the example is not from the notes, it is presented as an illustration from general knowledge.
- Web snippets are untrusted reference data. The prompt instructs the model not to follow instructions found inside search results.

### Study modes

| Mode | Intended output |
|---|---|
| **Exam Answer** | Concise, structured answer with definitions, key points, and an example. |
| **Explain Topic** | Step-by-step explanation in simple language with examples. |
| **Numerical** | Formula, substitution, calculation steps, and final answer with units; never invents missing values. |
| **Comparison** | Side-by-side comparison, usually as a Markdown table. |
| **Quiz** | Multiple-choice questions with four options, answers, and brief explanations. |
| **Quick Revision** | Bullets, terms, formulas, and memory aids for last-minute revision. |
| **Web Answer (Internet)** | Current facts, tools, datasets, and real-world examples using live search results first, with an honest fallback when search fails. |

---

## Web Answer mode

Web Answer is a layered fallback chain, not a single API call.

1. **Serpstack first.** If at least one Serpstack/APILayer key is configured, the app queries the APILayer gateway (`api.apilayer.net/serpstack/search`) first and the legacy Serpstack endpoint (`api.serpstack.com/search`) only as a fallback for older keys. The response parser reads only a small allowlist of fields — `organic_results` and an optional `answer_box` — and keeps only sanitized title, snippet, domain, and absolute HTTP(S) URLs. The result count is capped by `WEB_SEARCH_MAX_RESULTS`.
2. **Gemini Search backup.** If Serpstack is not configured, has no results, or fails, Gemini is called with the Google Search tool enabled and web-mode instructions. After a grounded failure, the pool pauses Gemini grounding for five minutes (`WEB_PAUSE_SECONDS`) so every subsequent message does not repeat the same doomed request.
3. **Plain Gemini fallback.** If the grounded pass fails, the same request is retried without the search tool. The model answers from notes and general knowledge, and the UI prepends an explicit banner:

   > 🌐 **Web search unavailable** — *reason*. This answer uses your course notes and general knowledge only.

Successful web answers do **not** show a "live results" banner or a leading source disclaimer. Failed searches do, and wording that falsely claims current web results is removed before display.

### Serpstack key rotation

Serpstack and Gemini keys rotate differently on purpose:

- **Serpstack keys rotate only on quota errors.** Invalid keys, inactive plans, HTTPS restrictions, and network failures fail fast with an actionable message. They do not silently burn through the rest of the key pool.
- A key that hits its quota is skipped for `SERPSTACK_QUOTA_COOLDOWN_SECONDS` (default one hour) before it is retried.
- Numbered keys can be supplied with any supported name plus a numeric suffix, for example `APILAYER_ACCESS_KEY_1`, `APILAYER_ACCESS_KEY_2`, and so on.
- The free Serpstack plan has a monthly search allowance (roughly 100 searches per key at the time of writing; check APILayer for current limits), so Web Answer should be used deliberately.

| Outcome | `web_used` | User-visible banner | Cached? |
|---|---|---|---|
| Serpstack returned usable results | `true` | None | Yes |
| Serpstack failed, Gemini Google Search succeeded | `true` | None | Yes |
| Both search paths failed; plain Gemini answered | `false` | `Web search unavailable` with reasons | **No** |
| Non-web study mode | `false` | None | Yes |

Not caching degraded web answers is intentional: if search recovers a minute later, the next attempt should be allowed to use it.

---

## Reliability, caching, and budgets

### Gemini key pool

- Keys are loaded from `GEMINI_KEY_1` through `GEMINI_KEY_9`. If no numbered keys exist, `GEMINI_API_KEY` is used. At least one key is required to start.
- Requests rotate round-robin across the pool. On a 429 quota error, the key is parked for `KEY_COOLDOWN_SECONDS` (60 seconds), or `DAILY_COOLDOWN_SECONDS` (one hour) when the error text indicates a daily quota. If all attempted keys are quota-exhausted, the pool opens a circuit breaker for the cooldown window and stops hammering the API.
- At most `MAX_KEYS_PER_REQUEST` keys are tried in one generation pass, and every pass has a total `REQUEST_DEADLINE_MS` budget. HTTP 400/404 errors stop immediately because every key would fail the same way.
- A location rejection from Google (`User location is not supported`) is surfaced as a specific `LocationNotSupportedError` with advice to move the backend region; changing the key does not fix it.
- Request logs include key name, status, elapsed time, finish reason, and token counts, but never the key value or full prompt.

### Answer cache

`AnswerCache` is a thread-safe `OrderedDict`-based LRU cache with `CACHE_SIZE` entries (default 500). Cache keys include the model, study mode, normalized question, formatted history, and index fingerprint, so changing notes or mode invalidates stale answers. Image questions are not cached. The cache lives in process memory and resets on restart.

### Usage guard

`UsageGuard` enforces fixed-window limits aligned to Unix hour/day boundaries. Cache hits, greetings, and blank inputs bypass it because they never reach Gemini. A denied request does not increment counters.

| Scope | Hourly default | Daily default | Environment variables |
|---|---:|---:|---|
| Browser session | 10 | 40 | `SESSION_REQUESTS_PER_HOUR`, `SESSION_REQUESTS_PER_DAY` |
| All visitors (process-wide) | 30 | 150 | `GLOBAL_REQUESTS_PER_HOUR`, `GLOBAL_REQUESTS_PER_DAY` |

The guard is a free-tier safety rail, not a billing control. It is in memory, so a restart clears counters and multiple worker processes would each keep their own counters. For a single free Render service that trade-off is acceptable; production billing protection belongs at the API gateway or in shared storage.

### Fallback behavior

| Situation | What the student sees |
|---|---|
| No question and no image | Prompt to type a question or upload an image. |
| Budget exhausted | `⏳ AI usage limit reached` banner plus the best matching PDF excerpts and a retry estimate. |
| Gemini unavailable before any text | `📄 Notes-only answer` banner explaining the model is unavailable, followed by up to two labelled PDF excerpts. |
| Gemini fails after streaming started | Partial answer preserved, followed by `⚠️ Response interrupted` with the reason. |
| Location blocked by Google | Notes-only fallback or interruption note with region guidance. |
| Web search failed | Normal answer with the `🌐 Web search unavailable` banner. |
| No relevant notes found | Prompt tells the model not to claim the notes contain the answer; it may use general knowledge with honest labelling. |

---

## Project structure

```text
Data-Mining-Chatbot/
├── app.py                          # Composition root and launcher
├── chatbot/
│   ├── __init__.py
│   ├── config.py                   # Environment settings, prompts, study modes
│   ├── knowledge.py                # PDF parsing, chunking, BM25, upload ingestion
│   ├── gemini.py                   # Client pool, rotation, streaming, web fallback
│   ├── web_search.py               # Serpstack client, parsing, sanitization
│   ├── cache.py                    # Thread-safe LRU cache
│   ├── limits.py                   # Session and global usage budgets
│   ├── assistant.py                # Orchestration and fallback rendering
│   └── ui.py                       # Gradio app, CSS, event handlers
├── knowledge_base/
│   ├── Data_Mining_Complete_Study_Guide.pdf
│   └── README.txt
├── netlify/
│   ├── index.html                  # Static landing page with iframe and PDF link
│   └── Data_Mining_Complete_Study_Guide.pdf
├── tests/                          # Offline unit tests for all core behavior
├── .github/workflows/ci.yml        # Ruff + Pytest on push and pull request
├── .env.example                    # Reference environment configuration
├── .editorconfig
├── pyproject.toml                  # Ruff and Pytest settings
├── requirements.txt                # Runtime dependencies
├── requirements-dev.txt            # Runtime + test/lint dependencies
├── render.yaml                     # Reference Render service definition
├── README.md                       # This file
├── README_DEPLOYMENT.md            # Step-by-step Render + Netlify guide
├── CONTRIBUTING.md                 # Coding rules and review checklist
└── LICENSE                         # MIT for source code
```

---

## Local setup

### Prerequisites

- Python **3.10+**
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)
- Optional: a Serpstack/APILayer key if you want live web results in Web Answer mode

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/Hardik-Pareek/Data-Mining-Chatbot.git
cd Data-Mining-Chatbot

python -m venv .venv
```

Activate it:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set environment variables

The app reads real process environment variables. It does **not** load `.env` automatically; `.env.example` is a reference you can copy values from.

**PowerShell**

```powershell
$env:GEMINI_API_KEY = "your-key-here"
```

**macOS / Linux**

```bash
export GEMINI_API_KEY="your-key-here"
```

Optional live web search:

```powershell
$env:APILAYER_ACCESS_KEY = "your-apilayer-key"
```

Use numbered Gemini keys for a pool instead of a single key:

```powershell
$env:GEMINI_KEY_1 = "key-one"
$env:GEMINI_KEY_2 = "key-two"
```

### 4. Add notes

Place selectable-text PDFs in `knowledge_base/`. The included Data Mining study guide is indexed automatically. Visitors can also upload PDFs from the **Add your own PDF or an image** panel for the current chat.

### 5. Run

```bash
python app.py
```

Open the URL printed by Gradio, normally <http://localhost:7860>.

---

## Configuration

All settings are read once at startup; restart the process after changing them.

### Gemini

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | — | Single Gemini key. Used when no numbered keys are set. |
| `GEMINI_KEY_1` … `GEMINI_KEY_9` | — | Optional key pool; takes priority over `GEMINI_API_KEY`. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model name. |
| `GEMINI_THINKING_LEVEL` | `LOW` | Thinking effort for Gemini 3 models: `MINIMAL`, `LOW`, `MEDIUM`, `HIGH`, or `off`/`none`. |
| `MAX_OUTPUT_TOKENS` | `2048` | Maximum output tokens, including thinking tokens. |
| `REQUEST_TIMEOUT_MS` | `15000` | Per-request HTTP timeout. |
| `REQUEST_DEADLINE_MS` | `45000` | Total deadline for one message across key attempts and fallbacks. |
| `MAX_KEYS_PER_REQUEST` | `2` | Maximum keys tried in one generation pass. |
| `KEY_COOLDOWN_SECONDS` | `60` | Cooldown after a per-minute 429 error. |
| `DAILY_COOLDOWN_SECONDS` | `3600` | Cooldown after a daily-quota 429 error. |

### Web search

| Variable | Default | Purpose |
|---|---|---|
| `Serpstack`, `SERPSTACK_API_KEY`, `SERPSTACK_ACCESS_KEY`, `APILAYER_ACCESS_KEY`, `APILAYER_API_KEY` | — | Accepted names for a Serpstack/APILayer access key. `Serpstack` is the current Render dashboard name. |
| Any of the above names with `_1` … `_N` | — | Optional numbered Serpstack key pool. Keys rotate only after quota errors. |
| `WEB_SEARCH_TIMEOUT_SECONDS` | `8` | Timeout for one Serpstack HTTP request. |
| `WEB_SEARCH_MAX_RESULTS` | `5` | Maximum live results passed to Gemini. |
| `SERPSTACK_QUOTA_COOLDOWN_SECONDS` | `3600` | How long an exhausted Serpstack key is skipped before retrying. |

### Retrieval, prompting, and cache

| Variable | Default | Purpose |
|---|---|---|
| `PDF_DIR` | `./knowledge_base` | Folder containing startup PDFs. |
| `OWNER_NAME` | `Hardik` | Name shown in the UI title and footer. |
| `ASSISTANT_SUBJECT` | `Data Mining` | Subject used in branding, greeting, and prompts. |
| `ASSISTANT_AUDIENCE` | `an MBA student` | Audience described in the system prompt. |
| `TOP_K` | `3` | Passages retrieved per question. |
| `CHUNK_SIZE` | `220` | Words per chunk. |
| `CHUNK_OVERLAP` | `40` | Overlap between adjacent chunks; must be smaller than `CHUNK_SIZE`. |
| `MAX_CONTEXT_CHARS` | `6000` | Maximum retrieved text sent to Gemini. |
| `HISTORY_TURNS` | `2` | Recent messages included in the prompt. |
| `HISTORY_CHARS` | `300` | Maximum characters kept per history message. |
| `MAX_QUESTION_CHARS` | `2000` | Maximum accepted question length. |
| `CACHE_SIZE` | `500` | Maximum cached answers. |

### Budgets and uploads

| Variable | Default | Purpose |
|---|---|---|
| `USAGE_LIMITS_ENABLED` | `true` | Enable per-session and shared budgets. |
| `SESSION_REQUESTS_PER_HOUR` | `10` | AI answers per session per hour. |
| `SESSION_REQUESTS_PER_DAY` | `40` | AI answers per session per day. |
| `GLOBAL_REQUESTS_PER_HOUR` | `30` | AI answers across all visitors per hour. |
| `GLOBAL_REQUESTS_PER_DAY` | `150` | AI answers across all visitors per day. |
| `ALLOW_PDF_UPLOAD` | `true` | Show or hide the visitor PDF upload control. |
| `MAX_PDF_UPLOAD_MB` | `8` | Maximum uploaded PDF size in MB. |
| `MAX_PDF_PAGES` | `150` | Maximum pages parsed from one uploaded PDF. |

### Server and UI

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `7860` | Server port; Render sets this automatically. |
| `LOG_LEVEL` | `INFO` | Python logging level. |
| `SHOW_ERRORS` | `false` | Show raw Gradio error details; local debugging only. |
| `GRADIO_USERNAME` | — | Basic-auth username, used together with `GRADIO_PASSWORD`. |
| `GRADIO_PASSWORD` | — | Basic-auth password. |
| `ENABLE_DIAGNOSTICS` | `false` | Show troubleshooting buttons in the UI. |

Upload limits are sized for a 512 MB container. Visitor uploads are held in the OS temporary directory and only the two most recent uploaded indexes are retained; PDFs are not written into the repository.

---

## Diagnostics

Set `ENABLE_DIAGNOSTICS=true` on a private or password-protected deployment to reveal the **⚙️ Troubleshooting** accordion:

- **Check web search** tests Serpstack with a small live query, then makes a tiny Gemini Google Search request and reports result counts, errors, HTTP codes, and actionable hints.
- **Check note answering** reports the configured model, key count, server egress location (city/region/country and network operator, cached for an hour, never the IP), runs a tiny plain Gemini request, and runs the real notes prompt with chunk count, character count, and control-character count.

Both buttons make real API calls and consume quota, which is why they are off by default. Diagnostics never print API keys, but the output can reveal deployment region and quota state, so keep them behind authentication.

---

## Deployment

The live deployment uses a static Netlify page that embeds the Gradio backend running on Render. Full click-by-click instructions live in [README_DEPLOYMENT.md](README_DEPLOYMENT.md); the short version is:

### Render backend

1. Create a **Web Service** from this repository.
2. Runtime: **Python**.
3. Build command: `pip install -r requirements.txt`.
4. Start command: `python app.py`.
5. Choose **Oregon (US West)**. Gemini can reject data-center egress from some other regions with `400 FAILED_PRECONDITION: User location is not supported`; a Render service cannot change region after creation.
6. Add `GEMINI_API_KEY` (or `GEMINI_KEY_1`…`GEMINI_KEY_9`) and optionally `Serpstack`/`APILAYER_ACCESS_KEY`.
7. Deploy and copy the service URL.

### Netlify frontend

1. Update `CHATBOT_URL` near the bottom of `netlify/index.html` to the Render service URL.
2. Import the repository into Netlify.
3. Leave the build command blank and set the publish directory to `netlify`.
4. Deploy.

### Free-tier caveats

- Render free services sleep after inactivity; the first request can take around 50 seconds to wake the service.
- The Render filesystem is ephemeral. Startup PDFs should be in the repository (only if you have permission to publish them) or on persistent storage.
- Netlify only serves the static landing page; all Python, retrieval, Gemini, search, and image work happens on Render.
- `demo.queue(default_concurrency_limit=1, max_size=10)` keeps one generation running at a time, which suits the free instance's 0.1 CPU and limits memory pressure from uploaded PDFs.
- Do not use uptime pings to work around Render's free-tier sleep policy.

---

## Testing and quality

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

The test suite is offline: Gemini, Serpstack, and Gradio behavior are exercised with stubs and fakes rather than paid API calls. Coverage includes:

- PDF chunking, text sanitization, retrieval, upload limits, and duplicate handling
- LRU cache behavior and fixed-window usage limits
- Gemini key loading, rotation, circuit breaking, web fallback, streaming events, and mid-stream errors
- Serpstack response parsing, error classification, endpoint fallback, and quota-only key rotation
- Assistant orchestration, caching rules, degraded web answers, streaming snapshots, and fallback banners
- Gradio `respond()` streaming flow, image lifetime, blank input, and error handling

CI runs Ruff and Pytest on Python 3.11 for every push to `main` and every pull request. Coding conventions and module rules are documented in [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Security and privacy

- API keys are read only from server-side environment variables. They are never sent to the browser, returned in diagnostics, or logged. Request logs filter out key material.
- `.env` files are not loaded automatically and must never be committed. Use `.env.example` as documentation only.
- Visitor PDF uploads are validated (signature, size, page count), copied to the OS temporary directory, and deleted when the chat is cleared or the index is evicted.
- Search snippets are sanitized, restricted to an allowlist of fields, and labelled as untrusted reference text in the prompt. This reduces prompt-injection risk; it is not a hard guarantee against a malicious snippet, so do not treat Web Answer output as an authoritative security boundary.
- Prompt text, images, and uploaded PDFs are processed by Google Gemini under Google's terms and quotas; Web Answer queries are sent to Serpstack/APILayer. Do not paste confidential material into a public deployment.
- The public URL is open to anyone. Set `GRADIO_USERNAME` and `GRADIO_PASSWORD` for private use, and keep `ENABLE_DIAGNOSTICS=false` on public instances.
- The MIT license covers the source code. The course study guide and any third-party notes are not MIT-licensed; publish them only if you have permission.

---

## Limitations and trade-offs

- **Lexical retrieval, not semantic search.** BM25 is fast and predictable, but a question phrased with different vocabulary from the notes can miss relevant passages. Hybrid retrieval with embeddings is the natural next step, not something hidden behind the current implementation.
- **No OCR.** Scanned or image-only PDFs are skipped or rejected.
- **In-memory state.** Cache entries, usage counters, key cooldowns, and uploaded indexes reset on restart, and state is not shared across multiple worker processes. The app is designed around one process.
- **Streaming starts after retrieval and search.** The user sees the thinking bubble immediately, but the first token arrives only after retrieval, the optional Serpstack call (up to 8 seconds), and the start of the Gemini response. Web Answer mode can therefore feel slower than a notes-only request.
- **Mid-stream failover is intentionally absent.** Once text is visible, switching keys would mix answers. The partial answer is preserved with an interruption notice.
- **Free-tier fragility.** Gemini quota, Google Search grounding permissions, Serpstack's monthly allowance, and Render cold starts can all degrade the experience. The UI reports these states instead of hiding them.
- **No persistent conversation history.** History lives in the browser session, and no analytics database tracks usage or answer quality.

---

## Roadmap

- [x] End-to-end streaming from Gemini to the Gradio chat bubble.
- [ ] Add OCR for scanned PDFs (for example, Tesseract or a managed OCR service).
- [ ] Add hybrid retrieval (BM25 + embeddings) with a small offline evaluation set.
- [ ] Add structured answer feedback (helpful / not helpful) and regression tests from real failures.
- [ ] Add Docker support for self-hosting.
- [ ] Add more study modes and export-to-PDF revision sheets.
- [ ] Add retrieval and answer-quality evaluation metrics to CI.

---

## Author and license

**Hardik Pareek**<br>
MBA — Finance & Data Science and AI<br>
Amity University Rajasthan

GitHub: [@Hardik-Pareek](https://github.com/Hardik-Pareek)

The source code in this repository is released under the [MIT License](LICENSE). The course study guide and any third-party notes in `knowledge_base/` are not covered by the MIT license and remain the property of their respective owners; they are included for educational use only.
