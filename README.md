# 📚 Data Mining AI Chatbot

> A PDF-grounded study assistant built for the Data Mining course (MBA Business Analytics, Semester III) — and reusable for any course notes. Answers cite nothing inline, include worked examples, and can use live web search when asked.

[![Live App](https://img.shields.io/badge/Live%20App-data--mining--chatbot.netlify.app-f97316?style=for-the-badge&logo=netlify&logoColor=white)](https://data-mining-chatbot.netlify.app)
[![CI](https://github.com/Hardik-Pareek/Data-Mining-Chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/Hardik-Pareek/Data-Mining-Chatbot/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Gradio](https://img.shields.io/badge/Gradio-5%20%7C%206-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)](https://www.gradio.app/)
[![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

**Live chatbot:** <https://data-mining-chatbot.netlify.app><br>
**Repository:** <https://github.com/Hardik-Pareek/Data-Mining-Chatbot><br>
**Stack:** Python · Gradio · Google Gemini · BM25 retrieval · pypdf

---

## Overview

This project is a study assistant built around **your PDF notes**, not around a generic chatbot. At startup it extracts text from every PDF in `knowledge_base/`, splits the text into overlapping chunks, and builds a BM25 search index. When a student asks a question, the most relevant passages are retrieved and passed to **Google Gemini** together with the selected study mode and recent conversation context.

The default subject is **Data Mining**, but the app is deliberately subject-agnostic:

- change `ASSISTANT_SUBJECT` to reuse it for another course;
- point `PDF_DIR` at another notes folder;
- or let a visitor upload their own PDF directly in the UI.

The result is a small, deployable RAG (retrieval-augmented generation) application that runs locally or on Render.

---

## Key Features

| Feature | What it does |
|---|---|
| **PDF-grounded answers** | Retrieves the best note passages with BM25 before calling Gemini. |
| **Study guide included** | Ships a 78-page course guide (every module, formula, numerical, answer bank, 30-day plan and mock paper) with bookmarks; download it from the Netlify page. |
| **Any subject** | `ASSISTANT_SUBJECT`, `ASSISTANT_AUDIENCE`, and `PDF_DIR` make the app reusable beyond Data Mining. |
| **Upload a PDF in the chat** | Visitors can add a PDF for their own session; it is indexed in memory, never committed to the repo. |
| **Seven study modes** | Exam Answer, Explain Topic, Numerical, Comparison, Quiz, Quick Revision, and Web Answer. |
| **Image questions** | Upload a photo of a question, formula, table, or diagram and ask Gemini to solve it. |
| **Conversation memory** | Recent turns are included so follow-ups like “explain that again” still work. |
| **Multi-key rotation** | Uses `GEMINI_KEY_1` … `GEMINI_KEY_9` in round-robin order and cools down keys after quota errors. |
| **Live web search** | Web Answer mode uses Serpstack Google results first, then Gemini Google Search as a backup; if both fail, the app says so honestly. |
| **Answer cache** | LRU cache for repeated questions, keyed by notes, mode, and conversation context. |
| **Defensive startup** | A broken or scanned PDF is skipped with a warning instead of crashing the whole app. |
| **Optional password** | Set `GRADIO_USERNAME` and `GRADIO_PASSWORD` to keep a deployment private. |
| **Quality tooling** | Ruff, Pytest, type hints, and documented naming rules. |

---

## Architecture

```mermaid
flowchart LR
    Student([Student]) --> Netlify[Netlify landing page]
    Student --> Local[Local Gradio app]
    Netlify -->|embedded iframe| Render[Gradio app on Render]

    Render --> Assistant[StudyAssistant]
    Local --> Assistant

    Assistant --> Retriever[BM25 retriever]
    Retriever --> Notes[(knowledge_base/*.pdf)]
    Retriever --> Upload[(Session PDF upload)]

    Assistant --> Cache[Answer cache]
    Assistant --> Gemini[Google Gemini]
    Assistant -->|Web Answer mode| Serpstack[Serpstack API]
    Serpstack --> Google[Google search results]
    Gemini -->|Web Answer backup| Google

    Assistant --> UI[Gradio chat UI]
    UI --> Student
```

### Request flow

1. A PDF is loaded and its text is cleaned, chunked, and indexed with BM25.
2. The student's question (plus the previous user turn) becomes the retrieval query.
3. The top passages are de-duplicated and capped by `MAX_CONTEXT_CHARS`.
4. In Web Answer mode, Serpstack fetches live Google results first; Gemini Search is tried only as a backup.
5. A prompt containing the passages, optional live results, mode, and recent history is sent to Gemini.
6. The answer is cached and rendered in the Gradio chat window.

---

## Project Structure

```text
Data-Mining-Chatbot/
├── app.py                      # Composition root: logging, index, pool, launch
├── chatbot/
│   ├── __init__.py
│   ├── config.py               # Env vars, defaults, system prompt, study modes
│   ├── knowledge.py            # PDF loading, chunking, BM25, PDF uploads
│   ├── gemini.py               # Client pool, key rotation, Google Search backup
│   ├── web_search.py           # Serpstack Google results for Web Answer
│   ├── cache.py                # Thread-safe LRU answer cache
│   ├── assistant.py            # Retrieval + generation + caching
│   └── ui.py                   # Gradio layout and event handlers
├── knowledge_base/             # Course PDFs indexed at startup
│   ├── Data_Mining_Complete_Study_Guide.pdf
│   └── README.txt
├── netlify/                    # Public landing page + direct PDF download
│   ├── index.html
│   └── Data_Mining_Complete_Study_Guide.pdf
├── tests/                      # Offline unit tests
├── .github/workflows/ci.yml    # Ruff + Pytest on every push
├── .env.example
├── .editorconfig
├── pyproject.toml              # Ruff + Pytest configuration
├── requirements.txt
├── requirements-dev.txt
├── render.yaml
├── README.md
├── README_DEPLOYMENT.md        # Render + Netlify walkthrough
└── CONTRIBUTING.md             # Coding and naming rules
```

---

## Quick Start (Local)

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/Hardik-Pareek/Data-Mining-Chatbot.git
cd Data-Mining-Chatbot

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure a Gemini API key

Get a key from [Google AI Studio](https://aistudio.google.com/apikey), then set it in your shell.

**PowerShell**

```powershell
$env:GEMINI_API_KEY = "your-key-here"
```

**macOS / Linux**

```bash
export GEMINI_API_KEY="your-key-here"
```

Copy `.env.example` to `.env` for reference, but the app reads real environment variables — it does not load `.env` automatically. Never commit a real key.

### 4. Add your PDFs

Put readable (selectable-text) PDFs in `knowledge_base/`. The app indexes every `*.pdf` at startup. You can also use the **Add your own PDF notes** control in the UI for a session-only upload.

The repository already includes `knowledge_base/Data_Mining_Complete_Study_Guide.pdf`, a 78-page guide covering Modules I–V, the Weka lab, formulas, worked numericals, an exam answer bank, a 30-day study plan and a full mock paper with marking scheme. It has a clickable contents page and PDF bookmarks for every part and section, is indexed like any other note, and the Netlify landing page offers a direct PDF download.

### 5. Run

```bash
python app.py
```

Open the local URL printed by Gradio (default: <http://localhost:7860>).

---

## Configuration

All settings are optional except a Gemini key. Values are read once at startup.

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | — | Single Gemini key. |
| `GEMINI_KEY_1` … `GEMINI_KEY_9` | — | Optional key pool; takes priority over `GEMINI_API_KEY`. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model name. |
| `GEMINI_THINKING_LEVEL` | `LOW` | Thinking effort for Gemini 3 models (`MINIMAL`, `LOW`, `MEDIUM`, `HIGH`, or `off`). |
| `Serpstack` | — | Serpstack access key for real Google results in Web Answer mode. `SERPSTACK_API_KEY`, `SERPSTACK_ACCESS_KEY`, `APILAYER_ACCESS_KEY`, and `APILAYER_API_KEY` also work. One collective APILayer key works for every enabled product; each product keeps its own quota. |
| `APILAYER_ACCESS_KEY_1` … `APILAYER_ACCESS_KEY_N` | — | Optional Serpstack-only key pool. Numbered keys rotate **only after a quota error**; invalid keys and network failures are surfaced instead of skipped. |
| `WEB_SEARCH_TIMEOUT_SECONDS` | `8` | Timeout for one Serpstack request. |
| `WEB_SEARCH_MAX_RESULTS` | `5` | Number of live results passed to Gemini. |
| `SERPSTACK_QUOTA_COOLDOWN_SECONDS` | `3600` | How long an exhausted key is skipped before it is tried again. |
| `PDF_DIR` | `./knowledge_base` | Folder containing startup PDFs. |
| `OWNER_NAME` | `Hardik` | Name shown in the UI. |
| `ASSISTANT_SUBJECT` | `Data Mining` | Subject used in the brand, greeting, and prompt. |
| `ASSISTANT_AUDIENCE` | `an MBA student` | Audience described in the system prompt. |
| `TOP_K` | `3` | Passages retrieved per question. |
| `CHUNK_SIZE` | `220` | Words per retrieval chunk. |
| `CHUNK_OVERLAP` | `40` | Overlap between chunks. |
| `MAX_CONTEXT_CHARS` | `6000` | Maximum retrieved text sent to Gemini. |
| `HISTORY_TURNS` | `2` | Previous messages included in the prompt. |
| `HISTORY_CHARS` | `300` | Characters kept per previous message. |
| `MAX_QUESTION_CHARS` | `2000` | Question length limit. |
| `CACHE_SIZE` | `500` | Maximum cached answers. |
| `MAX_OUTPUT_TOKENS` | `2048` | Gemini response limit, including thinking tokens. |
| `REQUEST_TIMEOUT_MS` | `15000` | Per-request timeout. |
| `REQUEST_DEADLINE_MS` | `45000` | Total time one message may spend trying keys. |
| `MAX_KEYS_PER_REQUEST` | `2` | Keys tried per generation pass before giving up. |
| `KEY_COOLDOWN_SECONDS` | `60` | Key pause after a per-minute 429. |
| `DAILY_COOLDOWN_SECONDS` | `3600` | Key and pool pause after a per-day 429. |
| `USAGE_LIMITS_ENABLED` | `true` | Enable the per-session and shared request budgets. |
| `SESSION_REQUESTS_PER_HOUR` | `10` | AI answers one browser session may request per hour. |
| `SESSION_REQUESTS_PER_DAY` | `40` | AI answers one browser session may request per day. |
| `GLOBAL_REQUESTS_PER_HOUR` | `30` | AI answers all visitors may request per hour. |
| `GLOBAL_REQUESTS_PER_DAY` | `150` | AI answers all visitors may request per day. |
| `ALLOW_PDF_UPLOAD` | `true` | Show the session PDF upload control. |
| `MAX_PDF_UPLOAD_MB` | `8` | Upload size limit. |
| `MAX_PDF_PAGES` | `150` | Pages parsed from an uploaded PDF. |
| `GRADIO_USERNAME` | — | Basic-auth username (set with password). |
| `GRADIO_PASSWORD` | — | Basic-auth password. |
| `ENABLE_DIAGNOSTICS` | `false` | Show the public troubleshooting buttons (they make real API calls). |
| `SHOW_ERRORS` | `false` | Show raw Gradio error details (local debugging only). |
| `LOG_LEVEL` | `INFO` | Python logging level. |
| `PORT` | `7860` | Server port; Render sets this automatically. |

### Free-tier usage guard

AI answers are counted against two fixed-window budgets: one per browser
session and one shared by the whole process. Cached answers and greetings are
free. When a budget is exhausted, the app returns the best matching PDF
passages as a **Notes-only answer** and says when to try again; it never keeps
calling Gemini. The guard uses fixed hour/day windows aligned to the Unix
epoch and is cleared by a restart, which is acceptable for the free tier but
not a hard billing control. Set `USAGE_LIMITS_ENABLED=false` only for local
development.

The troubleshooting buttons are hidden by default because each click makes a
real Gemini request and can drain quota. Set `ENABLE_DIAGNOSTICS=true` on a
private/password-protected deployment if you need them.

---

## Study Modes

| Mode | Best for |
|---|---|
| **Exam Answer** | Concise, structured answers with definitions and key points. |
| **Explain Topic** | Step-by-step explanations in simple language. |
| **Numerical** | Formula → substitution → calculation → final answer. |
| **Comparison** | Side-by-side Markdown tables. |
| **Quiz** | Multiple-choice questions with answers and explanations. |
| **Quick Revision** | Bullet points, terms, formulas, and memory aids. |
| **Web Answer (Internet)** | Current facts, tools, datasets, and real-world examples via Serpstack Google results, with Gemini Search as a backup. |

Every mode is instructed to include at least one practical example and to be honest when the notes do not support an answer. If the notes are silent, the assistant may answer from general knowledge, but it labels that part clearly as **General knowledge**.

**Web Answer (Internet)** uses the Serpstack key from Render Environment to fetch
real Google results before asking Gemini, so it does not depend on Google Search
grounding quota when Serpstack works. If Serpstack is missing, out of quota, or
temporarily down, the app tries Gemini Google Search next. If both fail, it still
answers from your notes and adds a short banner with the reason. With
`ENABLE_DIAGNOSTICS=true`, open **⚙️ Troubleshooting → Check web search** to test
both sources and see the exact Serpstack or Gemini error. The app tries the
APILayer gateway first (correct for one collective key) and the legacy Serpstack
host only as a fallback for older keys. Optional numbered keys rotate only after
one key hits its quota; Web Answer never silently switches to another key for an
invalid-key or network error. The free Serpstack plan is limited (currently about
100 searches/month per key), so use Web Answer deliberately. Successful Web
Answer replies do not show a live-results banner; failed web searches still show
the `Web search unavailable` warning.

If the Gemini request itself fails (quota, an invalid model, a blocked prompt, or
a network error), the assistant still returns the best matching PDF passages as a
**Notes-only answer** with a clear label. With `ENABLE_DIAGNOSTICS=true`, open
**⚙️ Troubleshooting → Check note answering** to see the exact HTTP status, finish
reason, token usage, the server's egress location, and whether the retrieved notes
contain control characters.

### Common errors

| Symptom | Cause | Fix |
|---|---|---|
| `400 FAILED_PRECONDITION: User location is not supported for the API use` | Google rejects the **server's** egress location. Some data-center regions are blocked even when the country appears on Google's published list. | Move the backend to a different hosting region, such as **Render Oregon (US West)**. An existing Render service cannot change region, so create a new Oregon service and update `CHATBOT_URL` in `netlify/index.html`. Changing the API key does not help. |
| `All API keys are over their quota right now` | Every key returned HTTP 429. | Wait for the quota window to reset, add another `GEMINI_KEY_n`, or enable billing. |
| `❌ Web search unavailable` | Serpstack and the Gemini Search backup both failed. | Check the banner for the exact source. Add/renew `Serpstack`, or enable grounding/billing for Gemini. Normal notes answers still work. |
| `Serpstack (usage_limit_reached)` | One Serpstack key reached its monthly allowance; the app rotates to the next numbered key only in this case. | If every key is exhausted, wait for the monthly reset or upgrade. Gemini Search is tried as a backup. |
| `Serpstack (invalid_access_key)` | The Render key is wrong, or the Serpstack free plan is not active in APILayer. | Use the same collective APILayer key, activate the Serpstack free plan, then restart the service. |
| `Notes-only answer` | The model could not be reached, so the app copied the best PDF passages instead. | Read the troubleshooting check for the exact error; the app resumes AI answers automatically when the model is reachable. |

---

## Deploy to Render + Netlify

The public deployment uses a static Netlify landing page that embeds the Gradio app running on Render.

### Backend on Render

1. Create a **New → Web Service** and connect this repository.
2. Runtime: **Python**.
3. Build command: `pip install -r requirements.txt`.
4. Start command: `python app.py`.
5. Choose the **Oregon (US West)** region. Gemini may reject other data-center
   egress locations with `400 FAILED_PRECONDITION: User location is not supported
   for the API use`. An existing service cannot change region.
6. Add `GEMINI_API_KEY` (or `GEMINI_KEY_1` … `GEMINI_KEY_9`) under **Environment**.
7. Add `Serpstack` under **Environment** with your Serpstack access key if you want Web Answer to search without Gemini grounding quota.
8. Deploy and copy the service URL, for example `https://your-service.onrender.com`.

`render.yaml` is included as a reference. The dashboard flow above is the simplest beginner route.

### Frontend on Netlify

1. Open `netlify/index.html` and update `CHATBOT_URL` near the bottom of the file to your Render URL.
2. In Netlify, choose **Add new site → Import an existing project**.
3. Leave the build command blank and set the publish directory to `netlify`.
4. Deploy.

### Free-tier notes

- Render free services spin down after inactivity; the first request may take ~50 seconds.
- The Render filesystem is ephemeral. Startup PDFs should live in the repository (only if you have permission to publish them) or in persistent storage.
- Netlify only serves the static page; all Python, Gemini, retrieval, and image work happens on Render.
- Do not use uptime pings to bypass Render's free-tier sleep policy.

More detail: [README_DEPLOYMENT.md](README_DEPLOYMENT.md).

---

## Quality Checks

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

The coding rules — naming, module boundaries, error handling, and review checklist — are documented in [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Security and Privacy

- Gemini and Serpstack keys are read only from environment variables. They are
  never sent to the browser, logged, or written to disk.
- Do not commit `.env`, logs, files with secrets, or private course material.
- The public URL can be opened by anyone. Set `GRADIO_USERNAME` and `GRADIO_PASSWORD` for a private deployment.
- Uploaded PDFs are copied to the OS temporary directory and deleted when the chat is cleared or the upload is evicted.
- Visitor prompts and uploaded files are processed by Google Gemini according to Google's terms and quotas.
- Do not enter confidential information into a public deployment.

---

## Limitations

- **Scanned PDFs need OCR.** The pipeline extracts selectable text only.
- **Retrieval is lexical (BM25), not semantic.** Very different wording for the same concept may be missed; embeddings would improve recall.
- **Web search depends on Serpstack quota and Gemini as a backup.** Free Serpstack includes about 100 searches/month per key; numbered Serpstack keys rotate only after a quota error, and Web Answer falls back honestly when both sources fail.
- **The free Render instance sleeps.** Expect a cold-start delay.
- **The answer cache is in memory.** It resets whenever the process restarts.
- **No conversation database.** History lives only in the browser session.

---

## Roadmap

- [ ] Add OCR for scanned PDFs (for example, `pytesseract` or a managed OCR service).
- [ ] Add hybrid retrieval (BM25 + embeddings) and a small evaluation set.
- [ ] Add streaming responses for faster perceived answers.
- [ ] Add structured answer feedback (helpful / not helpful).
- [ ] Add Docker support for self-hosting.
- [ ] Add more study modes and export-to-PDF revision sheets.

---

## Author

**Hardik Pareek**<br>
MBA Finance & Data Science and AI<br>
Amity University Rajasthan

GitHub: [@Hardik-Pareek](https://github.com/Hardik-Pareek)

---

## License

The source code in this repository is released under the [MIT License](LICENSE).

The course study guide and any third-party notes in `knowledge_base/` are **not** covered by the MIT license. They remain the property of their respective owners and are included for educational use only.
