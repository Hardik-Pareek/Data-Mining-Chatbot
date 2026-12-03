# Code Review and Improvement Report

**Project:** Data Mining AI Chatbot<br>
**Date:** 2026-12-02<br>
**Scope:** Full repository review, refactor, documentation, quality tooling, and deployment verification.

---

## 1. Executive Summary

The project worked, but almost all logic lived in one 785-line `app.py` with
module-level globals, mixed responsibilities, duplicated imports, Colab cell
comments, and no automated tests or linting. The README was long but described
the old single-file architecture.

The application is now split into six focused modules with typed interfaces,
documented naming rules, 24 offline tests, Ruff configuration, CI, and a complete
README. The app still runs with the same command (`python app.py`) and keeps all
seven study modes, image support, BM25 retrieval, key rotation, and the original
UI design.

It is also now genuinely reusable for **any subject or PDF**, not only Data
Mining:

- `ASSISTANT_SUBJECT`, `ASSISTANT_AUDIENCE`, and `PDF_DIR` make the prompt and
  branding configurable.
- A visitor can upload their own PDF in the chat, and it is indexed for that
  session only.
- Retrieval now survives tiny knowledge bases and cleans PDF text before
  indexing.

---

## 2. What Changed

### 2.1 Architecture

| Before | After |
|---|---|
| 785-line `app.py` containing config, logging, PDF parsing, retrieval, Gemini, cache, CSS, UI, and launch | `app.py` is a ~60-line composition root; logic lives in `chatbot/` |
| Duplicate imports and Colab `CELL 4` / `CELL 5` comments | Clear module docstrings and boundaries |
| Global mutable state (`documents`, `chunks`, `_cache`, `_current_key_index`) | `KnowledgeIndex`, `GeminiClientPool`, `AnswerCache`, and `StudyAssistant` objects |
| No type hints | Type hints on public functions and data objects |
| `print()` startup messages | Structured logging with timestamps, levels, and module names |

New files:

```text
chatbot/__init__.py
chatbot/config.py        # env vars, defaults, system prompt, study modes
chatbot/knowledge.py     # PDF loading, cleaning, chunking, BM25, uploads
chatbot/gemini.py        # client pool, key rotation, web fallback
chatbot/cache.py         # thread-safe LRU cache
chatbot/assistant.py     # retrieval + prompt + generation + cache
chatbot/ui.py            # Gradio components and event handlers
tests/                   # 24 offline tests
.github/workflows/ci.yml # Ruff + Pytest on every push/PR
```

### 2.2 Support for any subject or PDF

- Added `ASSISTANT_SUBJECT`, `ASSISTANT_AUDIENCE`, and `OWNER_NAME` environment
  variables.
- Rewrote the system prompt to describe a generic study assistant for a
  configurable subject instead of hard-coding Data Mining.
- Added a session PDF upload control:
  - validates the `%PDF` header;
  - enforces `MAX_PDF_UPLOAD_MB` and `MAX_PDF_PAGES`;
  - rejects scanned/empty PDFs with a clear message;
  - stores uploads in the OS temp directory, never in the repository;
  - caches up to eight uploaded indexes per process.
- Added case-insensitive `.PDF` discovery in `knowledge_base/`.

### 2.3 Retrieval quality

- Clean PDF text (control characters, non-breaking spaces, excessive blank lines)
  before chunking.
- Added light plural normalisation (`algorithms` → `algorithm`, `classes` →
  `class`, `business` → `business`).
- Added a token-overlap fallback when BM25 produces all-zero scores on a tiny
  corpus.
- Retrieve the top candidates with `heapq.nlargest` instead of sorting every
  chunk.
- De-duplicate passages and cap context by `MAX_CONTEXT_CHARS`.
- Allow at most two chunks per page to avoid one long page dominating the context.
- Cache the combined base + uploaded index per set of PDF IDs.
- Include the index fingerprint in the cache key so answers cannot go stale after
  notes change.

### 2.4 Correctness and reliability fixes

| Issue | Fix |
|---|---|
| One unreadable/encrypted PDF crashed startup | `load_documents` skips it with a warning and continues |
| Corrupt pages crashed extraction | Each page is parsed defensively |
| `_log_async` was not async | Renamed to `_log_request` |
| Key rotation globals were race-prone | Guarded shared state with a lock |
| Cache could return answers for old PDF content | Cache key now includes the index fingerprint |
| `gr.Blocks(theme/css/head)` is removed in Gradio 6.0 | Version-aware launch: attributes go to `launch()` on v6, `Blocks()` on v5 |
| `type="messages"` is removed in Gradio 6 | Only passed on Gradio 5 |
| `show_error=True` exposed internals in production | Configurable `SHOW_ERRORS`, default `false` |
| Uploaded file names could inject HTML | UI branding is HTML-escaped |
| Invalid environment integers raised a raw `ValueError` | `_env_int` / `_env_float` now fail fast with the variable name and the accepted range |
| Web search failure silently echoed a misleading prompt | `GeminiClientPool.generate` now returns `GeneratedAnswer`; web failures are classified, other keys are retried, and the UI shows an honest banner instead of injecting `WEB_UNAVAILABLE_PROMPT` |
| Web fallback answers were cached as normal web answers | Degraded web answers are not cached, so a temporary outage does not poison the cache |
| Prompt leaked internal mode label (`Selected study mode: ...`) | Prompt uses a neutral `TASK TYPE` label and explicitly tells the model not to repeat prompt/mode instructions |

### 2.5 UX and deployment improvements

- Added a fallback “Open the chatbot in a new tab” link on the Netlify loading
  screen.
- Added a 45-second “still waking up” message for Render cold starts.
- Made the Render URL a single `CHATBOT_URL` constant in `netlify/index.html`.
- Added a meta description and preserved the responsive loading screen.
- Added optional `GRADIO_USERNAME` / `GRADIO_PASSWORD` basic auth.
- Added `SHOW_ERRORS`, `MAX_CONTEXT_CHARS`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, and
  upload-limit environment variables.
- Responsive UI: optional PDF/image inputs moved into an accordion, chat height
  uses `dvh`, question inputs use 16px (no iOS zoom), primary controls have
  44px+ touch targets, safe-area insets are respected, and the layout no longer
  inherits Gradio's 32px mobile side padding.
- Light/dark themes both use Gradio theme variables, so the orange/cream panels,
  chat, and composer stay consistent in either scheme.
- `Blocks(title=...)` gives the browser tab a useful title instead of `Gradio`.
- Added a collapsible **Troubleshooting → Check web search** action that runs a
  tiny grounded request and reports the exact reason (quota, billing, support,
  or temporary failure).

### 2.6 Code-quality rules and tooling

- `pyproject.toml`: Ruff rules (`E`, `F`, `I`, `N`, `UP`, `B`, `SIM`, `C4`,
  `RUF`) and Pytest configuration.
- `.editorconfig`: UTF-8, LF, 4-space Python indent.
- `CONTRIBUTING.md`: naming table, module boundaries, error-handling rules,
  prompt rules, test rules, security rules, and PR checklist.
- `requirements-dev.txt`: Pytest and Ruff.
- `.github/workflows/ci.yml`: lint and test on push/PR.
- `.gitignore`: virtualenvs, tooling caches, coverage, and OS files.
- `.gitattributes`: LF line endings with binary handling for PDFs and images.
- Dependency upper bounds added to `requirements.txt`.
- `render.yaml` updated with subject, upload, and logging environment variables.

### 2.7 Documentation

- Rewrote `README.md` with:
  - live and repository badges;
  - overview and feature table;
  - Mermaid architecture diagram;
  - request flow;
  - new project structure;
  - local setup for PowerShell and Unix shells;
  - complete environment-variable table;
  - study-mode table;
  - Render + Netlify deployment steps;
  - Colab instructions;
  - quality checks, security, limitations, roadmap, and author sections.
- Rewrote `README_DEPLOYMENT.md` for the new structure and variables.
- Expanded `.env.example`.
- Added this report.

### 2.8 Web-search failure analysis

A screenshot showed every Web Answer prefixed with a hard-coded note saying live
web search was unavailable, even before the model answered. The note came from
`WEB_UNAVAILABLE_PROMPT`, which was injected into the fallback request; the UI
then displayed it as if the model had written it. The same prompt also exposed
`Selected study mode: ...` because the task label was inside the user prompt.

The new flow is:

1. Try Google Search with the current key.
2. If it fails, classify the error as quota (429), billing/permission (401/403),
   unsupported request/model (400/404), or temporary/network.
3. Retry the remaining keys for quota errors instead of disabling web globally on
   the first failure.
4. Fall back to notes-only answering, but return a `GeneratedAnswer` object so the
   UI can add an accurate banner and the troubleshooting check can report the
   real reason.
5. Never cache a degraded web answer.

The exact cause is now confirmed on the deployed Render service. The
**Check web search** action made a fresh grounded request (bypassing stale
cooldowns) and received **HTTP 429: the Gemini web-search quota for this API key
is used up**. A real Web Answer then showed the accurate banner and answered from
the notes without leaking the study-mode label.

This is a Google AI Studio / Google Cloud project setting, not a code bug. The
model itself answers normally; only the Google Search tool is quota-limited.

### 2.9 PDF-answer failure root cause and fix

A screenshot showed **Exam Answer** returning the generic
“Sorry, I couldn't generate a response right now” message for the simple question
`what is data mining`. Two consecutive requests against the deployed Gradio API
failed in 0.6–0.9 seconds, which ruled out a slow model call. Local retrieval was
healthy: the real knowledge base produced 4 relevant passages (5,140 characters)
including the definition.

A new **Check note answering** diagnostic was deployed and called against the live
service. It returned the exact cause:

```text
Tiny plain request:  HTTP 400 · FAILED_PRECONDITION
User location is not supported for the API use.

Notes request (4 chunks, 5140 chars, 0 control chars): same HTTP 400
```

All eight configured keys failed identically. The problem was therefore not the
PDFs, the model name, the prompt, or a single exhausted key: Google was rejecting
the **Render service's egress region**. A second diagnostic version printed the
server's own coarse egress location:

```text
Server egress: Singapore, Singapore, SG — AS16509 Amazon.com, Inc.
```

Singapore is on Google's published list of supported countries, so this is not a
simple country restriction. It matches reports from other developers whose cloud
servers in listed data-center regions were rejected in the same way, with some
recovering after moving the service to another region and others after a few
days. Google does not document how it geolocates data-center egress. The practical
fix is therefore to move the backend to a different hosting region, such as
Oregon (US West). A Render service's region cannot be changed after creation, so
a new Render service is required. Running the backend on the phone (India is a
supported Gemini region) is the other supported option.

The application was also masking this `400` as a generic error and had two
latent PDF problems, so the following fixes were made:

| Issue | Fix |
|---|---|
| The app reported every failure as “check your API key/quota” | `LocationNotSupportedError` now identifies Google's region rejection and the diagnostic prints an actionable `💡` hint |
| Simple questions showed only an error when the model was unreachable | Added a labelled **Notes-only answer** that copies the best PDF passages; it skips table-of-contents/dot-leader chunks and is never cached |
| A first-request quota sweep returned the generic error | `_generate_plain` now raises `AllKeysCoolingDownError` when every key returns 429, even on the first sweep |
| PDF text contained `0x7f` and other C0/C1 controls | `sanitize_text` removes controls, zero-width spaces, and direction marks at ingestion, chunking, and question cleanup |
| Gemini 3 thinking tokens could consume the whole output budget | `MAX_OUTPUT_TOKENS` defaults to 8192 and `GEMINI_THINKING_LEVEL=LOW` leaves room for the visible answer |
| The empty-answer reason was hidden | `_finish_response` records the finish reason, block reason, and thought-token count |
| A grounded 429 cooled the key down for plain answers | A search-only quota error no longer blocks the key; Web Answer falls back to a plain model answer with the honest banner |
| Troubleshooting only checked web search | Added **Check note answering**, which reports HTTP status, finish reason, token usage, control-character count, the server's coarse egress location, and the location hint |

Live verification after deploy:

- the diagnostic reported the exact HTTP 400 and the region hint;
- `what is data mining` returned a labelled notes-only answer beginning with the
  real definition from page 7, not a generic error;
- the retrieved context reported **0 control characters**.

The remaining production blocker is operational: Google still rejects the current
Render service's data-center egress. Create the backend in Oregon or run it on the
phone; no code change can change where the server's requests to Gemini come from.

---

## 3. Verification Performed

| Check | Result |
|---|---|
| `ruff check .` | Passed, 0 issues |
| `pytest` | 42 passed |
| GitHub Actions `CI` workflow | Passed: lint + tests, no annotations |
| `python -m compileall app.py chatbot tests` | Passed |
| Build Gradio app on Gradio 6.33 | Passed |
| Start real server with a dummy key on port 7861 | HTTP 200, app rendered |
| Load the real 75-page knowledge base | 196 chunks indexed |
| Retrieval smoke test (“What is the Apriori algorithm?”) | Returned 4 relevant passages |
| Session PDF upload smoke test | 42 pages / 113 chunks indexed |
| Cache smoke test | Second identical question did not call the model |
| Web-failure classification tests | Quota, billing, unsupported, and transient errors covered |
| Degraded-web cache test | Second identical degraded Web Answer calls the model again |
| Responsive layout audit in Brave | 320, 360, 390, 768, 844×390, and 1440px: no horizontal overflow |
| Theme check | Light and dark colours verified on a 390px viewport |
| Browser tab title | Shows the app name instead of `Gradio` |
| Live deployed web check | HTTP 429: Google Search quota for the API key is used up |
| Live deployed Web Answer | Accurate quota banner shown; notes-based answer returned; no mode label leak |
| Live deployed note diagnostic | `Server egress: Singapore, Singapore, SG — AS16509 Amazon.com, Inc.`; HTTP 400 `FAILED_PRECONDITION`: `User location is not supported for the API use`; 0 control characters |
| Live deployed PDF question | `what is data mining` returned a labelled notes-only answer with the real page-7 definition instead of the generic error |
| Live deployed Web Answer (new build) | A search-only 429 no longer blocks keys needed for plain answers; with the region block still present it returns the labelled page-7 notes-only answer |
| Live deployed diagnostic | Reports `Server egress: Singapore, Singapore, SG — AS16509 Amazon.com, Inc.`, the exact HTTP 400, and the region hint |

The server test used a dummy Gemini key, so no real model call was made. A live
answer test requires the user's own key.

---

## 4. Remaining Work (Prioritised)

### Immediate blockers

- **Gemini rejects the Render service's datacenter egress.** The live diagnostic
  is definitive: `Server egress: Singapore, Singapore, SG — AS16509 Amazon.com,
  Inc.` with `HTTP 400 FAILED_PRECONDITION: User location is not supported for
  the API use`. All eight keys fail identically, and the retrieved notes contain
  no control characters. Singapore is officially listed as supported, so this is
  a data-center geolocation rejection rather than a country restriction. The
  application now answers simple PDF questions with a labelled notes-only
  extract, but AI-written answers require a different egress. Create a new Render
  service in **Oregon (US West)** and point `netlify/index.html`'s `CHATBOT_URL`
  at it, or run the backend on the phone (India is supported). A region cannot be
  changed on an existing Render service.
- **Google Search grounding quota returns HTTP 429.** The live check is
  definitive: `the Gemini web-search quota for this API key is used up`. The
  application fix is deployed, but Web Answer cannot search until the Gemini
  project has Google Search grounding quota. Enable billing/grounding for the
  project in Google AI Studio or Google Cloud, or use an API key from a project
  with available quota. Redeploy is not required after changing the key.

### High priority

1. **Add OCR for scanned PDFs.** The app still extracts text only. A scanned
   notes PDF will produce “No readable text” even though it looks fine.
   Suggested: `pytesseract` + `pdf2image`, or a managed OCR service.
2. **Add hybrid retrieval.** BM25 is lexical; a student asking “how do we avoid
   overfitting?” may miss notes that say “pruning prevents memorising noise”.
   Add embeddings (for example Gemini embeddings) and merge scores with BM25.
3. **Add an evaluation set.** Create 30–50 question/answer pairs from the notes
   and measure retrieval hit rate and answer faithfulness after each change.
4. **Rate-limit public uploads and questions.** PDF upload and Gemini calls are
   expensive. Add per-session limits or a small token bucket before wider public
   promotion.
5. **Guard against prompt injection in PDFs.** A PDF can contain text such as
   “ignore previous instructions”. Wrap retrieved passages in explicit
   “untrusted source” markers and instruct the model not to follow instructions
   inside them.

### Medium priority

6. **Regenerate the notebook from the package.** `Data_Mining_Chatbot.ipynb` is
   now a legacy duplicate. Either make it import the package or clearly label it
   as the archived Colab version.
7. **Add streaming responses.** Gemini streaming would make long answers feel
   much faster.
8. **Add structured feedback.** A “helpful / not helpful” control plus logging
   would give real quality data.
9. **Add a persistent answer cache or vector store.** The current cache resets on
   every Render restart; Redis or SQLite would persist it.
10. **Add a Dockerfile and deployment smoke test.** This would catch Gradio
    version breaks before Render does.
11. **Lock dependencies.** `requirements.txt` uses ranges; add a lock file
    (`uv.lock` or `pip-compile`) for reproducible builds.
12. **Persist and version indexes.** Rebuilding BM25 at every process start is
    fine for 75 pages but will slow down a large notes library; save the chunk
    metadata and fingerprint to disk.

### Low priority

13. Add answer export (Markdown/PDF) for revision sheets.
14. Add a “clear uploaded PDFs” button separate from “Clear Chat”.
15. Add citations as an optional toggle for users who want to verify answers.
16. Add a formal `LICENSE` file if the project will be distributed beyond
    coursework.
17. Add screenshots or a short demo GIF to the README.
18. Add a `/healthz` route or uptime monitor that respects Render's free-tier
    policy (no artificial pings).

---

## 5. Notes and Caveats

- The default model is still `gemini-3.5-flash-lite`, matching the original
  project. Confirm that this model is available to your API key before deploying.
- The `knowledge_base/` PDFs are still committed to the repository. Publish them
  only if you have permission.
- The Netlify page still points at the existing Render service. Update
  `CHATBOT_URL` when deploying your own backend.
- The Colab notebook still uses the old single-file implementation and Google
  Drive paths. It was intentionally left working rather than partially rewritten.
- Public deployments should set `GRADIO_USERNAME` and `GRADIO_PASSWORD` if the
  notes are private.
