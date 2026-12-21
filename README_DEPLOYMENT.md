# Deployment Guide — Render + Netlify

This is the beginner-friendly deployment guide for the PDF-grounded study
assistant. The backend is a Python/Gradio app on Render; Netlify serves a static
landing page that embeds the backend in an iframe.

## What is preserved

- Exam Answer, Explain Topic, Numerical, Comparison, Quiz, Quick Revision, and
  Web Answer modes
- PDF text extraction and BM25 retrieval
- Optional visitor PDF upload (session-only)
- Gemini responses, Serpstack Google results in Web Answer mode, the Gemini
  Search backup, conversation history, and answer cache
- Image upload and image understanding
- The 78-page study guide, downloadable from the Netlify page
- The orange/light Gradio interface

## 1. Prepare the repository

1. Push these files to GitHub.
2. Put the course PDFs (or other PDFs you are allowed to use) in
   `knowledge_base/`. The app indexes every `.pdf` file at startup.
3. Never commit `.env` files or API keys.
4. If the PDFs are copyrighted or provided by your professor, publish them only
   with permission. Keep the repository private if needed.

## 2. Deploy the backend on Render

1. Sign in at <https://render.com> and choose **New → Web Service**.
2. Connect the GitHub repository.
3. Runtime: **Python**.
4. Build command: `pip install -r requirements.txt`.
5. Start command: `python app.py`.
6. Choose the **Free** instance.
7. Choose the **Oregon (US West)** region. Gemini may reject other data-center
   egress locations with `400 FAILED_PRECONDITION: User location is not supported
   for the API use`, even when the country is on Google's published list. A
   service's region cannot be changed after creation, so create a new Oregon
   service if the old one fails the **Check note answering** diagnostic.
8. In **Environment**, add one of:
   - `GEMINI_API_KEY`, or
   - `GEMINI_KEY_1` … `GEMINI_KEY_9` for a key pool.
9. Add `Serpstack` with your Serpstack access key. Web Answer uses it first, so
   live Google results work without Google Search grounding quota. The names
   `SERPSTACK_API_KEY`, `SERPSTACK_ACCESS_KEY`, `APILAYER_ACCESS_KEY`, and
   `APILAYER_API_KEY` also work. APILayer uses one collective key for all enabled
   products; remember each product has its own quota. For a Serpstack-only pool,
   add numbered keys such as `APILAYER_ACCESS_KEY_1` through
   `APILAYER_ACCESS_KEY_7`; the app rotates only after a quota error.
10. Optional environment variables:

   | Variable | Default | Notes |
   |---|---|---|
   | `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Must be available to your key/project. |
   | `GEMINI_THINKING_LEVEL` | `LOW` | Thinking effort (`MINIMAL`, `LOW`, `MEDIUM`, `HIGH`, or `off`). |
   | `MAX_OUTPUT_TOKENS` | `2048` | Includes thinking tokens; keep it modest on a free key. |
   | `MAX_CONTEXT_CHARS` | `6000` | Retrieved text sent per request. |
   | `MAX_KEYS_PER_REQUEST` | `2` | Stop rotating keys after two attempts per pass. |
   | `REQUEST_DEADLINE_MS` | `45000` | Total deadline for one message. |
   | `GLOBAL_REQUESTS_PER_DAY` | `150` | Shared AI-answer budget for all visitors. |
   | `SESSION_REQUESTS_PER_HOUR` | `10` | Per-browser AI-answer budget. |
   | `ENABLE_DIAGNOSTICS` | `false` | Keep troubleshooting buttons hidden on the public app. |
   | `SERPSTACK_QUOTA_COOLDOWN_SECONDS` | `3600` | Skip an exhausted Serpstack key for this long before retrying it. |
   | `ASSISTANT_SUBJECT` | `Data Mining` | Reuse the app for another course. |
   | `ASSISTANT_AUDIENCE` | `an MBA student` | Audience in the system prompt. |
   | `ALLOW_PDF_UPLOAD` | `true` | Set `false` to hide the PDF upload control. |
   | `MAX_PDF_UPLOAD_MB` | `8` | Upload limit chosen for the 512 MB free instance. |
   | `MAX_PDF_PAGES` | `150` | Pages parsed per upload. |
   | `GRADIO_USERNAME` / `GRADIO_PASSWORD` | — | Set both to password-protect the app. |
   | `LOG_LEVEL` | `INFO` | Use `DEBUG` while troubleshooting. |

11. Deploy. Copy the service URL, for example
    `https://your-service.onrender.com`.

`render.yaml` is included as a reference; the dashboard flow above is the
simplest beginner route.

## 3. Connect the Netlify frontend

1. Open `netlify/index.html` and replace the `CHATBOT_URL` constant near the
   bottom of the file with your Render URL.
2. In Netlify, choose **Add new site → Import an existing project** and connect
   the same GitHub repository.
3. Build settings: leave the build command blank; publish directory: `netlify`.
4. Deploy. Netlify gives you a public website URL.

The loading screen stays visible until the Render iframe fires its `load` event.
A cold Render instance can take about a minute to wake up.

## 4. Test all features

- Open the Netlify URL and wait for the embedded Gradio app to load.
- Test each of the seven modes.
- Upload a JPG/PNG containing a question and ask the chatbot to solve it.
- Ask a question covered by the PDFs to verify retrieval.
- Open the study guide link on the Netlify page and confirm the PDF downloads.
- Upload a PDF in the UI and ask a question that only appears in it.
- Test Web Answer separately; Google Search availability depends on the Gemini
  model/API access and quota.

## Free-tier limits

- Render free web services spin down after 15 minutes without inbound traffic
  and can take about a minute to wake up. They are not always-on.
- Render's free filesystem is ephemeral. Keep startup PDFs in the Git repository
  (only if permitted) or use persistent storage. Visitor uploads are temporary.
- Do not use an uptime-ping workaround to bypass the free-tier sleep policy.
- The free instance has 512 MB RAM and 0.1 CPU. Uploads are capped at 8 MB /
  150 pages, only two uploaded indexes are retained, and the queue runs one
  generation at a time so a large PDF cannot exhaust the container.
- AI answers use per-session and shared hourly/daily budgets so a public URL
  cannot drain the Gemini key. Restarting the service resets those counters;
  this is a usage guard, not a billing control.
- Netlify is only the static landing page; Python, Gemini calls, PDF retrieval,
  and image processing run on Render.

## Security

- Add API keys only as Render environment variables. Never paste keys into
  source code, notebook outputs, screenshots, or GitHub.
- Use only Gemini keys you own and are authorized to use; respect API quotas and
  terms.
- The chatbot is public once deployed. Set `GRADIO_USERNAME` and
  `GRADIO_PASSWORD` if it should not be public.
- Avoid putting confidential information in prompts or PDFs.

## Local test

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
# Set GEMINI_API_KEY in your shell, then:
python app.py
```

Run the quality checks before deploying:

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```
