"""Gradio user interface for the study assistant."""

from __future__ import annotations

import html
import logging
from collections.abc import Iterator, Sequence
from pathlib import Path

import gradio as gr

from . import config
from .assistant import StudyAssistant
from .knowledge import PdfIngestError

logger = logging.getLogger(__name__)

GRADIO_MAJOR = int(gr.__version__.split(".", 1)[0])
APP_THEME = gr.themes.Base(
    primary_hue="orange",
    secondary_hue="stone",
    neutral_hue="stone",
)
SAFE_OWNER = html.escape(config.OWNER_NAME)
SAFE_SUBJECT = html.escape(config.SUBJECT)

APP_HEAD = (
    f"<title>{SAFE_OWNER}'s {SAFE_SUBJECT} Chatbot</title>"
    '<meta name="viewport" content="width=device-width, initial-scale=1, '
    'viewport-fit=cover">'
    '<meta name="color-scheme" content="light">'
    '<meta name="theme-color" content="#f97316">'
)

CUSTOM_CSS = """
/* Colours come from the active Gradio theme, so light and dark both work. */
html {
    -webkit-text-size-adjust: 100%;
    text-size-adjust: 100%;
}

.gradio-container {
    width: 100% !important;
    max-width: 1180px !important;
    margin: 0 auto !important;
    padding: clamp(8px, 1.5vw, 18px) clamp(8px, 1.5vw, 18px)
        calc(clamp(8px, 1.5vw, 18px) + env(safe-area-inset-bottom, 0px)) !important;
}

/* Gradio adds its own 32px side padding; the container already handles it. */
.gradio-container .main {
    padding: 0 !important;
}

/* Let flex/grid children shrink instead of forcing horizontal scrolling. */
.gradio-container .row > *,
.gradio-container .column > * {
    min-width: 0 !important;
}

.hero {
    text-align: center;
    padding: clamp(12px, 2.2vh, 24px) 12px;
    background: linear-gradient(
        135deg,
        color-mix(in srgb, var(--color-accent) 8%, var(--background-fill-primary)),
        color-mix(in srgb, var(--color-accent) 18%, var(--background-fill-primary))
    );
    border: 1px solid
        color-mix(in srgb, var(--color-accent) 32%, var(--border-color-primary));
    border-radius: 18px;
    margin-bottom: clamp(8px, 1.5vh, 16px);
}

.brand-mark {
    font-size: clamp(30px, 5vw, 44px);
    line-height: 1;
}

.hero h1 {
    color: color-mix(
        in srgb,
        var(--color-accent) 72%,
        var(--body-text-color)
    );
    font-size: clamp(20px, 2.4vw, 30px);
    line-height: 1.25;
    margin: 6px 0;
}

.hero p {
    color: var(--body-text-color);
    opacity: 0.75;
    font-size: clamp(13px, 1.2vw, 15px);
    margin: 6px 0 0;
}

.greeting {
    background: color-mix(
        in srgb,
        var(--color-accent) 10%,
        var(--background-fill-primary)
    );
    color: var(--body-text-color) !important;
    border-left: 4px solid var(--color-accent);
    border-radius: 8px;
    padding: clamp(9px, 1.5vh, 14px);
    margin: 8px 0 12px;
    font-size: clamp(13px, 1.2vw, 15px);
    overflow-wrap: anywhere;
}

.greeting * {
    color: var(--body-text-color) !important;
}

/* The chat area adapts to the screen; messages scroll inside it. */
#chat-window {
    height: clamp(300px, 46dvh, 560px) !important;
    min-height: 240px !important;
}

#chat-window .prose,
#chat-window .message,
#chat-window p,
#chat-window li {
    overflow-wrap: anywhere;
    word-break: break-word;
}

#chat-window pre {
    overflow-x: auto;
}

#question-box textarea,
#question-box input {
    font-size: 16px !important; /* stops iOS Safari from zooming on focus */
}

#composer {
    position: sticky;
    bottom: 0;
    z-index: 30;
    gap: 8px !important;
    padding: 8px 0 calc(4px + env(safe-area-inset-bottom, 0px));
    background: color-mix(
        in srgb,
        var(--background-fill-primary) 94%,
        transparent
    );
    backdrop-filter: blur(6px);
}

#send-question {
    min-width: 48px !important;
    width: 48px !important;
    height: 48px !important;
    font-size: 22px !important;
    border-radius: 12px !important;
}

#clear-chat {
    max-width: 220px !important;
    min-height: 44px !important;
    margin: 0 auto !important;
}

.optional-inputs {
    margin-top: 4px;
}

.footer {
    text-align: center;
    color: var(--body-text-color-subdued);
    font-size: 12px;
    padding: 10px 0 4px;
}

/* Tablets */
@media (max-width: 900px) {
    #chat-window {
        height: clamp(280px, 42dvh, 500px) !important;
    }
}

/* Phones */
@media (max-width: 640px) {
    .gradio-container {
        padding: 8px 8px calc(8px + env(safe-area-inset-bottom, 0px)) !important;
    }

    .hero {
        padding: 10px 10px 12px;
        border-radius: 14px;
        margin-bottom: 8px;
    }

    .brand-mark {
        font-size: 28px;
    }

    .hero h1 {
        font-size: 20px;
        margin: 4px 0;
    }

    .hero p {
        display: none;
    }

    .greeting {
        margin: 6px 0 10px;
        padding: 9px 10px;
        border-left-width: 3px;
    }

    #chat-window {
        height: clamp(260px, 48dvh, 460px) !important;
        min-height: 240px !important;
    }

    #clear-chat {
        width: 100% !important;
    }
}

/* Small phones */
@media (max-width: 380px) {
    .hero h1 {
        font-size: 18px;
    }

    .greeting {
        font-size: 13px;
    }

    #chat-window {
        height: clamp(240px, 46dvh, 420px) !important;
    }
}

/* Short screens: phones in landscape and small laptop windows. */
@media (max-height: 560px) {
    .hero {
        display: none;
    }

    .greeting {
        margin: 4px 0 8px;
        padding: 7px 10px;
    }

    #chat-window {
        height: clamp(200px, 52dvh, 380px) !important;
        min-height: 190px !important;
    }
}

@media (prefers-reduced-motion: reduce) {
    * {
        animation-duration: 0.01ms !important;
        transition-duration: 0.01ms !important;
    }
}
"""


def _chatbot_component_kwargs() -> dict[str, object]:
    """Gradio 6 always uses message dictionaries; older versions need opting in."""

    if GRADIO_MAJOR >= 6:
        return {}
    return {"type": "messages"}


def respond(
    assistant: StudyAssistant,
    message: str,
    history: Sequence[object] | None,
    mode: str,
    image_path: str | None,
    pdf_ids: Sequence[str] | None,
    session_id: str | None = None,
) -> Iterator[tuple[list[dict[str, str]], str, str | None, list[str]]]:
    """Show the question, then update the answer bubble as Gemini streams.

    Gradio renders each ``yield`` as it happens, so the user sees their message
    and a thinking bubble immediately, followed by progressive answer chunks.
    """

    history_before = list(history or [])  # type: ignore[arg-type]
    message = (message or "").strip()

    if not message and image_path is None:
        history_before.append(
            {"role": "assistant", "content": "Please type a question or upload an image."}
        )
        yield history_before, "", None, list(pdf_ids or [])
        return

    user_display = message
    if image_path is not None:
        if not user_display:
            user_display = "Please answer the question in this image."
        user_display += "\n\n📷 Image attached"

    # Keep the current question out of the history passed to the model, exactly
    # as before, but show it in the chat before generation starts.
    visible_history = [
        *history_before,
        {"role": "user", "content": user_display},
        {"role": "assistant", "content": "⏳ Thinking…"},
    ]
    yield list(visible_history), "", image_path, list(pdf_ids or [])

    ask_stream = getattr(assistant, "ask_stream", None)
    if callable(ask_stream):
        try:
            snapshots = iter(
                ask_stream(
                    question=message,
                    history=history_before,
                    mode=mode,
                    image_path=image_path,
                    pdf_ids=pdf_ids,
                    session_id=session_id,
                )
            )
            saw_snapshot = False
            for snapshot in snapshots:
                saw_snapshot = True
                visible_history[-1] = {
                    "role": "assistant",
                    "content": str(snapshot),
                }
                # Keep the attached image visible until the stream finishes.
                yield list(visible_history), "", image_path, list(pdf_ids or [])

            if not saw_snapshot:
                visible_history[-1] = {
                    "role": "assistant",
                    "content": "Sorry, I couldn't process that request. Please try again.",
                }
                yield list(visible_history), "", None, list(pdf_ids or [])
            elif image_path is not None:
                yield list(visible_history), "", None, list(pdf_ids or [])
        except Exception:
            logger.exception("Error while generating chatbot response")
            answer = (
                "Sorry, I couldn't process that request. Please try again and check "
                "the error log if the issue continues."
            )
            visible_history[-1] = {"role": "assistant", "content": answer}
            yield list(visible_history), "", None, list(pdf_ids or [])
        return

    try:
        answer = assistant.ask(
            question=message,
            history=history_before,
            mode=mode,
            image_path=image_path,
            pdf_ids=pdf_ids,
            session_id=session_id,
        )
    except Exception:
        logger.exception("Error while generating chatbot response")
        answer = (
            "Sorry, I couldn't process that request. Please try again and check "
            "the error log if the issue continues."
        )

    visible_history[-1] = {"role": "assistant", "content": str(answer)}
    yield list(visible_history), "", None, list(pdf_ids or [])


def add_pdf(
    assistant: StudyAssistant,
    file_path: str | list[str] | None,
    current_ids: Sequence[str] | None,
) -> tuple[list[str], str, None]:
    """Index one or more uploaded PDFs and add their IDs to the session state."""

    ids = list(current_ids or [])
    paths: list[str] = []
    if isinstance(file_path, list):
        paths = [str(path) for path in file_path if path]
    elif file_path:
        paths = [str(file_path)]

    if not paths:
        return ids, "No file selected.", None

    added: list[str] = []
    problems: list[str] = []

    for path in paths:
        try:
            uploaded = assistant.register_pdf(path)
        except PdfIngestError as exc:
            problems.append(f"{Path(path).name}: {exc}")
            continue
        except Exception as exc:  # unexpected parser failure
            logger.exception("Unexpected PDF upload failure")
            problems.append(f"{Path(path).name}: {exc}")
            continue

        if uploaded.digest not in ids:
            ids.append(uploaded.digest)
        added.append(
            f"**{uploaded.original_name}** "
            f"({uploaded.page_count} pages, {uploaded.chunk_count} chunks)"
        )

    status_parts: list[str] = []
    if added:
        status_parts.append("✅ Added to this chat: " + ", ".join(added))
    if problems:
        status_parts.append("⚠️ Could not use: " + " · ".join(problems))
    return ids, "\n\n".join(status_parts), None


def clear_chat(assistant: StudyAssistant | None = None) -> tuple[list[object], str, None]:
    """Reset the conversation, then free visitor PDFs and their temp files."""

    if assistant is not None:
        assistant.clear_uploaded_pdfs()
    return [], "", None


def check_web_search(assistant: StudyAssistant) -> str:
    """Run a tiny grounded request so the user can see if web search works."""

    return assistant.check_web_search()


def build_app(assistant: StudyAssistant):
    """Create the Gradio Blocks application."""

    page_title = f"{config.OWNER_NAME}'s {config.SUBJECT} Chatbot"

    if GRADIO_MAJOR >= 6:
        blocks = gr.Blocks(title=page_title)
    else:
        blocks = gr.Blocks(theme=APP_THEME, css=CUSTOM_CSS, head=APP_HEAD)

    with blocks as demo:
        gr.HTML(
            f"""
        <div class="hero">
            <div class="brand-mark">🤖</div>
            <h1>{SAFE_OWNER}'s Chatbot<br>On {SAFE_SUBJECT}</h1>
            <p>Your study assistant for concepts, numericals
            and exam preparation.</p>
        </div>
        """
        )

        gr.HTML(
            f"""
        <div class="greeting">
            👋 Hi! I'm your {SAFE_SUBJECT} study buddy.
            Ask questions from your notes, add your own PDF, or upload an image.
        </div>
        """
        )

        mode = gr.Dropdown(
            choices=list(config.STUDY_MODES),
            value=config.DEFAULT_MODE,
            label="Study Mode",
            info=(
                "Web Answer uses Serpstack Google results first, then Gemini "
                "Search if needed; other modes answer from your notes."
            ),
        )

        chatbot = gr.Chatbot(
            height=460,
            label="Chatbot",
            elem_id="chat-window",
            **_chatbot_component_kwargs(),
        )

        with gr.Accordion("📎 Add your own PDF or an image (optional)", open=False):
            with gr.Row(equal_height=True):
                image_input = gr.Image(
                    type="filepath",
                    label="📷 Question or notes image",
                    sources=["upload"],
                    height=170,
                    elem_id="image-input",
                )
                pdf_state = gr.State([])
                if config.ALLOW_PDF_UPLOAD:
                    pdf_upload = gr.File(
                        label="📄 PDF notes (this chat only)",
                        file_types=[".pdf"],
                        file_count="multiple",
                        type="filepath",
                        elem_id="pdf-upload",
                    )
                else:
                    pdf_upload = None

            pdf_status = gr.Markdown("") if config.ALLOW_PDF_UPLOAD else None
            if pdf_upload is not None and pdf_status is not None:
                pdf_upload.upload(
                    fn=lambda paths, ids: add_pdf(assistant, paths, ids),
                    inputs=[pdf_upload, pdf_state],
                    outputs=[pdf_state, pdf_status, pdf_upload],
                )

        with gr.Row(elem_id="composer"):
            message = gr.Textbox(
                placeholder=f"Ask anything about {config.SUBJECT}...",
                label="Your question",
                show_label=False,
                lines=1,
                max_lines=5,
                scale=8,
                container=False,
                elem_id="question-box",
            )
            submit_btn = gr.Button(
                "↑",
                variant="primary",
                elem_id="send-question",
                scale=0,
                min_width=48,
            )

        with gr.Row():
            clear_btn = gr.Button("Clear Chat", elem_id="clear-chat")

        # These buttons make real Gemini requests and are deliberately hidden
        # unless the operator opts in (ideally on a password-protected app).
        if config.ENABLE_DIAGNOSTICS:
            with gr.Accordion("⚙️ Troubleshooting", open=False):
                gr.Markdown(
                    "If an answer fails, run the checks below to see the exact "
                    "quota, request, model, or web-search error."
                )
                with gr.Row():
                    web_check_btn = gr.Button("Check web search", size="sm")
                    answer_check_btn = gr.Button("Check note answering", size="sm")
                web_check_status = gr.Markdown("")
                answer_check_status = gr.Markdown("")
                web_check_btn.click(
                    fn=lambda: check_web_search(assistant),
                    inputs=[],
                    outputs=[web_check_status],
                )
                answer_check_btn.click(
                    fn=lambda: assistant.diagnose_answers(),
                    inputs=[],
                    outputs=[answer_check_status],
                )

        gr.HTML(
            f"""
        <div class="footer">
            Made by {SAFE_OWNER} · Amity Business School
        </div>
        """
        )

        def handle_message(
            msg: str,
            hist: Sequence[object] | None,
            selected_mode: str,
            image: str | None,
            ids: Sequence[str] | None,
            request: gr.Request,
        ) -> Iterator[tuple[list[dict[str, str]], str, str | None, list[str]]]:
            # Gradio supplies a stable session hash per browser page, so the
            # usage guard can separate visitors without an extra UI component.
            session_id = getattr(request, "session_hash", None)
            yield from respond(assistant, msg, hist, selected_mode, image, ids, session_id)

        shared_inputs = [message, chatbot, mode, image_input, pdf_state]
        submit_btn.click(
            fn=handle_message,
            inputs=shared_inputs,
            outputs=[chatbot, message, image_input, pdf_state],
        )
        message.submit(
            fn=handle_message,
            inputs=shared_inputs,
            outputs=[chatbot, message, image_input, pdf_state],
        )

        if pdf_status is not None:
            clear_btn.click(
                fn=lambda: (*clear_chat(assistant), [], ""),
                inputs=[],
                outputs=[chatbot, message, image_input, pdf_state, pdf_status],
            )
        else:
            clear_btn.click(
                fn=lambda: (*clear_chat(assistant), []),
                inputs=[],
                outputs=[chatbot, message, image_input, pdf_state],
            )

    return demo


def launch_app(demo) -> None:
    """Launch with Gradio 5/6 compatible options and optional password."""

    launch_kwargs: dict[str, object] = {
        "server_name": "0.0.0.0",
        "server_port": config.PORT,
        "share": False,
        "show_error": config.SHOW_ERRORS,
    }
    if GRADIO_MAJOR >= 6:
        launch_kwargs.update({"theme": APP_THEME, "css": CUSTOM_CSS, "head": APP_HEAD})
    if config.GRADIO_USERNAME and config.GRADIO_PASSWORD:
        launch_kwargs.update(
            {
                "auth": (config.GRADIO_USERNAME, config.GRADIO_PASSWORD),
                "auth_message": "This study assistant is private. Please sign in.",
            }
        )

    # 0.1 CPU on the free Render instance: one generation at a time avoids
    # starving the UI while a PDF is being parsed or an answer is generated.
    demo.queue(default_concurrency_limit=1, max_size=10)
    demo.launch(**launch_kwargs)
