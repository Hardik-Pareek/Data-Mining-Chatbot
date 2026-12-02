"""Gradio user interface for the study assistant."""

from __future__ import annotations

import html
import logging
from collections.abc import Sequence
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
    '<meta name="viewport" content="width=device-width, initial-scale=1">'
)

CUSTOM_CSS = """
/* Keep the original Gradio design, colours, labels and icons. */
.gradio-container {
    width: 100% !important;
    max-width: 1400px !important;
    margin: 0 auto !important;
    padding: clamp(8px, 1.5vw, 18px) !important;
}

.hero {
    text-align: center;
    padding: clamp(12px, 2.2vh, 24px) 12px;
    background: linear-gradient(135deg, #fff7ed, #ffedd5);
    border: 1px solid #fed7aa;
    border-radius: 18px;
    margin-bottom: clamp(8px, 1.5vh, 16px);
}

.brand-mark {
    font-size: 42px;
}

.hero h1 {
    color: #9a3412;
    font-size: clamp(22px, 2.2vw, 30px);
}

.hero p {
    color: #57534e;
}

.greeting {
    background: #fff7ed;
    color: #000000 !important;
    border-left: 4px solid #f97316;
    border-radius: 8px;
    padding: clamp(9px, 1.5vh, 14px);
    margin: 8px 0 12px;
}

.greeting * {
    color: #000000 !important;
}

/* The chat area adapts to the available screen; messages scroll inside it. */
#chat-window {
    height: clamp(220px, 36dvh, 460px) !important;
    min-height: 220px !important;
}

#send-question {
    min-width: 48px !important;
    height: 46px !important;
    font-size: 22px !important;
}

.footer {
    text-align: center;
    color: #78716c;
    font-size: 12px;
    padding: 10px 0 4px;
}

@media (max-width: 600px) {
    .gradio-container {
        padding: 8px !important;
    }

    .hero {
        padding: 12px 8px;
        border-radius: 14px;
    }

    .brand-mark {
        font-size: 34px;
    }

    .hero h1 {
        font-size: 22px;
    }

    .greeting {
        margin: 6px 0 10px;
    }

    #chat-window {
        height: clamp(200px, 32dvh, 360px) !important;
        min-height: 200px !important;
    }
}

@media (max-height: 700px) {
    .hero {
        padding-top: 8px;
        padding-bottom: 8px;
        margin-bottom: 8px;
    }

    .brand-mark {
        font-size: 30px;
    }

    .hero h1 {
        font-size: 23px;
        margin: 4px 0;
    }

    .hero p {
        margin: 4px 0;
    }

    .greeting {
        padding: 8px 10px;
        margin: 5px 0 8px;
    }

    #chat-window {
        height: 30dvh !important;
        min-height: 190px !important;
    }

    .footer {
        padding-top: 6px;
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
) -> tuple[list[dict[str, str]], str, None, list[str]]:
    """Append the user message and the assistant answer to the chat history."""

    updated_history: list[dict[str, str]] = list(history or [])  # type: ignore[arg-type]
    message = (message or "").strip()

    if not message and image_path is None:
        updated_history.append(
            {"role": "assistant", "content": "Please type a question or upload an image."}
        )
        return updated_history, "", None, list(pdf_ids or [])

    user_display = message
    if image_path is not None:
        if not user_display:
            user_display = "Please answer the question in this image."
        user_display += "\n\n📷 Image attached"

    try:
        answer = assistant.ask(
            question=message,
            history=updated_history,
            mode=mode,
            image_path=image_path,
            pdf_ids=pdf_ids,
        )
    except Exception:
        logger.exception("Error while generating chatbot response")
        answer = (
            "Sorry, I couldn't process that request. Please try again and check "
            "the error log if the issue continues."
        )

    updated_history.append({"role": "user", "content": user_display})
    updated_history.append({"role": "assistant", "content": str(answer)})
    return updated_history, "", None, list(pdf_ids or [])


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


def clear_chat() -> tuple[list[object], str, None]:
    """Reset the conversation, image, and message box."""

    return [], "", None


def build_app(assistant: StudyAssistant):
    """Create the Gradio Blocks application."""

    if GRADIO_MAJOR >= 6:
        blocks = gr.Blocks()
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
            Ask questions from your notes, upload your own PDF, or upload an image.
        </div>
        """
        )

        mode = gr.Dropdown(
            choices=list(config.STUDY_MODES),
            value=config.DEFAULT_MODE,
            label="Study Mode",
        )

        chatbot = gr.Chatbot(
            height=460,
            label="Chatbot",
            elem_id="chat-window",
            **_chatbot_component_kwargs(),
        )

        with gr.Row():
            image_input = gr.Image(
                type="filepath",
                label="📷 Upload a question image (optional)",
                sources=["upload"],
                height=190,
            )

            pdf_state = gr.State([])
            if config.ALLOW_PDF_UPLOAD:
                pdf_upload = gr.File(
                    label="📄 Add your own PDF notes (optional, this chat only)",
                    file_types=[".pdf"],
                    file_count="multiple",
                    type="filepath",
                )
                pdf_status = gr.Markdown("")
                pdf_upload.upload(
                    fn=lambda paths, ids: add_pdf(assistant, paths, ids),
                    inputs=[pdf_upload, pdf_state],
                    outputs=[pdf_state, pdf_status, pdf_upload],
                )
            else:
                pdf_upload = None
                pdf_status = None

        with gr.Row():
            message = gr.Textbox(
                placeholder=f"Ask anything about {config.SUBJECT}...",
                label="Your question",
                show_label=False,
                lines=1,
                max_lines=5,
                scale=8,
                container=False,
            )
            submit_btn = gr.Button(
                "↑",
                variant="primary",
                elem_id="send-question",
                scale=0,
                min_width=48,
            )

        clear_btn = gr.Button("Clear Chat")

        gr.HTML(
            f"""
        <div class="footer">
            Made by {SAFE_OWNER} · Amity Business School
        </div>
        """
        )

        shared_inputs = [message, chatbot, mode, image_input, pdf_state]
        submit_btn.click(
            fn=lambda msg, hist, selected_mode, image, ids: respond(
                assistant, msg, hist, selected_mode, image, ids
            ),
            inputs=shared_inputs,
            outputs=[chatbot, message, image_input, pdf_state],
        )
        message.submit(
            fn=lambda msg, hist, selected_mode, image, ids: respond(
                assistant, msg, hist, selected_mode, image, ids
            ),
            inputs=shared_inputs,
            outputs=[chatbot, message, image_input, pdf_state],
        )

        if pdf_status is not None:
            clear_btn.click(
                fn=lambda: (*clear_chat(), [], ""),
                inputs=[],
                outputs=[chatbot, message, image_input, pdf_state, pdf_status],
            )
        else:
            clear_btn.click(
                fn=lambda: (*clear_chat(), []),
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

    demo.queue(default_concurrency_limit=3, max_size=20)
    demo.launch(**launch_kwargs)
