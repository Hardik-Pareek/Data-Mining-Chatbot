"""Entry point for the PDF-grounded study assistant.

Render starts the backend with ``python app.py``. Netlify serves the static
landing page and embeds that backend in an iframe.
All application logic lives in the ``chatbot`` package so this file stays a
small, predictable composition root.
"""

from __future__ import annotations

import logging
import sys

from chatbot import config
from chatbot.assistant import StudyAssistant
from chatbot.gemini import GeminiClientPool, load_api_keys
from chatbot.knowledge import KnowledgeIndex, load_documents
from chatbot.ui import build_app, launch_app

logger = logging.getLogger("chatbot")


def configure_logging() -> None:
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stdout,
        force=True,
    )


def build_assistant() -> StudyAssistant:
    """Load the PDF knowledge base and wire it to Gemini."""

    config.PDF_DIR.mkdir(parents=True, exist_ok=True)
    documents = load_documents(config.PDF_DIR)

    if not documents:
        logger.warning(
            "No readable PDF text found in %s. Add text-based PDFs; scanned "
            "PDFs need OCR. The app will answer from general knowledge and "
            "visitor-uploaded PDFs.",
            config.PDF_DIR,
        )

    index = KnowledgeIndex.from_documents(documents)
    api_keys = load_api_keys()
    client_pool = GeminiClientPool(api_keys)

    logger.info(
        "Startup complete | pdf_pages=%s chunks=%s model=%s keys=%s subject=%s",
        len(documents),
        len(index.chunks),
        config.MODEL,
        client_pool.key_count,
        config.SUBJECT,
    )
    return StudyAssistant(index, client_pool)


def main() -> None:
    configure_logging()
    assistant = build_assistant()
    demo = build_app(assistant)
    launch_app(demo)


if __name__ == "__main__":
    main()
