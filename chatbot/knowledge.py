"""PDF ingestion, chunking, and BM25 retrieval.

The module is intentionally free of Gemini/UI imports so it can be tested on its
own. ``KnowledgeIndex`` is immutable from the caller's point of view: build it
once at startup, or combine it with a visitor-uploaded PDF for one session.
"""

from __future__ import annotations

import hashlib
import heapq
import logging
import re
import shutil
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from rank_bm25 import BM25Okapi

from . import config

logger = logging.getLogger(__name__)

_WORD_PATTERN = re.compile(r"[a-z0-9]+")
_PDF_MAGIC = b"%PDF-"
# Extracted PDFs often contain C0/C1 controls, zero-width spaces, and direction
# marks. They make search tokens messy and can make the model API reject a
# request, so they are removed before anything is indexed or sent.
_CONTROL_PATTERN = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\ufeff]"
)

STOP_WORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "what",
        "when",
        "where",
        "which",
        "have",
        "has",
        "are",
        "was",
        "were",
        "you",
        "your",
        "how",
        "why",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "about",
        "explain",
        "define",
        "give",
        "tell",
        "show",
        "please",
        "into",
        "then",
        "than",
        "also",
        "some",
        "more",
        "most",
        "to",
        "of",
        "in",
        "on",
        "at",
        "by",
        "is",
        "as",
        "or",
        "be",
        "it",
        "its",
        "an",
        "a",
    }
)

NO_NOTES_MESSAGE = (
    "Course PDF notes are not configured yet. Add PDF files to the "
    "knowledge_base folder (or set PDF_DIR) and restart the app. "
    "I can still answer using general knowledge."
)
NO_MATCH_MESSAGE = (
    "No sufficiently relevant passage was found in the PDFs. "
    "Do not claim the notes contain information that was not found."
)


class PdfIngestError(ValueError):
    """Raised when an uploaded file is not a usable PDF."""


@dataclass(frozen=True, slots=True)
class Document:
    source: str
    page: int
    text: str


@dataclass(frozen=True, slots=True)
class Chunk:
    source: str
    page: int
    text: str


@dataclass(frozen=True, slots=True)
class UploadedPdf:
    path: Path
    original_name: str
    digest: str
    page_count: int
    chunk_count: int
    index: KnowledgeIndex


def normalize_token(token: str) -> str:
    """Apply a small, predictable plural stemming to a lowercase token."""

    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("es"):
        stem = token[:-2]
        if stem.endswith(("s", "x", "z", "ch", "sh")) and not stem.endswith("us"):
            return stem
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def sanitize_text(text: str) -> str:
    """Replace control/format characters and normalise whitespace.

    ``0x7f`` (DEL) is common as a decorative bullet in PDF notes, and other
    invisible characters survive extraction just as often. They used to leak
    into the prompt, so this runs both when a PDF is read and when a chunk is
    created from a document supplied directly (for example in tests).
    """

    text = (text or "").replace("\ufffd", " ")
    text = _CONTROL_PATTERN.sub(" ", text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clean_page_text(text: str) -> str:
    """Remove control characters and normalise whitespace from extracted text."""

    return sanitize_text(text)


def tokenize(text: str) -> list[str]:
    """Split text into searchable, normalised tokens."""

    return [
        normalize_token(word)
        for word in _WORD_PATTERN.findall((text or "").lower())
        if len(word) > 2 and word not in STOP_WORDS
    ]


def _read_pages(
    pdf_path: Path,
    *,
    max_pages: int | None = None,
) -> tuple[list[Document], int]:
    try:
        reader = PdfReader(str(pdf_path))
    except Exception as exc:  # pypdf raises several different exception types
        raise PdfIngestError(f"Could not open {pdf_path.name}: {exc}") from exc

    if reader.is_encrypted:
        raise PdfIngestError(f"{pdf_path.name} is password protected.")

    page_total = len(reader.pages)
    limit = page_total if max_pages is None else min(page_total, max_pages)
    documents: list[Document] = []

    for page_number in range(1, limit + 1):
        try:
            page_text = reader.pages[page_number - 1].extract_text() or ""
        except Exception:
            logger.warning("Skipping unreadable page %s of %s", page_number, pdf_path.name)
            continue
        page_text = _clean_page_text(page_text)
        if page_text:
            documents.append(Document(source=pdf_path.name, page=page_number, text=page_text))

    return documents, page_total


def load_documents(pdf_dir: Path) -> list[Document]:
    """Read every readable ``*.pdf`` in ``pdf_dir``.

    A broken or encrypted PDF is skipped with a warning instead of preventing
    the whole application from starting.
    """

    pdf_dir = Path(pdf_dir)
    documents: list[Document] = []
    if not pdf_dir.is_dir():
        logger.warning("PDF folder does not exist: %s", pdf_dir)
        return documents

    pdf_files = sorted(
        path for path in pdf_dir.iterdir() if path.is_file() and path.suffix.lower() == ".pdf"
    )

    for pdf_path in pdf_files:
        try:
            pages, total = _read_pages(pdf_path)
        except PdfIngestError as exc:
            logger.warning("Skipping PDF %s: %s", pdf_path.name, exc)
            continue
        logger.info("Loaded %s (%s/%s pages with text)", pdf_path.name, len(pages), total)
        documents.extend(pages)

    return documents


def split_into_chunks(
    documents: Iterable[Document],
    *,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[Chunk]:
    """Split documents into overlapping word windows."""

    chunk_size = max(1, chunk_size)
    step = max(1, chunk_size - max(0, overlap))
    chunks: list[Chunk] = []

    for document in documents:
        words = sanitize_text(document.text).split()
        for start in range(0, len(words), step):
            text = " ".join(words[start : start + chunk_size]).strip()
            if text:
                chunks.append(Chunk(source=document.source, page=document.page, text=text))
            if start + chunk_size >= len(words):
                break

    return chunks


class KnowledgeIndex:
    """A read-only BM25 index over PDF chunks."""

    __slots__ = ("_bm25", "_fingerprint", "_tokenized_chunks", "chunks")

    def __init__(self, chunks: Sequence[Chunk]):
        self.chunks = tuple(chunks)
        self._tokenized_chunks = [tokenize(chunk.text) for chunk in self.chunks]
        self._bm25 = BM25Okapi(self._tokenized_chunks) if self._tokenized_chunks else None
        self._fingerprint: str | None = None

    @classmethod
    def empty(cls) -> KnowledgeIndex:
        return cls(())

    @classmethod
    def from_documents(
        cls,
        documents: Iterable[Document],
        *,
        chunk_size: int = config.CHUNK_SIZE,
        overlap: int = config.CHUNK_OVERLAP,
    ) -> KnowledgeIndex:
        return cls(split_into_chunks(documents, chunk_size=chunk_size, overlap=overlap))

    @classmethod
    def combine(cls, indexes: Iterable[KnowledgeIndex]) -> KnowledgeIndex:
        """Merge several indexes, removing duplicate passages."""

        seen: set[tuple[str, int, str]] = set()
        merged: list[Chunk] = []
        for index in indexes:
            for chunk in index.chunks:
                identity = (chunk.source, chunk.page, chunk.text)
                if identity not in seen:
                    seen.add(identity)
                    merged.append(chunk)
        return cls(merged)

    @property
    def is_empty(self) -> bool:
        return not self.chunks

    @property
    def fingerprint(self) -> str:
        """Stable hash used in cache keys so answers never go stale."""

        if self._fingerprint is None:
            digest = hashlib.sha256()
            for chunk in self.chunks:
                digest.update(chunk.source.encode("utf-8", "ignore"))
                digest.update(b"|")
                digest.update(str(chunk.page).encode("ascii"))
                digest.update(b"|")
                digest.update(chunk.text.encode("utf-8", "ignore"))
                digest.update(b"\n")
            self._fingerprint = digest.hexdigest()[:24]
        return self._fingerprint

    def retrieve(
        self,
        question: str,
        previous_question: str = "",
        *,
        top_k: int = config.TOP_K,
        max_chars: int = config.MAX_CONTEXT_CHARS,
    ) -> tuple[str, list[Chunk]]:
        """Return the best passages and the chunks they came from."""

        if not self.chunks or self._bm25 is None:
            return NO_NOTES_MESSAGE, []

        query_tokens = tokenize(f"{question} {previous_question}")
        if not query_tokens:
            return NO_MATCH_MESSAGE, []

        scores = list(self._bm25.get_scores(query_tokens))
        if not any(score > 0 for score in scores):
            # BM25 IDF can be zero on tiny knowledge bases; fall back to a
            # simple token-overlap score so relevant passages are still found.
            query_tokens_set = set(query_tokens)
            scores = [
                float(len(query_tokens_set.intersection(chunk_tokens)))
                for chunk_tokens in self._tokenized_chunks
            ]

        candidate_count = min(len(self.chunks), max(top_k * 4, top_k))
        ranked = heapq.nlargest(
            candidate_count,
            range(len(self.chunks)),
            key=lambda index: scores[index],
        )

        selected: list[Chunk] = []
        seen_text: set[str] = set()
        page_uses: dict[tuple[str, int], int] = {}
        used_chars = 0

        for index in ranked:
            if scores[index] <= 0:
                break

            chunk = self.chunks[index]
            if chunk.text in seen_text:
                continue

            page_key = (chunk.source, chunk.page)
            if page_uses.get(page_key, 0) >= 2:
                continue

            remaining = max_chars - used_chars
            if remaining <= 0:
                break

            text = chunk.text[:remaining]
            selected.append(Chunk(source=chunk.source, page=chunk.page, text=text))
            seen_text.add(chunk.text)
            page_uses[page_key] = page_uses.get(page_key, 0) + 1
            used_chars += len(text)

            if len(selected) >= top_k:
                break

        if not selected:
            return NO_MATCH_MESSAGE, []

        return "\n\n---\n\n".join(chunk.text for chunk in selected), selected


def _safe_file_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._")
    return cleaned or "uploaded.pdf"


def ingest_uploaded_pdf(source_path: str | Path) -> UploadedPdf:
    """Validate, copy, and index a visitor-uploaded PDF.

    Uploads are copied to the OS temporary directory and removed when the chat
    is cleared or the index is evicted. They are never written into the
    repository.
    """

    source = Path(source_path)
    if not source.is_file():
        raise PdfIngestError("The uploaded file could not be read.")

    size_bytes = source.stat().st_size
    if size_bytes == 0:
        raise PdfIngestError("The uploaded PDF is empty.")
    if size_bytes > config.MAX_PDF_UPLOAD_MB * 1024 * 1024:
        raise PdfIngestError(f"PDF is too large. The limit is {config.MAX_PDF_UPLOAD_MB:g} MB.")

    with source.open("rb") as handle:
        if not handle.read(len(_PDF_MAGIC)).startswith(b"%PDF"):
            raise PdfIngestError("The uploaded file is not a valid PDF.")

    # Hash in blocks instead of loading the whole upload into memory; the free
    # Render instance only has 512 MB for Python, Gradio, and the index.
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    digest_hex = digest.hexdigest()

    upload_dir = Path(tempfile.gettempdir()) / "data-mining-chatbot" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored_path = upload_dir / (f"{digest_hex[:16]}-{_safe_file_name(source.name)}")

    if not stored_path.exists():
        shutil.copyfile(source, stored_path)

    documents, total_pages = _read_pages(stored_path, max_pages=config.MAX_PDF_PAGES)
    if not documents:
        raise PdfIngestError(
            "No readable text was found. Scanned PDFs need OCR, which is not enabled."
        )

    index = KnowledgeIndex.from_documents(documents)
    return UploadedPdf(
        path=stored_path,
        original_name=source.name,
        digest=digest_hex,
        page_count=total_pages,
        chunk_count=len(index.chunks),
        index=index,
    )
