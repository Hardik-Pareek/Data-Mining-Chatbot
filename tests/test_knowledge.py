"""Tests for PDF cleaning, chunking, and BM25 retrieval."""

from chatbot.knowledge import (
    NO_MATCH_MESSAGE,
    NO_NOTES_MESSAGE,
    Document,
    KnowledgeIndex,
    normalize_token,
    sanitize_text,
    split_into_chunks,
    tokenize,
)


def _index() -> KnowledgeIndex:
    documents = [
        Document(
            source="notes.pdf",
            page=1,
            text=(
                "The Apriori algorithm finds frequent itemsets using support "
                "and confidence thresholds. It generates candidate itemsets "
                "level by level."
            ),
        ),
        Document(
            source="notes.pdf",
            page=2,
            text=(
                "A decision tree splits data using attribute tests. Entropy "
                "and information gain decide the best split."
            ),
        ),
    ]
    return KnowledgeIndex.from_documents(documents, chunk_size=60, overlap=10)


def test_normalize_token_handles_simple_plurals():
    assert normalize_token("algorithms") == "algorithm"
    assert normalize_token("classes") == "class"
    assert normalize_token("business") == "business"
    assert normalize_token("analysis") == "analysis"


def test_tokenize_drops_stop_words():
    tokens = tokenize("What is the Apriori algorithm?")
    assert "apriori" in tokens
    assert "algorithm" in tokens
    assert "the" not in tokens


def test_chunks_overlap_without_losing_text():
    documents = [Document(source="a.pdf", page=1, text="one two three four five six")]
    chunks = split_into_chunks(documents, chunk_size=3, overlap=1)
    assert [chunk.text for chunk in chunks] == [
        "one two three",
        "three four five",
        "five six",
    ]


def test_retrieval_returns_the_matching_topic():
    index = _index()
    context, chunks = index.retrieve("How does the Apriori algorithm work?")
    assert "Apriori" in context
    assert chunks
    assert all("decision tree" not in chunk.text.lower() for chunk in chunks)


def test_empty_index_explains_that_notes_are_missing():
    context, chunks = KnowledgeIndex.empty().retrieve("anything")
    assert context == NO_NOTES_MESSAGE
    assert chunks == []


def test_unmatched_question_returns_honest_message():
    context, chunks = _index().retrieve("quantum chromodynamics")
    assert context == NO_MATCH_MESSAGE
    assert chunks == []


def test_fingerprint_changes_when_content_changes():
    first = _index()
    second = KnowledgeIndex.from_documents(
        [Document(source="notes.pdf", page=1, text="completely different content")]
    )
    assert first.fingerprint != second.fingerprint


def test_sanitize_text_removes_pdf_control_characters():
    raw = "QUICK REVISION \x7f Data mining\n\x01valid, novel, useful\x0b patterns\x00"
    cleaned = sanitize_text(raw)

    assert "\x7f" not in cleaned
    assert "\x01" not in cleaned
    assert "\x0b" not in cleaned
    assert "\x00" not in cleaned
    assert "QUICK REVISION" in cleaned
    assert "valid, novel, useful" in cleaned


def test_chunks_never_contain_control_characters():
    documents = [
        Document(
            source="notes.pdf",
            page=1,
            text="Data mining \x7f discovers \u200bvalid, novel, useful patterns.",
        )
    ]
    chunks = split_into_chunks(documents, chunk_size=20, overlap=5)

    assert chunks
    for chunk in chunks:
        assert all(
            ord(character) >= 32 or character in "\n\t\r"
            for character in chunk.text
        )


def test_retrieved_context_is_clean():
    documents = [
        Document(
            source="notes.pdf",
            page=1,
            text="Data mining \x7f discovers valid, novel, useful patterns.",
        )
    ]
    index = KnowledgeIndex.from_documents(documents, chunk_size=20, overlap=5)
    context, _chunks = index.retrieve("what is data mining")

    assert "Data mining" in context
    assert "\x7f" not in context
