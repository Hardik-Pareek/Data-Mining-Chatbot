from chatbot.knowledge import (
    NO_MATCH_MESSAGE,
    NO_NOTES_MESSAGE,
    Document,
    KnowledgeIndex,
    normalize_token,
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
