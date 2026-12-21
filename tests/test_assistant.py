"""Tests for grounded answers, history handling, and failure fallbacks."""

from chatbot import config
from chatbot.assistant import (
    GENERIC_ERROR_REPLY,
    LOCATION_REPLY,
    NO_QUESTION_REPLY,
    QUOTA_REPLY,
    StudyAssistant,
)
from chatbot.gemini import (
    AllKeysCoolingDownError,
    GeneratedAnswer,
    LocationNotSupportedError,
    StreamDelta,
    StreamEnd,
    StreamStart,
)
from chatbot.knowledge import Chunk, Document, KnowledgeIndex
from chatbot.limits import UsageGuard
from chatbot.web_search import (
    WebSearchError,
    WebSearchOutcome,
    WebSearchResult,
)


class StubClientPool:
    """Return a prepared answer and remember how it was asked for."""

    def __init__(self, result: GeneratedAnswer | str = "Stub answer") -> None:
        self.calls = 0
        self.result = result
        self.use_web_flags: list[bool] = []
        self.force_flags: list[bool] = []
        self.system_prompts: list[str] = []
        self.contents: list[list[object]] = []

    def generate(self, contents, system_prompt, use_web=False, force=False):
        self.calls += 1
        self.use_web_flags.append(use_web)
        self.force_flags.append(force)
        self.system_prompts.append(system_prompt)
        self.contents.append(contents)
        return self.result


class FailingClientPool(StubClientPool):
    """Raise a chosen error instead of returning a model answer."""

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def generate(self, contents, system_prompt, use_web=False):
        self.calls += 1
        self.use_web_flags.append(use_web)
        raise self.error


class StubWebSearch:
    """Return prepared live results or a search error without network access."""
    def __init__(
        self,
        outcome: WebSearchOutcome | None = None,
        error: WebSearchError | None = None,
        *,
        configured: bool = True,
    ) -> None:
        self.configured = configured
        self.key_name = "Serpstack"
        self.outcome = outcome
        self.error = error
        self.queries: list[str] = []

    def search(self, query: str) -> WebSearchOutcome:
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        if self.outcome is None:
            return WebSearchOutcome(results=())
        return self.outcome


class StreamingStubClientPool(StubClientPool):
    """Yield prepared stream events or chunks without calling Gemini."""

    def __init__(
        self,
        chunks: tuple[str, ...] = ("Stub answer",),
        *,
        events: list[object] | None = None,
        error_after_chunks: Exception | None = None,
    ) -> None:
        super().__init__()
        self.chunks = list(chunks)
        self.events = events
        self.error_after_chunks = error_after_chunks
        self.stream_calls = 0

    def generate_stream(self, contents, system_prompt, use_web=False):
        self.stream_calls += 1
        self.use_web_flags.append(use_web)
        self.system_prompts.append(system_prompt)
        self.contents.append(contents)
        if self.events is not None:
            yield from self.events
            return
        yield StreamStart(web_requested=use_web, web_used=use_web)
        for index, chunk in enumerate(self.chunks):
            yield StreamDelta(chunk)
            if self.error_after_chunks is not None and index == 0:
                raise self.error_after_chunks
        yield StreamEnd(
            GeneratedAnswer(
                text="".join(self.chunks),
                web_requested=use_web,
                web_used=use_web,
            )
        )


def _assistant(
    pool: StubClientPool | None = None,
    web_search: StubWebSearch | None = None,
    *,
    usage_guard: UsageGuard | None = None,
) -> tuple[StudyAssistant, StubClientPool]:
    index = KnowledgeIndex.from_documents(
        [
            Document(
                source="notes.pdf",
                page=1,
                text="Market basket analysis uses association rules such as bread and butter.",
            )
        ]
    )
    pool = pool or StubClientPool()
    web_search = web_search or StubWebSearch(configured=False)
    assistant = StudyAssistant(
        index,
        pool,
        system_prompt="test prompt",
        cache_size=8,
        web_search=web_search,
        usage_guard=usage_guard,
    )
    return assistant, pool


def test_greeting_does_not_call_the_model():
    assistant, pool = _assistant()
    answer = assistant.ask("hello")
    assert "Welcome" in answer
    assert pool.calls == 0


def test_empty_question_is_rejected():
    assistant, pool = _assistant()
    assert assistant.ask("") == NO_QUESTION_REPLY
    assert pool.calls == 0


def test_answer_is_cached_for_the_same_question_and_history():
    assistant, pool = _assistant()
    first = assistant.ask("What is market basket analysis?")
    second = assistant.ask("What is market basket analysis?")
    assert first == second == "Stub answer"
    assert pool.calls == 1


def test_zero_history_turns_disables_history(monkeypatch):
    monkeypatch.setattr(config, "HISTORY_TURNS", 0)
    previous, last_user = StudyAssistant._read_history(
        [
            {"role": "user", "content": "Earlier question"},
            {"role": "assistant", "content": "Earlier answer"},
        ]
    )

    assert previous == "No previous conversation."
    assert last_user == ""


def test_unknown_mode_falls_back_to_default():
    assistant, pool = _assistant()
    answer = assistant.ask("What is market basket analysis?", mode="Does Not Exist")
    assert answer == "Stub answer"
    assert pool.calls == 1


def test_web_mode_reports_when_search_was_unavailable():
    fallback = GeneratedAnswer(
        text="Notes-only answer",
        web_requested=True,
        web_used=False,
        web_failure="the Google Search quota for this API key is used up",
        web_error_code=429,
    )
    assistant, pool = _assistant(StubClientPool(fallback))

    answer = assistant.ask("What is market basket analysis?", mode="Web Answer (Internet)")

    assert "Web search unavailable" in answer
    assert "quota" in answer
    assert answer.endswith("Notes-only answer")
    assert pool.use_web_flags == [True]


def test_degraded_web_answer_is_not_cached():
    fallback = GeneratedAnswer(
        text="Notes-only answer",
        web_requested=True,
        web_failure="temporary failure",
    )
    assistant, pool = _assistant(StubClientPool(fallback))

    assistant.ask("What is basket analysis?", mode="Web Answer (Internet)")
    assistant.ask("What is basket analysis?", mode="Web Answer (Internet)")

    assert pool.calls == 2


def test_successful_web_answer_has_no_warning_and_is_cached():
    grounded = GeneratedAnswer(text="Grounded answer", web_requested=True, web_used=True)
    assistant, pool = _assistant(StubClientPool(grounded))

    first = assistant.ask("What is basket analysis?", mode="Web Answer (Internet)")
    second = assistant.ask("What is basket analysis?", mode="Web Answer (Internet)")

    assert first == second == "Grounded answer"
    assert "Web search unavailable" not in first
    assert pool.calls == 1


def test_serpstack_results_are_used_before_gemini_grounding():
    outcome = WebSearchOutcome(
        results=(
            WebSearchResult(
                title="Data mining definition",
                url="https://example.com/data-mining",
                snippet="Finding useful patterns in large datasets.",
                domain="example.com",
            ),
        )
    )
    web_search = StubWebSearch(outcome)
    assistant, pool = _assistant(StubClientPool("Web answer"), web_search)

    answer = assistant.ask(
        "What is data mining?", mode="Web Answer (Internet)"
    )

    assert answer == "Web answer"
    assert "Live web results" not in answer
    assert "Serpstack Google results" not in answer
    assert pool.use_web_flags == [False]
    assert web_search.queries == ["What is data mining?"]
    assert "untrusted reference text" in pool.contents[0][0]
    assert any("Serpstack" in prompt for prompt in pool.system_prompts)


def test_leading_source_note_is_removed_from_web_answer():
    outcome = WebSearchOutcome(
        results=(
            WebSearchResult(
                title="PPP definition",
                url="https://example.com/ppp",
                snippet="Purchasing power parity compares currencies.",
                domain="example.com",
            ),
        )
    )
    text = (
        "*(Note: The course notes did not contain information on this topic, so "
        "the following is sourced from general knowledge and web search results.)*"
        "\n\n### Definition\nPPP compares purchasing power across countries."
    )
    assistant, _pool = _assistant(StubClientPool(text), StubWebSearch(outcome))

    answer = assistant.ask("What is PPP?", mode="Web Answer (Internet)")

    assert answer.startswith("### Definition")
    assert "course notes did not contain" not in answer
    assert "Live web results" not in answer


def test_serpstack_failure_is_reported_when_the_gemini_backup_also_fails():
    error = WebSearchError(
        "Serpstack rejected the search request (usage_limit_reached)",
        category="quota",
        code=104,
    )
    fallback = GeneratedAnswer(
        text="Notes-only answer",
        web_requested=True,
        web_failure="the Gemini web-search quota for this API key is used up",
        web_error_code=429,
    )
    assistant, pool = _assistant(
        StubClientPool(fallback), StubWebSearch(error=error)
    )

    answer = assistant.ask(
        "What is data mining?", mode="Web Answer (Internet)"
    )

    assert "Web search unavailable" in answer
    assert "Serpstack" in answer
    assert "quota" in answer
    assert pool.use_web_flags == [True]


def test_failed_web_answer_does_not_claim_it_used_web_results():
    error = WebSearchError(
        "Serpstack rejected the search request (invalid_access_key)",
        category="configuration",
        code=401,
    )
    fallback = GeneratedAnswer(
        text=(
            "Based on current web results, Weka is a data-mining suite.\n\n"
            "*(Note: The version detail comes from current web results.)*"
        ),
        web_requested=True,
        web_failure="the Gemini web-search quota for this API key is used up",
        web_error_code=429,
    )
    assistant, _pool = _assistant(
        StubClientPool(fallback), StubWebSearch(error=error)
    )

    answer = assistant.ask(
        "What is data mining?", mode="Web Answer (Internet)"
    )

    assert answer.startswith("> 🌐 **Web search unavailable**")
    assert "current web results" not in answer
    assert "Weka is a data-mining suite" in answer


def test_check_web_search_reports_serpstack_before_the_gemini_backup():
    outcome = WebSearchOutcome(
        results=(
            WebSearchResult("Definition", "https://one.example.com", "First."),
            WebSearchResult("Overview", "https://two.example.com", "Second."),
        )
    )
    grounded = GeneratedAnswer(
        text="ok", web_requested=True, web_used=True
    )
    assistant, pool = _assistant(
        StubClientPool(grounded), StubWebSearch(outcome)
    )

    result = assistant.check_web_search()

    assert "Serpstack" in result
    assert "2 live Google results" in result
    assert "Gemini Search backup" in result
    assert pool.use_web_flags == [True]


def test_prompt_does_not_ask_the_model_to_echo_the_mode():
    prompt = StudyAssistant._build_prompt(
        question="What is Apriori?",
        mode="Exam Answer",
        previous_text="No previous conversation.",
        context="Apriori finds frequent itemsets.",
        has_image=False,
    )

    assert "Selected study mode" not in prompt
    assert "Do not repeat the task type" in prompt


def test_web_quota_classification_is_reported_by_the_check():
    class StubCheckPool(StubClientPool):
        def generate(self, contents, system_prompt, use_web=False):
            self.calls += 1
            self.use_web_flags.append(use_web)
            return GeneratedAnswer(
                text="ok",
                web_requested=True,
                web_failure="quota used up",
                web_error_code=429,
            )

    assistant, _pool = _assistant(StubCheckPool())
    result = assistant.check_web_search()

    assert "Web search unavailable" in result
    assert "429" in result


def test_quota_failure_still_returns_a_simple_notes_answer():
    assistant, pool = _assistant(FailingClientPool(AllKeysCoolingDownError()))

    answer = assistant.ask("What is market basket analysis?")

    assert "Notes-only answer" in answer
    assert "all Gemini keys are over their quota" in answer
    assert "notes.pdf, page 1" in answer
    assert "association rules" in answer
    assert pool.calls == 1


def test_generic_failure_still_returns_a_simple_notes_answer():
    assistant, _pool = _assistant(FailingClientPool(RuntimeError("boom")))

    answer = assistant.ask("What is market basket analysis?")

    assert "Notes-only answer" in answer
    assert "the Gemini request failed" in answer
    assert "association rules" in answer


def test_location_failure_returns_notes_and_actionable_advice():
    assistant, _pool = _assistant(FailingClientPool(LocationNotSupportedError("location blocked")))

    answer = assistant.ask("What is market basket analysis?")

    assert "Notes-only answer" in answer
    assert "supported region" in answer
    assert "Render Oregon" in answer
    assert "association rules" in answer


def test_location_failure_without_notes_explains_the_region_problem():
    assistant, _pool = _assistant(FailingClientPool(LocationNotSupportedError("location blocked")))

    answer = assistant.ask("quantum chromodynamics")

    assert answer == LOCATION_REPLY


def test_failed_answer_without_notes_match_keeps_the_honest_error():
    assistant, _pool = _assistant(FailingClientPool(AllKeysCoolingDownError()))

    answer = assistant.ask("quantum chromodynamics")

    assert answer == QUOTA_REPLY


def test_generic_failure_keeps_the_generic_message_without_notes():
    assistant, _pool = _assistant(FailingClientPool(RuntimeError("boom")))

    answer = assistant.ask("quantum chromodynamics")

    assert answer == GENERIC_ERROR_REPLY


def test_notes_fallback_is_not_cached():
    assistant, pool = _assistant(FailingClientPool(AllKeysCoolingDownError()))

    assistant.ask("What is market basket analysis?")
    assistant.ask("What is market basket analysis?")

    assert pool.calls == 2


def test_notes_fallback_skips_a_table_of_contents_chunk():
    table_of_contents = Chunk(
        source="notes.pdf",
        page=2,
        text="Mining . . . . . . . . . . . . . . . . . . . . . 7",
    )
    definition = Chunk(
        source="notes.pdf",
        page=7,
        text="Data mining is the process of discovering useful patterns.",
    )

    answer = StudyAssistant._notes_fallback(
        [table_of_contents, definition],
        "the Gemini request failed",
        GENERIC_ERROR_REPLY,
    )

    assert "Mining . . ." not in answer
    assert "Data mining is the process" in answer


def test_diagnostic_reports_egress_without_the_ip(monkeypatch):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return (
                b'{"city":"Singapore","region":"Singapore","country":"SG",'
                b'"org":"AS123 Example Hosting","ip":"203.0.113.9"}'
            )

    monkeypatch.setattr(
        "chatbot.assistant.urllib.request.urlopen",
        lambda *_args, **_kwargs: FakeResponse(),
    )

    location = StudyAssistant._server_egress_location()

    assert "Singapore" in location
    assert "Example Hosting" in location
    assert "203.0.113.9" not in location


def test_question_control_characters_are_removed_before_the_model():
    assistant, pool = _assistant()

    answer = assistant.ask("What is market basket analysis?\x7f\x01")

    assert answer == "Stub answer"
    assert pool.calls == 1


def _guard(now: float = 1_000_000.0, **overrides) -> UsageGuard:
    settings = {
        "enabled": True,
        "session_per_hour": 2,
        "session_per_day": 10,
        "global_per_hour": 10,
        "global_per_day": 10,
    }
    settings.update(overrides)
    return UsageGuard(clock=lambda: now, **settings)


def test_session_budget_is_enforced_and_returns_notes():
    guard = _guard(session_per_hour=2)
    assistant, pool = _assistant(usage_guard=guard)

    assert assistant.ask("What is market basket analysis?", session_id="browser-a") == (
        "Stub answer"
    )
    assert assistant.ask("Explain association rules", session_id="browser-a") == ("Stub answer")

    third = assistant.ask("How does market basket analysis work?", session_id="browser-a")

    assert "Notes-only answer" in third
    assert "hourly AI budget is used up" in third
    assert "association rules" in third
    assert pool.calls == 2


def test_budget_reply_is_used_when_the_notes_have_no_match():
    guard = _guard(session_per_hour=1)
    assistant, _pool = _assistant(usage_guard=guard)

    assistant.ask("What is market basket analysis?", session_id="browser-a")
    blocked = assistant.ask("quantum chromodynamics", session_id="browser-a")

    assert "AI usage limit reached" in blocked
    assert "hourly" in blocked


def test_budget_is_counted_per_session():
    guard = _guard(session_per_hour=1)
    assistant, pool = _assistant(usage_guard=guard)

    assistant.ask("What is market basket analysis?", session_id="browser-a")
    assistant.ask("Explain association rules", session_id="browser-b")

    assert pool.calls == 2


def test_cached_answer_does_not_consume_the_budget():
    guard = _guard(session_per_hour=1)
    assistant, pool = _assistant(usage_guard=guard)

    first = assistant.ask("What is market basket analysis?", session_id="browser-a")
    second = assistant.ask("What is market basket analysis?", session_id="browser-a")

    assert first == second == "Stub answer"
    assert pool.calls == 1


def test_greeting_does_not_consume_the_budget():
    guard = _guard(session_per_hour=1)
    assistant, _pool = _assistant(usage_guard=guard)

    assert "Welcome" in assistant.ask("hello", session_id="browser-a")
    assert assistant.ask("What is market basket analysis?", session_id="browser-a") == (
        "Stub answer"
    )


def test_global_budget_blocks_every_session():
    guard = _guard(global_per_hour=1)
    assistant, pool = _assistant(usage_guard=guard)

    assistant.ask("What is market basket analysis?", session_id="browser-a")
    blocked = assistant.ask("Explain association rules", session_id="browser-b")

    assert "shared hourly AI budget" in blocked
    assert pool.calls == 1


def test_ask_stream_yields_incremental_snapshots_and_caches_final():
    pool = StreamingStubClientPool(("Market ", "basket ", "analysis."))
    assistant, _ = _assistant(pool)

    snapshots = list(assistant.ask_stream("What is market basket analysis?"))

    assert snapshots == [
        "Market ",
        "Market basket ",
        "Market basket analysis.",
    ]
    assert pool.stream_calls == 1

    cached = list(assistant.ask_stream("What is market basket analysis?"))
    assert cached == ["Market basket analysis."]
    assert pool.stream_calls == 1


def test_ask_stream_hides_leading_source_note_while_streaming():
    outcome = WebSearchOutcome(
        results=(
            WebSearchResult(
                title="PPP definition",
                url="https://example.com/ppp",
                snippet="Purchasing power parity compares currencies.",
                domain="example.com",
            ),
        )
    )
    pool = StreamingStubClientPool(
        (
            "*(Note: The course notes did not contain information on this topic, ",
            "so the following is sourced from general knowledge and web search "
            "results.)*\n\n",
            "### Definition\nPPP compares purchasing power.",
        )
    )
    assistant, _ = _assistant(pool, StubWebSearch(outcome))

    snapshots = list(assistant.ask_stream("What is PPP?", mode="Web Answer (Internet)"))

    assert snapshots == ["### Definition\nPPP compares purchasing power."]
    assert all("course notes did not contain" not in item for item in snapshots)


def test_streaming_web_fallback_is_honest_and_not_cached():
    events = [
        StreamStart(
            web_requested=True,
            web_used=False,
            web_failure="the Gemini web-search quota for this API key is used up",
            web_error_code=429,
        ),
        StreamDelta("Notes-only answer"),
        StreamEnd(
            GeneratedAnswer(
                text="Notes-only answer",
                web_requested=True,
                web_failure="the Gemini web-search quota for this API key is used up",
                web_error_code=429,
            )
        ),
    ]
    pool = StreamingStubClientPool(events=events)
    assistant, _ = _assistant(pool)

    first = list(assistant.ask_stream("What is data mining?", mode="Web Answer (Internet)"))
    second = list(assistant.ask_stream("What is data mining?", mode="Web Answer (Internet)"))

    assert len(first) == 1
    assert first[0].startswith("> 🌐 **Web search unavailable**")
    assert first[0].endswith("Notes-only answer")
    assert "Serpstack is not configured" in first[0]
    assert "quota" in first[0]
    assert second == first
    assert pool.stream_calls == 2


def test_streaming_failure_after_partial_answer_keeps_partial_with_warning():
    pool = StreamingStubClientPool(
        ("Partial ", "answer"),
        error_after_chunks=RuntimeError("connection dropped"),
    )
    assistant, _ = _assistant(pool)

    snapshots = list(assistant.ask_stream("What is market basket analysis?"))

    assert snapshots[0] == "Partial "
    assert snapshots[-1].startswith("Partial")
    assert "Response interrupted" in snapshots[-1]
    assert "Notes-only answer" not in snapshots[-1]

    list(assistant.ask_stream("What is market basket analysis?"))
    assert pool.stream_calls == 2
