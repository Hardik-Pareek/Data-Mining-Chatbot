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
)
from chatbot.knowledge import Chunk, Document, KnowledgeIndex
from chatbot.limits import UsageGuard


class StubClientPool:
    """Return a prepared answer and remember how it was asked for."""

    def __init__(self, result: GeneratedAnswer | str = "Stub answer") -> None:
        self.calls = 0
        self.result = result
        self.use_web_flags: list[bool] = []

    def generate(self, contents, system_prompt, use_web=False):
        self.calls += 1
        self.use_web_flags.append(use_web)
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


def _assistant(
    pool: StubClientPool | None = None,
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
    assistant = StudyAssistant(
        index,
        pool,
        system_prompt="test prompt",
        cache_size=8,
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
