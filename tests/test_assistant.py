from chatbot.assistant import NO_QUESTION_REPLY, StudyAssistant
from chatbot.gemini import GeneratedAnswer
from chatbot.knowledge import Document, KnowledgeIndex


class StubClientPool:
    """Return a prepared answer and remember how it was asked for."""

    def __init__(self, result: GeneratedAnswer | str = "Stub answer") -> None:
        self.calls = 0
        self.result = result
        self.use_web_flags: list[bool] = []
        self.force_flags: list[bool] = []

    def generate(self, contents, system_prompt, use_web=False, force=False):
        self.calls += 1
        self.use_web_flags.append(use_web)
        self.force_flags.append(force)
        return self.result


def _assistant(pool: StubClientPool | None = None) -> tuple[StudyAssistant, StubClientPool]:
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
    return StudyAssistant(index, pool, system_prompt="test prompt", cache_size=8), pool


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

    answer = assistant.ask(
        "What is market basket analysis?", mode="Web Answer (Internet)"
    )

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
    grounded = GeneratedAnswer(
        text="Grounded answer", web_requested=True, web_used=True
    )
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
        def generate(self, contents, system_prompt, use_web=False, force=False):
            self.calls += 1
            self.use_web_flags.append(use_web)
            self.force_flags.append(force)
            return GeneratedAnswer(
                text="ok",
                web_requested=True,
                web_failure="quota used up",
                web_error_code=429,
            )

    assistant, pool = _assistant(StubCheckPool())
    result = assistant.check_web_search()

    assert "Web search unavailable" in result
    assert "429" in result
    assert pool.force_flags == [True]
