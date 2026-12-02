from chatbot.assistant import NO_QUESTION_REPLY, StudyAssistant
from chatbot.knowledge import Document, KnowledgeIndex


class StubClientPool:
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, contents, system_prompt, use_web=False) -> str:
        self.calls += 1
        return "Stub answer"


def _assistant() -> tuple[StudyAssistant, StubClientPool]:
    index = KnowledgeIndex.from_documents(
        [
            Document(
                source="notes.pdf",
                page=1,
                text="Market basket analysis uses association rules such as bread and butter.",
            )
        ]
    )
    pool = StubClientPool()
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
