"""Tests for streamed chat updates and response errors."""

from chatbot.ui import respond


class StubAssistant:
    def __init__(self, answer: str = "Stub answer", error: Exception | None = None) -> None:
        self.answer = answer
        self.error = error
        self.kwargs: dict[str, object] = {}

    def ask(self, **kwargs: object) -> str:
        self.kwargs = kwargs
        if self.error is not None:
            raise self.error
        return self.answer


class StubStreamingAssistant:
    def __init__(
        self,
        snapshots: list[str],
        error: Exception | None = None,
    ) -> None:
        self.snapshots = snapshots
        self.error = error
        self.kwargs: dict[str, object] = {}

    def ask_stream(self, **kwargs: object):
        self.kwargs = kwargs
        yield from self.snapshots
        if self.error is not None:
            raise self.error


def test_respond_shows_the_question_and_a_thinking_bubble_first():
    assistant = StubAssistant()

    stream = respond(
        assistant,
        "What is market basket analysis?",
        [],
        "Exam Answer",
        None,
        [],
        "session-1",
    )

    first_history, cleared_message, image, pdf_ids = next(stream)
    assert first_history[0] == {
        "role": "user",
        "content": "What is market basket analysis?",
    }
    assert first_history[1]["role"] == "assistant"
    assert "Thinking" in first_history[1]["content"]
    assert cleared_message == ""
    assert image is None
    assert pdf_ids == []

    final_history, _, image, _ = next(stream)
    assert final_history[-1] == {"role": "assistant", "content": "Stub answer"}
    assert image is None
    assert assistant.kwargs["history"] == []
    assert assistant.kwargs["session_id"] == "session-1"


def test_respond_keeps_history_separate_from_the_current_question():
    assistant = StubAssistant()
    past = [
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": "Earlier answer"},
    ]

    stream = respond(assistant, "Follow-up", past, "Exam Answer", None, [], "s")
    first_history, *_ = next(stream)
    list(stream)

    assert assistant.kwargs["history"] == past
    assert [item["content"] for item in first_history[:2]] == [
        "Earlier question",
        "Earlier answer",
    ]


def test_respond_keeps_the_image_until_generation_finishes():
    assistant = StubAssistant()

    stream = respond(assistant, "", [], "Exam Answer", r"C:\tmp\question.png", [], "s")
    first_history, _, image, _ = next(stream)
    _second_history, _, image_after, _ = next(stream)

    assert "Image attached" in first_history[-2]["content"]
    assert image == r"C:\tmp\question.png"
    assert image_after is None
    assert assistant.kwargs["image_path"] == r"C:\tmp\question.png"
    assert assistant.kwargs["question"] == ""


def test_respond_shows_a_message_when_nothing_was_sent():
    assistant = StubAssistant()

    results = list(respond(assistant, "   ", [], "Exam Answer", None, [], "s"))

    assert len(results) == 1
    assert "Please type a question" in results[0][0][-1]["content"]
    assert assistant.kwargs == {}


def test_respond_turns_an_unexpected_error_into_a_reply():
    assistant = StubAssistant(error=RuntimeError("boom"))

    results = list(respond(assistant, "Question", [], "Exam Answer", None, [], "s"))

    assert len(results) == 2
    assert results[-1][0][-1]["role"] == "assistant"
    assert "couldn't process that request" in results[-1][0][-1]["content"]


def test_respond_streams_snapshots_progressively():
    assistant = StubStreamingAssistant(["Part", "Partial answer"])

    stream = respond(assistant, "Question", [], "Exam Answer", None, [], "session-1")
    first_history, *_ = next(stream)
    assert "Thinking" in first_history[-1]["content"]

    results = list(stream)

    assert [result[0][-1]["content"] for result in results] == [
        "Part",
        "Partial answer",
    ]
    assert all(result[2] is None for result in results)
    assert assistant.kwargs["question"] == "Question"
    assert assistant.kwargs["session_id"] == "session-1"


def test_respond_streaming_keeps_image_until_the_final_update():
    assistant = StubStreamingAssistant(["Part", "Partial answer"])
    image_path = r"C:\tmp\question.png"

    stream = respond(assistant, "Question", [], "Exam Answer", image_path, [], "s")
    first_history, _, first_image, _ = next(stream)
    assert "Thinking" in first_history[-1]["content"]
    assert first_image == image_path

    results = list(stream)

    assert [result[0][-1]["content"] for result in results] == [
        "Part",
        "Partial answer",
        "Partial answer",
    ]
    assert results[0][2] == image_path
    assert results[1][2] == image_path
    assert results[-1][2] is None


def test_respond_streaming_error_returns_a_friendly_message():
    assistant = StubStreamingAssistant(["Partial"], error=RuntimeError("boom"))

    results = list(respond(assistant, "Question", [], "Exam Answer", None, [], "s"))

    assert results[-2][0][-1]["content"] == "Partial"
    assert "couldn't process that request" in results[-1][0][-1]["content"]
