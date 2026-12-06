"""Tests for streamed chat updates and study-guide discovery."""

from pathlib import Path

from chatbot import config
from chatbot.ui import respond, study_guide_path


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


def test_study_guide_path_returns_the_pdf_when_present(tmp_path, monkeypatch):
    guide = tmp_path / config.STUDY_GUIDE_FILE
    guide.write_bytes(b"%PDF-1.4 test")
    monkeypatch.setattr(config, "PDF_DIR", tmp_path)

    assert study_guide_path() == guide


def test_study_guide_path_is_none_when_the_pdf_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PDF_DIR", Path(tmp_path))

    assert study_guide_path() is None
