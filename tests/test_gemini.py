from chatbot.gemini import (
    WEB_FAILURE_BILLING,
    WEB_FAILURE_QUOTA,
    WEB_FAILURE_UNAVAILABLE,
    WEB_FAILURE_UNSUPPORTED,
    _classify_web_failure,
    _error_code,
)


class FakeApiError(Exception):
    def __init__(self, message: str, code: object = None) -> None:
        super().__init__(message)
        self.code = code


def test_error_code_accepts_ints_and_numeric_strings():
    assert _error_code(FakeApiError("boom", 429)) == 429
    assert _error_code(FakeApiError("boom", "503")) == 503
    assert _error_code(FakeApiError("boom", None)) is None
    assert _error_code(FakeApiError("boom", "not-a-number")) is None


def test_quota_errors_are_classified():
    kind, code = _classify_web_failure(
        FakeApiError("429 RESOURCE_EXHAUSTED: quota exceeded", 429)
    )
    assert (kind, code) == (WEB_FAILURE_QUOTA, 429)


def test_permission_errors_are_classified_as_billing():
    kind, code = _classify_web_failure(
        FakeApiError("403 PERMISSION_DENIED: billing account required", 403)
    )
    assert (kind, code) == (WEB_FAILURE_BILLING, 403)


def test_tool_support_errors_are_classified_as_unsupported():
    kind, _ = _classify_web_failure(
        FakeApiError("400 INVALID_ARGUMENT: google_search is not supported", 400)
    )
    assert kind == WEB_FAILURE_UNSUPPORTED


def test_network_errors_are_transient():
    kind, code = _classify_web_failure(ConnectionError("connection reset"))
    assert (kind, code) == (WEB_FAILURE_UNAVAILABLE, None)
