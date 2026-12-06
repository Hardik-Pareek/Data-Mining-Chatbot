"""Tests for Gemini key rotation, quota classification, and web fallback."""

import threading
import time

import pytest
from google.genai import errors

from chatbot.gemini import (
    WEB_FAILURE_BILLING,
    WEB_FAILURE_QUOTA,
    WEB_FAILURE_UNAVAILABLE,
    WEB_FAILURE_UNSUPPORTED,
    AllKeysCoolingDownError,
    GeminiClientPool,
    GenerationError,
    LocationNotSupportedError,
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
    kind, code = _classify_web_failure(FakeApiError("429 RESOURCE_EXHAUSTED: quota exceeded", 429))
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


def _api_error(code: int, status: str) -> errors.APIError:
    return errors.APIError(
        code,
        {"error": {"code": code, "status": status, "message": "test failure"}},
    )


def _plain_pool(call, *, keys: int = 2) -> GeminiClientPool:
    """Build a pool without creating real clients or reading real API keys."""

    pool = GeminiClientPool.__new__(GeminiClientPool)
    pool.model = "test-model"
    pool.max_output_tokens = 2048
    pool.thinking_level = None
    pool.key_cooldown_seconds = 60
    pool.daily_cooldown_seconds = 3600
    pool.max_keys_per_request = 2
    pool.request_deadline_ms = 45000
    pool._lock = threading.Lock()
    pool._current_index = 0
    pool._key_blocked_until = {}
    pool._clients = [(f"GEMINI_KEY_{number + 1}", object()) for number in range(keys)]
    pool._web_blocked_until = 0.0
    pool._web_failure = None
    pool._web_error_code = None
    pool._circuit_blocked_until = 0.0
    pool._circuit_reason = None
    pool._call = call
    return pool


def test_first_request_quota_sweep_raises_quota_error():
    def quota(*_args, **_kwargs):
        raise _api_error(429, "RESOURCE_EXHAUSTED")

    pool = _plain_pool(quota)

    with pytest.raises(AllKeysCoolingDownError):
        pool._generate_plain(["hello"], "system")


def test_quota_sweep_is_capped_at_two_keys():
    calls: list[object] = []

    def quota(client, *_args, **_kwargs):
        calls.append(client)
        raise _api_error(429, "RESOURCE_EXHAUSTED")

    pool = _plain_pool(quota, keys=5)

    with pytest.raises(AllKeysCoolingDownError):
        pool._generate_plain(["hello"], "system")

    assert len(calls) == 2


def test_circuit_breaker_blocks_the_next_request():
    calls: list[object] = []

    def quota(client, *_args, **_kwargs):
        calls.append(client)
        raise _api_error(429, "RESOURCE_EXHAUSTED")

    pool = _plain_pool(quota)

    with pytest.raises(AllKeysCoolingDownError):
        pool.generate(["hello"], "system")
    assert len(calls) == 2

    with pytest.raises(AllKeysCoolingDownError):
        pool.generate(["hello"], "system")
    assert len(calls) == 2
    assert pool.circuit_status()["open"] is True


def test_daily_quota_parks_the_pool_for_an_hour():
    class DailyQuotaError(errors.APIError):
        def __init__(self) -> None:
            super().__init__(
                429,
                {
                    "error": {
                        "code": 429,
                        "status": "RESOURCE_EXHAUSTED",
                        "message": "Quota exceeded per day",
                    }
                },
            )
            self.message = "Quota exceeded per day"

    def quota(*_args, **_kwargs):
        raise DailyQuotaError()

    pool = _plain_pool(quota)

    with pytest.raises(AllKeysCoolingDownError):
        pool._generate_plain(["hello"], "system")

    status = pool.circuit_status()
    assert status["open"] is True
    assert status["retry_in_seconds"] > 1000


def test_request_deadline_stops_extra_attempts():
    calls: list[object] = []

    def slow(client, *_args, **_kwargs):
        calls.append(client)
        time.sleep(0.05)
        raise _api_error(500, "INTERNAL")

    pool = _plain_pool(slow, keys=3)
    pool.request_deadline_ms = 10

    with pytest.raises(GenerationError):
        pool.generate(["hello"], "system")

    assert len(calls) == 1


def test_plain_request_error_keeps_the_http_detail():
    def bad_request(*_args, **_kwargs):
        raise _api_error(400, "INVALID_ARGUMENT")

    pool = _plain_pool(bad_request)

    with pytest.raises(GenerationError) as caught:
        pool._generate_plain(["hello"], "system")

    message = str(caught.value)
    assert "HTTP 400" in message
    assert "INVALID_ARGUMENT" in message


def test_empty_model_response_names_the_finish_reason():
    class EmptyResponse:
        text = ""
        candidates = ()
        prompt_feedback = None
        usage_metadata = None

    pool = _plain_pool(lambda *_args, **_kwargs: EmptyResponse())

    with pytest.raises(GenerationError) as caught:
        pool._generate_plain(["hello"], "system")

    assert "no answer text" in str(caught.value)


class FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text
        self.candidates = ()
        self.prompt_feedback = None
        self.usage_metadata = None


def test_web_quota_falls_back_to_a_plain_model_answer():
    def call(*args, **_kwargs):
        use_web = args[3] if len(args) > 3 else False
        if use_web:
            raise _api_error(429, "RESOURCE_EXHAUSTED")
        return FakeResponse("notes answer")

    pool = _plain_pool(call)

    result = pool.generate(["hello"], "system", use_web=True)

    assert result.web_requested is True
    assert result.web_used is False
    assert result.web_failure is not None
    assert "quota" in result.web_failure
    assert result.text == "notes answer"
    assert pool._key_blocked_until == {}


def test_location_rejection_is_reported_actionably():
    location_error = errors.APIError(
        400,
        {
            "error": {
                "code": 400,
                "status": "FAILED_PRECONDITION",
                "message": "User location is not supported for the API use.",
            }
        },
    )

    pool = _plain_pool(lambda *_args, **_kwargs: (_ for _ in ()).throw(location_error))

    with pytest.raises(LocationNotSupportedError) as caught:
        pool._generate_plain(["hello"], "system")

    message = str(caught.value)
    assert "supported region" in message
    assert "API key" in message

    diagnostic = pool.diagnose_plain(["hello"], "system")
    assert diagnostic.hint is not None
    assert "Render Oregon" in diagnostic.hint
