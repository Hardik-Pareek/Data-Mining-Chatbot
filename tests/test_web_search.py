import io
import json
import os
import urllib.error

import pytest

from chatbot import config
from chatbot.web_search import (
    SerpstackSearch,
    WebSearchError,
    _parse_results,
    format_web_results,
)


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self) -> bytes:
        return self._body


def _search(*, api_key: str = "test-key", max_results: int = 2) -> SerpstackSearch:
    return SerpstackSearch(
        api_key=api_key,
        key_name="Serpstack",
        timeout=2,
        max_results=max_results,
    )


def _payload(**overrides) -> dict:
    payload = {
        "request": {"success": True},
        "search_information": {"total_results": 10},
        "organic_results": [
            {
                "position": 1,
                "title": "Data mining definition\u200b",
                "url": "https://example.com/data-mining",
                "snippet": "Data mining discovers patterns\x7f in large datasets.",
                "domain": "example.com",
            },
            {
                "position": 2,
                "title": "Another source",
                "url": "javascript:alert(1)",
                "snippet": "Unsafe URL should be ignored.",
            },
            {
                "position": 3,
                "title": "Second valid source",
                "url": "https://second.example.com/page",
                "snippet": "A second useful overview.",
            },
        ],
    }
    payload.update(overrides)
    return payload


def test_missing_key_is_a_configuration_error():
    with pytest.raises(WebSearchError) as caught:
        _search(api_key="").search("what is data mining")

    assert caught.value.category == "configuration"
    assert "Serpstack" in str(caught.value)


def test_one_collective_apilayer_key_is_accepted():
    expected = {
        "Serpstack",
        "SERPSTACK_API_KEY",
        "SERPSTACK_ACCESS_KEY",
        "APILAYER_ACCESS_KEY",
        "APILAYER_API_KEY",
    }

    assert expected.issubset(set(config.SERPSTACK_KEY_NAMES))


def test_numbered_apilayer_keys_are_collected_in_order(monkeypatch):
    for name in list(os.environ):
        if name in config.SERPSTACK_KEY_NAMES or config._SERPSTACK_NUMBERED_KEY.match(name):
            monkeypatch.delenv(name, raising=False)

    monkeypatch.setenv("APILAYER_ACCESS_KEY_7", "key-seven")
    monkeypatch.setenv("APILAYER_ACCESS_KEY_2", "key-two")
    monkeypatch.setenv("APILAYER_ACCESS_KEY_1", "key-one")
    monkeypatch.setenv("APILAYER_ACCESS_KEY_3", "key-one")

    keys = config._serpstack_keys()

    assert keys == (
        ("APILAYER_ACCESS_KEY_1", "key-one"),
        ("APILAYER_ACCESS_KEY_2", "key-two"),
        ("APILAYER_ACCESS_KEY_7", "key-seven"),
    )


def test_search_sends_key_and_query_to_serpstack(monkeypatch):
    captured = {}

    def fake_urlopen(request, **_kwargs):
        captured["url"] = request.full_url
        return FakeResponse(_payload())

    monkeypatch.setattr("chatbot.web_search.urllib.request.urlopen", fake_urlopen)

    outcome = _search().search("what is data mining")

    assert "api.apilayer.net/serpstack/search" in captured["url"]
    assert "access_key=test-key" in captured["url"]
    assert "query=what+is+data+mining" in captured["url"]
    assert len(outcome.results) == 2


def test_invalid_key_on_gateway_falls_back_to_the_legacy_host(monkeypatch):
    calls: list[str] = []
    body = json.dumps({"error": {"code": "invalid_access_key"}}).encode("utf-8")

    def fake_urlopen(request, **_kwargs):
        calls.append(request.full_url)
        if "api.apilayer.net" in request.full_url:
            raise urllib.error.HTTPError(
                request.full_url,
                401,
                "Unauthorized",
                {},
                io.BytesIO(body),
            )
        return FakeResponse(_payload())

    monkeypatch.setattr("chatbot.web_search.urllib.request.urlopen", fake_urlopen)

    outcome = _search().search("what is data mining")

    assert len(calls) == 2
    assert "api.apilayer.net/serpstack/search" in calls[0]
    assert "api.serpstack.com/search" in calls[1]
    assert len(outcome.results) == 2


def test_quota_error_rotates_to_the_next_key(monkeypatch):
    calls: list[str] = []
    body = json.dumps(
        {
            "success": False,
            "error": {
                "code": 104,
                "type": "usage_limit_reached",
                "info": "Your monthly request volume has been reached.",
            },
        }
    ).encode("utf-8")

    def fake_urlopen(request, **_kwargs):
        calls.append(request.full_url)
        if "access_key=first-key" in request.full_url:
            raise urllib.error.HTTPError(
                request.full_url,
                429,
                "Too Many Requests",
                {},
                io.BytesIO(body),
            )
        return FakeResponse(_payload())

    monkeypatch.setattr("chatbot.web_search.urllib.request.urlopen", fake_urlopen)
    search = SerpstackSearch(
        api_keys=(
            ("APILAYER_ACCESS_KEY_1", "first-key"),
            ("APILAYER_ACCESS_KEY_2", "second-key"),
        ),
        timeout=2,
        max_results=2,
    )

    outcome = search.search("what is data mining")

    assert len(calls) == 2
    assert "access_key=first-key" in calls[0]
    assert "access_key=second-key" in calls[1]
    assert len(outcome.results) == 2
    assert search.active_key_name == "APILAYER_ACCESS_KEY_2"


def test_invalid_key_does_not_rotate_to_the_next_key(monkeypatch):
    calls: list[str] = []
    body = json.dumps(
        {
            "success": False,
            "error": {
                "code": 101,
                "type": "invalid_access_key",
                "info": "Invalid access key.",
            },
        }
    ).encode("utf-8")

    def fake_urlopen(request, **_kwargs):
        calls.append(request.full_url)
        raise urllib.error.HTTPError(
            request.full_url,
            401,
            "Unauthorized",
            {},
            io.BytesIO(body),
        )

    monkeypatch.setattr("chatbot.web_search.urllib.request.urlopen", fake_urlopen)
    search = SerpstackSearch(
        api_keys=(
            ("APILAYER_ACCESS_KEY_1", "bad-key"),
            ("APILAYER_ACCESS_KEY_2", "second-key"),
        ),
        timeout=2,
    )

    with pytest.raises(WebSearchError) as caught:
        search.search("what is data mining")

    assert caught.value.category == "configuration"
    assert len(calls) == 2
    assert all("access_key=second-key" not in url for url in calls)


def test_all_quota_keys_report_quota(monkeypatch):
    calls: list[str] = []
    body = json.dumps(
        {
            "success": False,
            "error": {
                "code": 104,
                "type": "usage_limit_reached",
                "info": "Your monthly request volume has been reached.",
            },
        }
    ).encode("utf-8")

    def fake_urlopen(request, **_kwargs):
        calls.append(request.full_url)
        raise urllib.error.HTTPError(
            request.full_url,
            429,
            "Too Many Requests",
            {},
            io.BytesIO(body),
        )

    monkeypatch.setattr("chatbot.web_search.urllib.request.urlopen", fake_urlopen)
    search = SerpstackSearch(
        api_keys=(
            ("APILAYER_ACCESS_KEY_1", "first-key"),
            ("APILAYER_ACCESS_KEY_2", "second-key"),
        ),
        timeout=2,
    )

    with pytest.raises(WebSearchError) as caught:
        search.search("what is data mining")

    assert caught.value.category == "quota"
    assert "all 2 Serpstack keys" in str(caught.value)
    assert len(calls) == 2


def test_results_are_sanitized_and_unsafe_urls_are_dropped():
    outcome = _parse_results(_payload(), max_results=5)

    assert "\u200b" not in outcome.results[0].title
    assert "\x7f" not in outcome.results[0].snippet
    assert all(result.url.startswith(("http://", "https://")) for result in outcome.results)
    assert "javascript:" not in format_web_results(outcome)


def test_featured_answer_is_included_first():
    payload = _payload(
        answer_box={
            "title": "Quick definition",
            "answer": "Data mining is the discovery of patterns.",
            "link": "https://example.com/answer",
            "displayed_link": "example.com",
        }
    )

    outcome = _parse_results(payload, max_results=2)

    assert outcome.results[0].title == "Quick definition"
    assert outcome.results[0].snippet.startswith("Data mining is")


def test_usage_limit_reports_quota_without_leaking_the_key(monkeypatch):
    body = json.dumps(
        {
            "success": False,
            "error": {
                "code": 104,
                "type": "usage_limit_reached",
                "info": "Your monthly request volume has been reached.",
            },
        }
    ).encode("utf-8")

    def fake_urlopen(*_args, **_kwargs):
        raise urllib.error.HTTPError(
            "https://api.serpstack.com/search",
            429,
            "Too Many Requests",
            {},
            io.BytesIO(body),
        )

    monkeypatch.setattr("chatbot.web_search.urllib.request.urlopen", fake_urlopen)

    with pytest.raises(WebSearchError) as caught:
        _search(api_key="secret-key-123").search("data mining")

    assert caught.value.category == "quota"
    assert "usage_limit_reached" in str(caught.value)
    assert "secret-key-123" not in str(caught.value)


def test_invalid_key_reports_a_configuration_hint(monkeypatch):
    body = json.dumps(
        {
            "success": False,
            "error": {
                "code": 101,
                "type": "invalid_access_key",
                "info": "Invalid access key.",
            },
        }
    ).encode("utf-8")

    def fake_urlopen(*_args, **_kwargs):
        raise urllib.error.HTTPError(
            "https://api.serpstack.com/search",
            401,
            "Unauthorized",
            {},
            io.BytesIO(body),
        )

    monkeypatch.setattr("chatbot.web_search.urllib.request.urlopen", fake_urlopen)

    with pytest.raises(WebSearchError) as caught:
        _search().search("data mining")

    assert caught.value.category == "configuration"
    assert caught.value.hint is not None
    assert "Serpstack" in caught.value.hint
    assert "collective APILayer key" in caught.value.hint


def test_network_failure_is_transient(monkeypatch):
    def fake_urlopen(*_args, **_kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("chatbot.web_search.urllib.request.urlopen", fake_urlopen)

    with pytest.raises(WebSearchError) as caught:
        _search().search("data mining")

    assert caught.value.category == "unavailable"
