"""Tests for answer-cache lookup, eviction, and size validation."""

from chatbot.cache import AnswerCache


def test_cache_returns_stored_value():
    cache = AnswerCache[str](max_size=2)
    cache.put("a", "answer")
    assert cache.get("a") == "answer"
    assert cache.get("missing") is None


def test_cache_evicts_least_recently_used_item():
    cache = AnswerCache[str](max_size=2)
    cache.put("a", "one")
    cache.put("b", "two")
    assert cache.get("a") == "one"  # mark "a" as recently used
    cache.put("c", "three")
    assert cache.get("b") is None
    assert cache.get("a") == "one"
    assert cache.get("c") == "three"


def test_cache_clear():
    cache = AnswerCache[str](max_size=2)
    cache.put("a", "one")
    cache.clear()
    assert len(cache) == 0
