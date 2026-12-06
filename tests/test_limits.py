"""Tests for per-session and shared usage budget windows."""

from chatbot.limits import DAY_SECONDS, HOUR_SECONDS, UsageGuard

BASE = 1_000_000.0


class FakeClock:
    def __init__(self, now: float = BASE) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _guard(clock: FakeClock, **overrides) -> UsageGuard:
    settings = {
        "enabled": True,
        "session_per_hour": 2,
        "session_per_day": 5,
        "global_per_hour": 4,
        "global_per_day": 8,
    }
    settings.update(overrides)
    return UsageGuard(clock=clock, **settings)


def test_disabled_guard_always_allows():
    clock = FakeClock()
    guard = _guard(clock, enabled=False, session_per_hour=1, global_per_hour=1)

    assert all(guard.check("session").allowed for _ in range(5))


def test_session_hourly_limit_and_reset():
    clock = FakeClock()
    guard = _guard(clock, session_per_hour=2)

    assert guard.check("a").allowed
    assert guard.check("a").allowed
    denied = guard.check("a")
    assert not denied.allowed
    assert "hourly" in denied.reason
    assert 0 < denied.retry_after_seconds <= HOUR_SECONDS

    clock.now += HOUR_SECONDS + 1
    assert guard.check("a").allowed


def test_session_daily_limit_is_separate_from_hourly():
    clock = FakeClock()
    guard = _guard(clock, session_per_hour=10, session_per_day=2)

    assert guard.check("a").allowed
    assert guard.check("a").allowed
    denied = guard.check("a")
    assert not denied.allowed
    assert "daily" in denied.reason

    clock.now += DAY_SECONDS + 1
    assert guard.check("a").allowed


def test_global_budget_is_shared_between_sessions():
    clock = FakeClock()
    guard = _guard(clock, global_per_hour=2)

    assert guard.check("a").allowed
    assert guard.check("b").allowed
    denied = guard.check("c")
    assert not denied.allowed
    assert "shared hourly" in denied.reason


def test_denied_requests_do_not_increment_counters():
    clock = FakeClock()
    guard = _guard(clock, global_per_hour=1)

    assert guard.check("a").allowed
    assert not guard.check("a").allowed
    assert guard.snapshot() == {"global_hour": 1, "global_day": 1}


def test_blank_session_id_becomes_anonymous():
    clock = FakeClock()
    guard = _guard(clock, global_per_hour=1)

    assert guard.check("  ").allowed
    assert not guard.check("anonymous").allowed


def test_budgets_must_be_positive():
    import pytest

    clock = FakeClock()
    with pytest.raises(ValueError):
        _guard(clock, session_per_hour=0)
    with pytest.raises(ValueError):
        _guard(clock, global_per_day=0)
