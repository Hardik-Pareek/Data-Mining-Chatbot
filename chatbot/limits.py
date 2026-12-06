"""Per-session and global request budgets for the free Gemini tier.

The app is public and the API key is finite, so every real generation is
counted against two ceilings:

* a per-session hourly and daily budget, keyed by the browser session id, and
* a process-wide hourly and daily budget shared by every visitor.

Cache hits and greetings never reach this module, so they cost nothing. A
denied request does not increment the counters; it returns a decision the
assistant turns into a notes-only answer.

Windows are fixed and aligned to the Unix epoch, not sliding, so a budget
resets at the next hour or day boundary.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

HOUR_SECONDS = 60 * 60
DAY_SECONDS = 24 * HOUR_SECONDS

# Keep the pruning work bounded even if a public deployment sees many sessions.
_MAX_TRACKED_KEYS = 5_000


@dataclass(frozen=True, slots=True)
class UsageDecision:
    """Whether a generation may run, and when it can be retried."""

    allowed: bool
    reason: str = ""
    retry_after_seconds: int = 0


class UsageGuard:
    """Thread-safe fixed-window request budget."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        session_per_hour: int = 10,
        session_per_day: int = 40,
        global_per_hour: int = 30,
        global_per_day: int = 150,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if session_per_hour < 1 or session_per_day < 1:
            raise ValueError("Session budgets must be at least 1.")
        if global_per_hour < 1 or global_per_day < 1:
            raise ValueError("Global budgets must be at least 1.")

        self.enabled = enabled
        self.session_per_hour = session_per_hour
        self.session_per_day = session_per_day
        self.global_per_hour = global_per_hour
        self.global_per_day = global_per_day
        self._clock = clock
        self._lock = threading.Lock()

        # (session_key, bucket) -> count
        self._session_hourly: dict[tuple[str, int], int] = {}
        self._session_daily: dict[tuple[str, int], int] = {}

        self._global_hour_bucket = -1
        self._global_hour_count = 0
        self._global_day_bucket = -1
        self._global_day_count = 0

    def check(self, session_key: str) -> UsageDecision:
        """Return an allowed decision and reserve one request, or deny."""

        if not self.enabled:
            return UsageDecision(True)

        key = session_key.strip() or "anonymous"
        now = self._clock()
        hour_bucket = int(now // HOUR_SECONDS)
        day_bucket = int(now // DAY_SECONDS)

        with self._lock:
            self._prune(hour_bucket, day_bucket)
            self._roll_global_windows(hour_bucket, day_bucket)

            if self._global_day_count >= self.global_per_day:
                return UsageDecision(
                    False,
                    "the shared daily AI budget is used up",
                    self._retry_after(now, day_bucket, DAY_SECONDS),
                )
            if self._global_hour_count >= self.global_per_hour:
                return UsageDecision(
                    False,
                    "the shared hourly AI budget is used up",
                    self._retry_after(now, hour_bucket, HOUR_SECONDS),
                )

            session_hour_key = (key, hour_bucket)
            session_day_key = (key, day_bucket)
            session_hour_count = self._session_hourly.get(session_hour_key, 0)
            session_day_count = self._session_daily.get(session_day_key, 0)

            if session_day_count >= self.session_per_day:
                return UsageDecision(
                    False,
                    "this session's daily AI budget is used up",
                    self._retry_after(now, day_bucket, DAY_SECONDS),
                )
            if session_hour_count >= self.session_per_hour:
                return UsageDecision(
                    False,
                    "this session's hourly AI budget is used up",
                    self._retry_after(now, hour_bucket, HOUR_SECONDS),
                )

            self._session_hourly[session_hour_key] = session_hour_count + 1
            self._session_daily[session_day_key] = session_day_count + 1
            self._global_hour_count += 1
            self._global_day_count += 1

        return UsageDecision(True)

    def snapshot(self) -> dict[str, int]:
        """Return the current counters for logs and admin diagnostics."""

        with self._lock:
            return {
                "global_hour": self._global_hour_count,
                "global_day": self._global_day_count,
            }

    def _roll_global_windows(self, hour_bucket: int, day_bucket: int) -> None:
        if hour_bucket != self._global_hour_bucket:
            self._global_hour_bucket = hour_bucket
            self._global_hour_count = 0
        if day_bucket != self._global_day_bucket:
            self._global_day_bucket = day_bucket
            self._global_day_count = 0

    def _prune(self, hour_bucket: int, day_bucket: int) -> None:
        if (
            len(self._session_hourly) <= _MAX_TRACKED_KEYS
            and len(self._session_daily) <= _MAX_TRACKED_KEYS
        ):
            return
        self._session_hourly = {
            key: count for key, count in self._session_hourly.items() if key[1] >= hour_bucket - 1
        }
        self._session_daily = {
            key: count for key, count in self._session_daily.items() if key[1] >= day_bucket - 1
        }

    @staticmethod
    def _retry_after(now: float, bucket: int, window: int) -> int:
        return max(1, int((bucket + 1) * window - now))
