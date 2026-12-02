"""Gemini client management with key rotation, cooldowns, and web fallback."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass

from google import genai
from google.genai import errors, types

from . import config

logger = logging.getLogger(__name__)

# How long a web-search failure is remembered before it is retried. Quota and
# billing problems rarely clear within a session, but a short pause keeps the
# app from retrying on every single message.
WEB_PAUSE_SECONDS = 300

WEB_FAILURE_QUOTA = "quota"
WEB_FAILURE_BILLING = "billing"
WEB_FAILURE_UNSUPPORTED = "unsupported"
WEB_FAILURE_UNAVAILABLE = "unavailable"

WEB_FAILURE_MESSAGES = {
    WEB_FAILURE_QUOTA: "the Gemini web-search quota for this API key is used up",
    WEB_FAILURE_BILLING: (
        "web search was rejected for this API key "
        "(billing, permissions, or key restrictions)"
    ),
    WEB_FAILURE_UNSUPPORTED: "this model or API key cannot use Google Search",
    WEB_FAILURE_UNAVAILABLE: "the search request failed temporarily",
}


class AllKeysCoolingDownError(RuntimeError):
    """Raised when every configured key is in its quota cooldown window."""


class GenerationError(RuntimeError):
    """Raised when no configured key could produce an answer."""


@dataclass(frozen=True, slots=True)
class GeneratedAnswer:
    """A model answer plus what happened to the optional web search."""

    text: str
    web_requested: bool = False
    web_used: bool = False
    web_failure: str | None = None
    web_error_code: int | None = None


def load_api_keys() -> list[tuple[str, str]]:
    """Read ``GEMINI_KEY_1..9`` (or ``GEMINI_API_KEY``) from the environment."""

    keys: list[tuple[str, str]] = []
    for number in range(1, 10):
        name = f"GEMINI_KEY_{number}"
        value = os.getenv(name, "").strip()
        if value:
            keys.append((name, value))

    if not keys:
        value = os.getenv("GEMINI_API_KEY", "").strip()
        if value:
            keys.append(("GEMINI_API_KEY", value))

    if not keys:
        raise RuntimeError(
            "Missing Gemini API key. Add GEMINI_API_KEY (or GEMINI_KEY_1..9) "
            "to your environment or Render settings."
        )

    return keys


def _error_code(exc: Exception) -> int | None:
    """Read an HTTP status from an SDK error, which may be an int or a string."""

    for attribute in ("code", "status_code", "status"):
        try:
            return int(getattr(exc, attribute, None))
        except (TypeError, ValueError):
            continue
    return None


def _classify_web_failure(exc: Exception) -> tuple[str, int | None]:
    """Turn a failed grounded request into a category the UI can explain."""

    code = _error_code(exc)
    message = str(exc).lower()

    if code == 429 or "resource_exhausted" in message or "quota" in message:
        return WEB_FAILURE_QUOTA, code
    if code in (401, 403) or "permission" in message or "billing" in message:
        return WEB_FAILURE_BILLING, code
    if code in (400, 404) or "not supported" in message or "unsupported" in message:
        return WEB_FAILURE_UNSUPPORTED, code
    return WEB_FAILURE_UNAVAILABLE, code


def _response_text(response: object) -> str:
    try:
        text = response.text
    except Exception:  # the property can raise when a candidate is missing
        return ""
    return (text or "").strip()


class GeminiClientPool:
    """Thread-safe round-robin pool of Gemini clients."""

    def __init__(
        self,
        api_keys: Sequence[tuple[str, str]],
        *,
        model: str = config.MODEL,
        max_output_tokens: int = config.MAX_OUTPUT_TOKENS,
        request_timeout_ms: int = config.REQUEST_TIMEOUT_MS,
        key_cooldown_seconds: int = config.KEY_COOLDOWN_SECONDS,
    ):
        if not api_keys:
            raise ValueError("At least one Gemini API key is required.")

        self.model = model
        self.max_output_tokens = max_output_tokens
        self.key_cooldown_seconds = key_cooldown_seconds
        self._clients = [
            (
                name,
                genai.Client(
                    api_key=key,
                    http_options=types.HttpOptions(timeout=request_timeout_ms),
                ),
            )
            for name, key in api_keys
        ]
        self._lock = threading.Lock()
        self._current_index = 0
        self._key_blocked_until: dict[str, float] = {}
        self._web_blocked_until = 0.0
        self._web_failure: str | None = None
        self._web_error_code: int | None = None

    @property
    def key_count(self) -> int:
        return len(self._clients)

    # ------------------------------------------------------------------
    # Web search state
    # ------------------------------------------------------------------
    def web_status(self) -> dict[str, object]:
        """Describe whether the last web-search attempt worked and why not."""

        with self._lock:
            paused_for = max(0, int(self._web_blocked_until - time.time()))
            return {
                "available": paused_for == 0,
                "reason": self._web_failure,
                "code": self._web_error_code,
                "retry_in_seconds": paused_for,
            }

    def _pause_web(self, kind: str, code: int | None) -> str:
        with self._lock:
            self._web_blocked_until = time.time() + WEB_PAUSE_SECONDS
            self._web_failure = WEB_FAILURE_MESSAGES.get(kind)
            self._web_error_code = code
            return self._web_failure or WEB_FAILURE_MESSAGES[WEB_FAILURE_UNAVAILABLE]

    def _call(
        self,
        client: genai.Client,
        contents: list[object],
        system_prompt: str,
        use_web: bool,
    ):
        generate_config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=self.max_output_tokens,
            tools=(
                [types.Tool(google_search=types.GoogleSearch())] if use_web else None
            ),
        )
        return client.models.generate_content(
            model=self.model,
            contents=contents,
            config=generate_config,
        )

    def _log_request(self, **details: object) -> None:
        safe_details = {
            key: value
            for key, value in details.items()
            if key not in {"api_key", "client"}
        }
        logger.info("Gemini request: %s", safe_details)

    def generate(
        self,
        contents: list[object],
        system_prompt: str,
        *,
        use_web: bool = False,
        force: bool = False,
    ) -> GeneratedAnswer:
        """Generate an answer, rotating keys and degrading web search gracefully.

        ``force`` clears the web and key cooldowns first. The troubleshooting
        check uses it so a stale cooldown cannot hide the real error.
        """

        if force:
            with self._lock:
                self._web_blocked_until = 0.0
                self._web_failure = None
                self._web_error_code = None
                self._key_blocked_until.clear()

        if not use_web:
            return GeneratedAnswer(text=self._generate_plain(contents, system_prompt))

        with self._lock:
            is_paused = time.time() < self._web_blocked_until
            paused_reason = self._web_failure
            paused_code = self._web_error_code

        if is_paused:
            logger.info("Web search is paused; answering from notes only.")
            return GeneratedAnswer(
                text=self._generate_plain(contents, system_prompt),
                web_requested=True,
                web_failure=paused_reason,
                web_error_code=paused_code,
            )

        last_kind = WEB_FAILURE_UNAVAILABLE
        last_code: int | None = None

        for key_name, client, index in self._available_keys():
            started_at = time.time()
            try:
                response = self._call(
                    client,
                    contents,
                    system_prompt + config.WEB_MODE_PROMPT,
                    True,
                )
                answer = self._finish_response(response, key_name, started_at)
                with self._lock:
                    self._current_index = index
                return GeneratedAnswer(
                    text=answer,
                    web_requested=True,
                    web_used=True,
                )
            except errors.APIError as exc:
                last_kind, last_code = _classify_web_failure(exc)
                logger.warning(
                    "Web search failed (%s, code=%s): %s",
                    last_kind,
                    last_code,
                    exc,
                )
                if last_code == 429:
                    self._block_key(key_name, started_at, exc)
                if last_kind in (WEB_FAILURE_BILLING, WEB_FAILURE_UNSUPPORTED):
                    # Every key would be rejected for the same reason.
                    break
            except Exception as exc:  # network errors, timeouts
                last_kind, last_code = WEB_FAILURE_UNAVAILABLE, None
                logger.warning(
                    "Web search request failed: key=%s %s",
                    key_name,
                    type(exc).__name__,
                )

        reason = self._pause_web(last_kind, last_code)
        logger.warning("Web search unavailable; answering from notes: %s", reason)
        try:
            fallback_text = self._generate_plain(contents, system_prompt)
        except AllKeysCoolingDownError:
            if not force:
                raise
            # The troubleshooting check still needs the web error, even when
            # the notes-only fallback cannot run because every key is cooling.
            fallback_text = ""
        return GeneratedAnswer(
            text=fallback_text,
            web_requested=True,
            web_failure=reason,
            web_error_code=last_code,
        )

    # ------------------------------------------------------------------
    # Key handling
    # ------------------------------------------------------------------
    def _available_keys(self) -> list[tuple[str, genai.Client, int]]:
        """Return keys that are not cooling down, starting at the current one."""

        now = time.time()
        available: list[tuple[str, genai.Client, int]] = []
        with self._lock:
            for offset in range(len(self._clients)):
                index = (self._current_index + offset) % len(self._clients)
                key_name, client = self._clients[index]
                if now >= self._key_blocked_until.get(key_name, 0):
                    available.append((key_name, client, index))
        return available

    def _block_key(self, key_name: str, started_at: float, exc: Exception) -> None:
        with self._lock:
            self._key_blocked_until[key_name] = (
                time.time() + self.key_cooldown_seconds
            )
        self._log_request(
            key_name=key_name,
            status="Failed",
            elapsed=round(time.time() - started_at, 2),
            error=f"API error {_error_code(exc)}: {exc}",
        )
        logger.warning("Key %s paused after quota error.", key_name)

    def _finish_response(
        self, response: object, key_name: str, started_at: float
    ) -> str:
        answer = _response_text(response)
        if not answer:
            raise GenerationError(f"{self.model} returned an empty answer.")

        candidates = getattr(response, "candidates", None) or []
        candidate = candidates[0] if candidates else None
        if "MAX_TOKENS" in str(getattr(candidate, "finish_reason", "")):
            answer += "\n\n*(The answer was cut off. Ask me to continue.)*"

        usage = getattr(response, "usage_metadata", None)
        elapsed = time.time() - started_at
        self._log_request(
            key_name=key_name,
            status="Success",
            elapsed=round(elapsed, 2),
            input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
            output_tokens=getattr(usage, "candidates_token_count", 0) or 0,
        )
        return answer

    def _generate_plain(self, contents: list[object], system_prompt: str) -> str:
        """Answer without the search tool, rotating keys on quota errors."""

        last_error: Exception | None = None
        keys_tried = 0

        for key_name, client, index in self._available_keys():
            keys_tried += 1
            started_at = time.time()
            try:
                response = self._call(client, contents, system_prompt, False)
                answer = self._finish_response(response, key_name, started_at)
                with self._lock:
                    self._current_index = index
                return answer
            except errors.APIError as exc:
                last_error = exc
                code = _error_code(exc)
                if code == 429:
                    self._block_key(key_name, started_at, exc)
                else:
                    self._log_request(
                        key_name=key_name,
                        status="Failed",
                        elapsed=round(time.time() - started_at, 2),
                        error=f"API error {code}: {exc}",
                    )
                    logger.warning(
                        "Gemini API error: key=%s code=%s", key_name, code
                    )
                if code in (400, 404):
                    break  # a bad request or missing model affects every key
            except Exception as exc:  # network errors, timeouts, empty responses
                last_error = exc
                self._log_request(
                    key_name=key_name,
                    status="Failed",
                    elapsed=round(time.time() - started_at, 2),
                    error=f"{type(exc).__name__}: {exc}",
                )
                logger.warning(
                    "Request failed: key=%s %s", key_name, type(exc).__name__
                )

        if keys_tried == 0:
            raise AllKeysCoolingDownError(
                "All API keys are cooling down after quota errors."
            )

        raise GenerationError("Gemini could not generate an answer.") from last_error
