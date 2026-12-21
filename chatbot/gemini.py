"""Gemini client pool with key rotation, quota cooldowns, and web fallback."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections.abc import Callable, Generator, Iterator, Sequence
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
        "web search was rejected for this API key (billing, permissions, or key restrictions)"
    ),
    WEB_FAILURE_UNSUPPORTED: "this model or API key cannot use Google Search",
    WEB_FAILURE_UNAVAILABLE: "the search request failed temporarily",
}

# Gemini distinguishes per-minute rate limits from per-day quotas only in the
# error text, so use the message to decide how long a key should stay parked.
_DAILY_QUOTA_MARKERS = (
    "per day",
    "per-day",
    "perday",
    "daily",
    "rpd",
    "requests per day",
)
_RETRY_DELAY_PATTERN = re.compile(r'"?retrydelay"?\s*[:=]\s*"?(\d+(?:\.\d+)?)s', re.IGNORECASE)


def _looks_like_daily_quota(exc: Exception) -> bool:
    detail = _safe_detail(exc).lower()
    return any(marker in detail for marker in _DAILY_QUOTA_MARKERS)


def _retry_delay_seconds(exc: Exception) -> int:
    match = _RETRY_DELAY_PATTERN.search(str(exc))
    if not match:
        return 0
    try:
        return max(1, int(float(match.group(1))))
    except ValueError:
        return 0


class AllKeysCoolingDownError(RuntimeError):
    """Raised when every configured key is in its quota cooldown window."""


class GenerationError(RuntimeError):
    """Raised when no configured key could produce an answer."""


class LocationNotSupportedError(GenerationError):
    """Raised when Google rejects a request because of the server's region."""


@dataclass(frozen=True, slots=True)
class GeneratedAnswer:
    """A model answer plus what happened to the optional web search."""

    text: str
    web_requested: bool = False
    web_used: bool = False
    web_failure: str | None = None
    web_error_code: int | None = None
    web_provider: str | None = None


@dataclass(frozen=True, slots=True)
class StreamStart:
    """Web metadata known before the first streamed answer text arrives."""

    web_requested: bool = False
    web_used: bool = False
    web_failure: str | None = None
    web_error_code: int | None = None
    web_provider: str | None = None


@dataclass(frozen=True, slots=True)
class StreamDelta:
    """Incremental answer text from one Gemini response chunk."""

    text: str


@dataclass(frozen=True, slots=True)
class StreamEnd:
    """Final answer metadata after the stream finishes."""

    answer: GeneratedAnswer


StreamEvent = StreamStart | StreamDelta | StreamEnd


@dataclass(frozen=True, slots=True)
class GenerationDiagnostic:
    """Sanitized details from one model request.

    The troubleshooting screen uses this instead of exposing a stack trace, so
    the user can see whether the problem is quota, request validation, an empty
    response, or the network without leaking an API key.
    """

    ok: bool
    model: str
    elapsed_seconds: float
    text: str = ""
    key_name: str | None = None
    error_code: int | None = None
    error_status: str | None = None
    error_message: str | None = None
    finish_reason: str | None = None
    block_reason: str | None = None
    thought_tokens: int = 0
    answer_tokens: int = 0
    hint: str | None = None


LOCATION_HINT = (
    "Google is blocking this server's datacenter location. Move the backend to a "
    "supported region (for example Render Oregon / US West). Changing the API key "
    "will not fix this."
)


def _is_location_error(exc: Exception) -> bool:
    return "location is not supported" in _safe_detail(exc).lower()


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


def _chunk_text(response: object) -> str:
    """Return one streamed chunk's text without trimming its spacing."""

    try:
        text = response.text
    except Exception:  # thought-only or blocked chunks may have no text
        return ""
    return text or ""


def _finish_reason(response: object) -> str:
    candidates = getattr(response, "candidates", None) or []
    candidate = candidates[0] if candidates else None
    return str(getattr(candidate, "finish_reason", "") or "")


def _block_reason(response: object) -> str:
    feedback = getattr(response, "prompt_feedback", None)
    return str(getattr(feedback, "block_reason", "") or "")


def _token_count(response: object, attribute: str) -> int:
    usage = getattr(response, "usage_metadata", None)
    try:
        return int(getattr(usage, attribute, 0) or 0)
    except (TypeError, ValueError):
        return 0


def _safe_detail(exc: Exception, limit: int = 300) -> str:
    """Return a short, single-line error description safe for the UI."""

    message = getattr(exc, "message", None) or str(exc)
    message = " ".join(str(message).split())
    return message[:limit]


class _GroundedUnavailableError(RuntimeError):
    """Internal signal to fall back from Gemini grounding to plain generation."""

    def __init__(self, kind: str, code: int | None) -> None:
        super().__init__(kind)
        self.kind = kind
        self.code = code


class _StreamMetadata:
    """Accumulate the finish reason and token usage reported by stream chunks."""

    def __init__(self) -> None:
        self.finish_reason = ""
        self.block_reason = ""
        self.thought_tokens = 0
        self.answer_tokens = 0
        self.usage_response: object | None = None

    def update(self, chunk: object) -> None:
        finish_reason = _finish_reason(chunk)
        if finish_reason:
            self.finish_reason = finish_reason
        block_reason = _block_reason(chunk)
        if block_reason:
            self.block_reason = block_reason

        usage = getattr(chunk, "usage_metadata", None)
        if usage is not None:
            self.usage_response = chunk
            self.thought_tokens = max(
                self.thought_tokens, _token_count(chunk, "thoughts_token_count")
            )
            self.answer_tokens = max(
                self.answer_tokens, _token_count(chunk, "candidates_token_count")
            )


class GeminiClientPool:
    """Thread-safe round-robin pool with per-key cooldowns and a circuit breaker."""

    def __init__(
        self,
        api_keys: Sequence[tuple[str, str]],
        *,
        model: str = config.MODEL,
        max_output_tokens: int = config.MAX_OUTPUT_TOKENS,
        thinking_level: str | None = config.THINKING_LEVEL,
        request_timeout_ms: int = config.REQUEST_TIMEOUT_MS,
        key_cooldown_seconds: int = config.KEY_COOLDOWN_SECONDS,
        max_keys_per_request: int = config.MAX_KEYS_PER_REQUEST,
        request_deadline_ms: int = config.REQUEST_DEADLINE_MS,
        daily_cooldown_seconds: int = config.DAILY_COOLDOWN_SECONDS,
    ):
        if not api_keys:
            raise ValueError("At least one Gemini API key is required.")

        self.model = model
        self.max_output_tokens = max_output_tokens
        self.thinking_level = thinking_level
        self.key_cooldown_seconds = key_cooldown_seconds
        self.max_keys_per_request = max(1, max_keys_per_request)
        self.request_deadline_ms = max(1, request_deadline_ms)
        self.daily_cooldown_seconds = max(60, daily_cooldown_seconds)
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
        # When every key is out of quota, stop hammering the API for a while.
        self._circuit_blocked_until = 0.0
        self._circuit_reason: str | None = None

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

    def circuit_status(self) -> dict[str, object]:
        """Describe the pool-wide quota pause, if one is active."""

        with self._lock:
            retry_in = max(0, int(self._circuit_blocked_until - time.time()))
            return {
                "open": retry_in > 0,
                "reason": self._circuit_reason,
                "retry_in_seconds": retry_in,
            }

    def _open_circuit(self, seconds: int) -> None:
        with self._lock:
            self._circuit_blocked_until = max(self._circuit_blocked_until, time.time() + seconds)
            self._circuit_reason = (
                "Every available Gemini key hit its quota; AI answers are "
                f"paused for about {max(1, seconds // 60)} minute(s)."
            )
        logger.warning("Gemini circuit opened for %ss.", seconds)

    def _close_circuit(self) -> None:
        with self._lock:
            self._circuit_blocked_until = 0.0
            self._circuit_reason = None

    def _pause_web(self, kind: str, code: int | None) -> str:
        with self._lock:
            self._web_blocked_until = time.time() + WEB_PAUSE_SECONDS
            self._web_failure = WEB_FAILURE_MESSAGES.get(kind)
            self._web_error_code = code
            return self._web_failure or WEB_FAILURE_MESSAGES[WEB_FAILURE_UNAVAILABLE]

    def _build_config(
        self, system_prompt: str, use_web: bool
    ) -> types.GenerateContentConfig:
        thinking_config = (
            types.ThinkingConfig(thinking_level=self.thinking_level)
            if self.thinking_level
            else None
        )
        return types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=self.max_output_tokens,
            thinking_config=thinking_config,
            tools=([types.Tool(google_search=types.GoogleSearch())] if use_web else None),
        )

    def _call(
        self,
        client: genai.Client,
        contents: list[object],
        system_prompt: str,
        use_web: bool,
    ):
        return client.models.generate_content(
            model=self.model,
            contents=contents,
            config=self._build_config(system_prompt, use_web),
        )

    def _call_stream(
        self,
        client: genai.Client,
        contents: list[object],
        system_prompt: str,
        use_web: bool,
    ) -> Iterator[object]:
        return client.models.generate_content_stream(
            model=self.model,
            contents=contents,
            config=self._build_config(system_prompt, use_web),
        )

    def _log_request(self, **details: object) -> None:
        safe_details = {
            key: value for key, value in details.items() if key not in {"api_key", "client"}
        }
        logger.info("Gemini request: %s", safe_details)

    def generate(
        self,
        contents: list[object],
        system_prompt: str,
        *,
        use_web: bool = False,
    ) -> GeneratedAnswer:
        """Generate an answer, rotating a bounded number of keys.

        A request may try at most ``MAX_KEYS_PER_REQUEST`` keys and must finish
        within ``REQUEST_DEADLINE_MS``. When every attempted key is out of
        quota the circuit breaker parks the whole pool, so a public chat cannot
        keep hammering the API during a quota outage.
        """

        deadline = time.monotonic() + self.request_deadline_ms / 1000

        with self._lock:
            circuit_remaining = max(0, int(self._circuit_blocked_until - time.time()))
            circuit_reason = self._circuit_reason
        if circuit_remaining > 0:
            raise AllKeysCoolingDownError(circuit_reason or "All API keys are cooling down.")

        if not use_web:
            return GeneratedAnswer(
                text=self._generate_plain(contents, system_prompt, deadline=deadline)
            )

        with self._lock:
            is_paused = time.time() < self._web_blocked_until
            paused_reason = self._web_failure
            paused_code = self._web_error_code

        if is_paused:
            logger.info("Web search is paused; answering from notes only.")
            return GeneratedAnswer(
                text=self._generate_plain(contents, system_prompt, deadline=deadline),
                web_requested=True,
                web_failure=paused_reason,
                web_error_code=paused_code,
            )

        last_kind = WEB_FAILURE_UNAVAILABLE
        last_code: int | None = None

        for key_name, client, index in self._available_keys(limit=self.max_keys_per_request):
            if time.monotonic() >= deadline:
                last_kind, last_code = WEB_FAILURE_UNAVAILABLE, None
                break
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
                    self._current_index = (index + 1) % len(self._clients)
                self._close_circuit()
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
                # A grounded request can exhaust only the Google Search quota,
                # so do not cool the key down for plain answers: the fallback
                # below retries without the tool and reports its own error.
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
        if time.monotonic() >= deadline:
            raise GenerationError("Request deadline exceeded during the web search.")
        fallback_text = self._generate_plain(contents, system_prompt, deadline=deadline)
        return GeneratedAnswer(
            text=fallback_text,
            web_requested=True,
            web_failure=reason,
            web_error_code=last_code,
        )

    # ------------------------------------------------------------------
    # Streaming generation
    # ------------------------------------------------------------------
    def generate_stream(
        self,
        contents: list[object],
        system_prompt: str,
        *,
        use_web: bool = False,
    ) -> Generator[StreamEvent, None, GeneratedAnswer]:
        """Stream an answer while preserving key rotation and web fallback.

        Yields ``StreamStart`` before the first text delta, then one
        ``StreamDelta`` per model chunk, and finally ``StreamEnd`` with the full
        answer metadata. The full answer is also returned from the generator.
        """

        deadline = time.monotonic() + self.request_deadline_ms / 1000

        with self._lock:
            circuit_remaining = max(0, int(self._circuit_blocked_until - time.time()))
            circuit_reason = self._circuit_reason
        if circuit_remaining > 0:
            raise AllKeysCoolingDownError(circuit_reason or "All API keys are cooling down.")

        if not use_web:
            answer = yield from self._emit_stream(
                self._stream_plain_answer(contents, system_prompt, deadline),
                StreamStart(),
                lambda text: GeneratedAnswer(text=text),
            )
            return answer

        with self._lock:
            is_paused = time.time() < self._web_blocked_until
            paused_reason = self._web_failure
            paused_code = self._web_error_code

        if is_paused:
            logger.info("Web search is paused; streaming notes-only answer.")
            answer = yield from self._emit_stream(
                self._stream_plain_answer(contents, system_prompt, deadline),
                StreamStart(
                    web_requested=True,
                    web_failure=paused_reason,
                    web_error_code=paused_code,
                ),
                lambda text: GeneratedAnswer(
                    text=text,
                    web_requested=True,
                    web_failure=paused_reason,
                    web_error_code=paused_code,
                ),
            )
            return answer

        try:
            answer = yield from self._emit_stream(
                self._stream_grounded_answer(contents, system_prompt, deadline),
                StreamStart(web_requested=True, web_used=True),
                lambda text: GeneratedAnswer(
                    text=text,
                    web_requested=True,
                    web_used=True,
                ),
            )
            return answer
        except _GroundedUnavailableError as exc:
            reason = self._pause_web(exc.kind, exc.code)
            failure_code = exc.code
            logger.warning("Web search unavailable; streaming notes-only answer: %s", reason)
            if time.monotonic() >= deadline:
                raise GenerationError("Request deadline exceeded during the web search.") from exc
            answer = yield from self._emit_stream(
                self._stream_plain_answer(contents, system_prompt, deadline),
                StreamStart(
                    web_requested=True,
                    web_failure=reason,
                    web_error_code=failure_code,
                ),
                lambda text: GeneratedAnswer(
                    text=text,
                    web_requested=True,
                    web_failure=reason,
                    web_error_code=failure_code,
                ),
            )
            return answer

    def _emit_stream(
        self,
        deltas: Iterator[str],
        start: StreamStart,
        build_answer: Callable[[str], GeneratedAnswer],
    ) -> Generator[StreamEvent, None, GeneratedAnswer]:
        """Wrap raw text deltas in start/delta/end events."""

        started = False
        while True:
            try:
                delta = next(deltas)
            except StopIteration as stop:
                full_text = stop.value
                break
            if not started:
                yield start
                started = True
            yield StreamDelta(delta)
        if not started:
            raise GenerationError("Gemini returned no answer text.")
        answer = build_answer(full_text)
        yield StreamEnd(answer)
        return answer

    def _complete_stream(
        self,
        raw_answer: str,
        metadata: _StreamMetadata,
        key_name: str,
        started_at: float,
    ) -> str:
        """Validate and log a completed stream, returning its final text."""

        answer = raw_answer.strip()
        if not answer:
            reason = metadata.finish_reason or metadata.block_reason or "no text returned"
            detail = f"{self.model} returned no answer text ({reason})."
            if metadata.thought_tokens:
                detail += f" Thinking used {metadata.thought_tokens} tokens."
            if metadata.block_reason:
                detail += f" Prompt block reason: {metadata.block_reason}."
            raise GenerationError(detail)

        if "MAX_TOKENS" in metadata.finish_reason:
            answer += "\n\n*(The answer was cut off. Ask me to continue.)*"

        self._log_request(
            key_name=key_name,
            status="Success",
            elapsed=round(time.time() - started_at, 2),
            finish_reason=metadata.finish_reason or "STOP",
            input_tokens=getattr(metadata.usage_response, "prompt_token_count", 0) or 0,
            output_tokens=metadata.answer_tokens,
            thought_tokens=metadata.thought_tokens,
        )
        return answer

    def _stream_plain_answer(
        self,
        contents: list[object],
        system_prompt: str,
        deadline: float,
    ) -> Generator[str, None, str]:
        """Stream without the search tool, rotating keys on pre-text errors."""

        last_error: Exception | None = None
        last_code: int | None = None
        keys_tried = 0
        quota_failures = 0
        other_failure = False
        deadline_hit = False

        for key_name, client, index in self._available_keys(limit=self.max_keys_per_request):
            if time.monotonic() >= deadline:
                last_error = TimeoutError("request deadline exceeded")
                other_failure = True
                deadline_hit = True
                break

            keys_tried += 1
            started_at = time.time()
            metadata = _StreamMetadata()
            parts: list[str] = []
            yielded = False
            try:
                for chunk in self._call_stream(client, contents, system_prompt, False):
                    metadata.update(chunk)
                    delta = _chunk_text(chunk)
                    if not delta:
                        continue
                    yielded = True
                    parts.append(delta)
                    yield delta

                raw_answer = "".join(parts)
                answer = self._complete_stream(raw_answer, metadata, key_name, started_at)
                suffix = (
                    answer[len(raw_answer.strip()) :]
                    if answer.startswith(raw_answer.strip())
                    else ""
                )
                if suffix:
                    yield suffix

                with self._lock:
                    self._current_index = (index + 1) % len(self._clients)
                self._close_circuit()
                return answer
            except errors.APIError as exc:
                if yielded:
                    code = _error_code(exc)
                    self._log_request(
                        key_name=key_name,
                        status="Failed",
                        elapsed=round(time.time() - started_at, 2),
                        error=f"API error {code}: {_safe_detail(exc)}",
                    )
                    logger.warning(
                        "Gemini stream interrupted after partial answer: key=%s code=%s detail=%s",
                        key_name,
                        code,
                        _safe_detail(exc),
                    )
                    raise GenerationError(
                        f"Gemini stream interrupted: {_safe_detail(exc)}"
                    ) from exc

                last_error = exc
                code = _error_code(exc)
                last_code = code
                if code == 429:
                    quota_failures += 1
                    self._block_key(key_name, started_at, exc)
                else:
                    other_failure = True
                    self._log_request(
                        key_name=key_name,
                        status="Failed",
                        elapsed=round(time.time() - started_at, 2),
                        error=f"API error {code}: {_safe_detail(exc)}",
                    )
                    logger.warning(
                        "Gemini API error: key=%s code=%s detail=%s",
                        key_name,
                        code,
                        _safe_detail(exc),
                    )
                if code in (400, 404):
                    break
            except Exception as exc:
                if yielded:
                    if isinstance(exc, GenerationError):
                        raise
                    logger.warning(
                        "Gemini stream interrupted after partial answer: key=%s type=%s detail=%s",
                        key_name,
                        type(exc).__name__,
                        _safe_detail(exc),
                    )
                    raise GenerationError(
                        f"{type(exc).__name__}: {_safe_detail(exc)}"
                    ) from exc

                last_error = exc
                other_failure = True
                self._log_request(
                    key_name=key_name,
                    status="Failed",
                    elapsed=round(time.time() - started_at, 2),
                    error=f"{type(exc).__name__}: {_safe_detail(exc)}",
                )
                logger.warning(
                    "Stream request failed: key=%s type=%s detail=%s",
                    key_name,
                    type(exc).__name__,
                    _safe_detail(exc),
                )

        self._raise_plain_failure(
            keys_tried=keys_tried,
            quota_failures=quota_failures,
            other_failure=other_failure,
            deadline_hit=deadline_hit,
            last_error=last_error,
            last_code=last_code,
        )

    def _stream_grounded_answer(
        self,
        contents: list[object],
        system_prompt: str,
        deadline: float,
    ) -> Generator[str, None, str]:
        """Stream with Google Search grounding, or signal a plain fallback."""

        last_kind = WEB_FAILURE_UNAVAILABLE
        last_code: int | None = None

        for key_name, client, index in self._available_keys(limit=self.max_keys_per_request):
            if time.monotonic() >= deadline:
                last_kind, last_code = WEB_FAILURE_UNAVAILABLE, None
                break

            started_at = time.time()
            metadata = _StreamMetadata()
            parts: list[str] = []
            yielded = False
            try:
                for chunk in self._call_stream(
                    client,
                    contents,
                    system_prompt + config.WEB_MODE_PROMPT,
                    True,
                ):
                    metadata.update(chunk)
                    delta = _chunk_text(chunk)
                    if not delta:
                        continue
                    yielded = True
                    parts.append(delta)
                    yield delta

                raw_answer = "".join(parts)
                answer = self._complete_stream(raw_answer, metadata, key_name, started_at)
                suffix = (
                    answer[len(raw_answer.strip()) :]
                    if answer.startswith(raw_answer.strip())
                    else ""
                )
                if suffix:
                    yield suffix

                with self._lock:
                    self._current_index = (index + 1) % len(self._clients)
                self._close_circuit()
                return answer
            except errors.APIError as exc:
                last_kind, last_code = _classify_web_failure(exc)
                logger.warning(
                    "Web search failed (%s, code=%s): %s",
                    last_kind,
                    last_code,
                    exc,
                )
                if yielded:
                    raise GenerationError(
                        f"Gemini grounded stream interrupted: {_safe_detail(exc)}"
                    ) from exc
                # Grounding failures can consume only the search quota, so keep
                # the key available for the plain fallback.
                if last_kind in (WEB_FAILURE_BILLING, WEB_FAILURE_UNSUPPORTED):
                    break
            except Exception as exc:
                if yielded:
                    if isinstance(exc, GenerationError):
                        raise
                    raise GenerationError(
                        f"{type(exc).__name__}: {_safe_detail(exc)}"
                    ) from exc
                last_kind, last_code = WEB_FAILURE_UNAVAILABLE, None
                logger.warning(
                    "Web search stream request failed: key=%s type=%s detail=%s",
                    key_name,
                    type(exc).__name__,
                    _safe_detail(exc),
                )

        raise _GroundedUnavailableError(last_kind, last_code)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def diagnose_plain(
        self,
        contents: list[object],
        system_prompt: str,
    ) -> GenerationDiagnostic:
        """Send one tiny ungrounded request and return sanitized details.

        This is intentionally separate from ``_generate_plain``: it never
        rotates keys, never clears a cooldown, and reports the exact HTTP
        status, finish reason, and token usage so the troubleshooting UI can
        explain what is actually failing.
        """

        available = self._available_keys(limit=1)
        if not available:
            return GenerationDiagnostic(
                ok=False,
                model=self.model,
                elapsed_seconds=0.0,
                error_message=(
                    "No API key is available right now; all keys are cooling "
                    "down after quota errors."
                ),
            )

        key_name, client, _index = available[0]
        started_at = time.time()
        try:
            response = self._call(client, contents, system_prompt, False)
        except errors.APIError as exc:
            code = _error_code(exc)
            return GenerationDiagnostic(
                ok=False,
                model=self.model,
                elapsed_seconds=round(time.time() - started_at, 2),
                key_name=key_name,
                error_code=code,
                error_status=str(getattr(exc, "status", "") or "") or None,
                error_message=_safe_detail(exc),
                hint=LOCATION_HINT if _is_location_error(exc) else None,
            )
        except Exception as exc:
            return GenerationDiagnostic(
                ok=False,
                model=self.model,
                elapsed_seconds=round(time.time() - started_at, 2),
                key_name=key_name,
                error_message=f"{type(exc).__name__}: {_safe_detail(exc)}",
            )

        answer = _response_text(response)
        return GenerationDiagnostic(
            ok=bool(answer),
            model=self.model,
            elapsed_seconds=round(time.time() - started_at, 2),
            text=answer[:200],
            key_name=key_name,
            error_message=None if answer else "The model returned no text.",
            finish_reason=_finish_reason(response) or None,
            block_reason=_block_reason(response) or None,
            thought_tokens=_token_count(response, "thoughts_token_count"),
            answer_tokens=_token_count(response, "candidates_token_count"),
        )

    # ------------------------------------------------------------------
    # Key handling
    # ------------------------------------------------------------------
    def _available_keys(self, limit: int | None = None) -> list[tuple[str, genai.Client, int]]:
        """Return keys that are not cooling down, starting at the current one."""

        now = time.time()
        available: list[tuple[str, genai.Client, int]] = []
        with self._lock:
            for offset in range(len(self._clients)):
                index = (self._current_index + offset) % len(self._clients)
                key_name, client = self._clients[index]
                if now >= self._key_blocked_until.get(key_name, 0):
                    available.append((key_name, client, index))
        if limit is not None:
            return available[:limit]
        return available

    def _block_key(self, key_name: str, started_at: float, exc: Exception) -> None:
        seconds = self.key_cooldown_seconds
        if _looks_like_daily_quota(exc):
            seconds = self.daily_cooldown_seconds
        else:
            seconds = max(seconds, _retry_delay_seconds(exc))
        with self._lock:
            self._key_blocked_until[key_name] = time.time() + seconds
        self._log_request(
            key_name=key_name,
            status="Failed",
            elapsed=round(time.time() - started_at, 2),
            error=f"API error {_error_code(exc)}: {exc}",
        )
        logger.warning("Key %s paused for %ss after quota error.", key_name, seconds)

    def _finish_response(self, response: object, key_name: str, started_at: float) -> str:
        answer = _response_text(response)
        finish_reason = _finish_reason(response)
        block_reason = _block_reason(response)
        thought_tokens = _token_count(response, "thoughts_token_count")
        answer_tokens = _token_count(response, "candidates_token_count")

        if not answer:
            reason = finish_reason or block_reason or "no text returned"
            detail = f"{self.model} returned no answer text ({reason})."
            if thought_tokens:
                detail += f" Thinking used {thought_tokens} tokens."
            if block_reason:
                detail += f" Prompt block reason: {block_reason}."
            raise GenerationError(detail)

        if "MAX_TOKENS" in finish_reason:
            answer += "\n\n*(The answer was cut off. Ask me to continue.)*"

        usage = getattr(response, "usage_metadata", None)
        elapsed = time.time() - started_at
        self._log_request(
            key_name=key_name,
            status="Success",
            elapsed=round(elapsed, 2),
            finish_reason=finish_reason or "STOP",
            input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
            output_tokens=answer_tokens,
            thought_tokens=thought_tokens,
        )
        return answer

    def _generate_plain(
        self,
        contents: list[object],
        system_prompt: str,
        *,
        deadline: float | None = None,
    ) -> str:
        """Answer without the search tool, rotating a bounded number of keys."""

        last_error: Exception | None = None
        last_code: int | None = None
        keys_tried = 0
        quota_failures = 0
        other_failure = False
        deadline_hit = False

        for key_name, client, index in self._available_keys(limit=self.max_keys_per_request):
            if deadline is not None and time.monotonic() >= deadline:
                last_error = TimeoutError("request deadline exceeded")
                other_failure = True
                deadline_hit = True
                break

            keys_tried += 1
            started_at = time.time()
            try:
                response = self._call(client, contents, system_prompt, False)
                answer = self._finish_response(response, key_name, started_at)
                with self._lock:
                    self._current_index = (index + 1) % len(self._clients)
                self._close_circuit()
                return answer
            except errors.APIError as exc:
                last_error = exc
                code = _error_code(exc)
                last_code = code
                if code == 429:
                    quota_failures += 1
                    self._block_key(key_name, started_at, exc)
                else:
                    other_failure = True
                    self._log_request(
                        key_name=key_name,
                        status="Failed",
                        elapsed=round(time.time() - started_at, 2),
                        error=f"API error {code}: {_safe_detail(exc)}",
                    )
                    logger.warning(
                        "Gemini API error: key=%s code=%s detail=%s",
                        key_name,
                        code,
                        _safe_detail(exc),
                    )
                if code in (400, 404):
                    break  # a bad request or missing model affects every key
            except Exception as exc:  # network errors, timeouts, empty responses
                last_error = exc
                other_failure = True
                self._log_request(
                    key_name=key_name,
                    status="Failed",
                    elapsed=round(time.time() - started_at, 2),
                    error=f"{type(exc).__name__}: {_safe_detail(exc)}",
                )
                logger.warning(
                    "Request failed: key=%s type=%s detail=%s",
                    key_name,
                    type(exc).__name__,
                    _safe_detail(exc),
                )

        self._raise_plain_failure(
            keys_tried=keys_tried,
            quota_failures=quota_failures,
            other_failure=other_failure,
            deadline_hit=deadline_hit,
            last_error=last_error,
            last_code=last_code,
        )

    def _raise_plain_failure(
        self,
        *,
        keys_tried: int,
        quota_failures: int,
        other_failure: bool,
        deadline_hit: bool,
        last_error: Exception | None,
        last_code: int | None,
    ) -> None:
        """Raise the same actionable error for plain sync and streamed calls."""

        if keys_tried == 0:
            if deadline_hit:
                raise GenerationError("Request deadline exceeded.")
            raise AllKeysCoolingDownError("All API keys are cooling down after quota errors.")

        if quota_failures == keys_tried and not other_failure:
            seconds = self.key_cooldown_seconds
            if isinstance(last_error, errors.APIError) and _looks_like_daily_quota(last_error):
                seconds = self.daily_cooldown_seconds
            self._open_circuit(seconds)
            raise AllKeysCoolingDownError(
                "Every available API key hit the Gemini quota or rate limit."
            )

        if isinstance(last_error, errors.APIError) and _is_location_error(last_error):
            raise LocationNotSupportedError(LOCATION_HINT) from last_error

        if isinstance(last_error, errors.APIError):
            status = getattr(last_error, "status", None) or ""
            label = f"HTTP {last_code}" if last_code else "API error"
            detail = f"Gemini {label}"
            if status:
                detail += f" {status}"
            message = _safe_detail(last_error)
            if message:
                detail += f": {message}"
            raise GenerationError(detail) from last_error

        if last_error is not None:
            raise GenerationError(
                f"{type(last_error).__name__}: {_safe_detail(last_error)}"
            ) from last_error

        raise GenerationError("Gemini could not generate an answer.")
