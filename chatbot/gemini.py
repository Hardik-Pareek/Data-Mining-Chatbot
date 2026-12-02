"""Gemini client management with key rotation, cooldowns, and web fallback."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Sequence

from google import genai
from google.genai import errors, types

from . import config

logger = logging.getLogger(__name__)


class AllKeysCoolingDownError(RuntimeError):
    """Raised when every configured key is in its quota cooldown window."""


class GenerationError(RuntimeError):
    """Raised when no configured key could produce an answer."""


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
    try:
        return int(getattr(exc, "code", None))
    except (TypeError, ValueError):
        return None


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
        web_cooldown_seconds: int = config.WEB_COOLDOWN_SECONDS,
    ):
        if not api_keys:
            raise ValueError("At least one Gemini API key is required.")

        self.model = model
        self.max_output_tokens = max_output_tokens
        self.key_cooldown_seconds = key_cooldown_seconds
        self.web_cooldown_seconds = web_cooldown_seconds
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

    @property
    def key_count(self) -> int:
        return len(self._clients)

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
    ) -> str:
        """Generate an answer, rotating keys and falling back when web fails."""

        with self._lock:
            if use_web and time.time() < self._web_blocked_until:
                use_web = False

        last_error: Exception | None = None
        keys_tried = 0
        total_keys = len(self._clients)

        for offset in range(total_keys):
            with self._lock:
                index = (self._current_index + offset) % total_keys
                key_name, client = self._clients[index]
                if time.time() < self._key_blocked_until.get(key_name, 0):
                    continue
            keys_tried += 1
            started_at = time.time()
            key_use_web = use_web

            try:
                try:
                    response = self._call(
                        client,
                        contents,
                        system_prompt
                        + (config.WEB_MODE_PROMPT if key_use_web else ""),
                        key_use_web,
                    )
                except errors.APIError as exc:
                    if key_use_web and _error_code(exc) != 400:
                        with self._lock:
                            self._web_blocked_until = (
                                time.time() + self.web_cooldown_seconds
                            )
                        logger.warning("Web search failed; pausing it: %s", exc)
                        key_use_web = False
                        response = self._call(
                            client,
                            contents,
                            system_prompt + config.WEB_UNAVAILABLE_PROMPT,
                            False,
                        )
                    else:
                        raise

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
                with self._lock:
                    self._current_index = index
                logger.info("Gemini success: key=%s time=%.2fs", key_name, elapsed)
                return answer

            except errors.APIError as exc:
                last_error = exc
                code = _error_code(exc)
                if code == 429:
                    with self._lock:
                        self._key_blocked_until[key_name] = (
                            time.time() + self.key_cooldown_seconds
                        )
                self._log_request(
                    key_name=key_name,
                    status="Failed",
                    elapsed=round(time.time() - started_at, 2),
                    error=f"API error {code}: {exc}",
                )
                logger.warning("Gemini API error: key=%s code=%s", key_name, code)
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
