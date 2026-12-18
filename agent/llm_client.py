"""Thin wrapper around the Google Gemini API (google-genai SDK) with clear error types."""
from __future__ import annotations

import json
import re
import time

from config import get_settings
from utils.logger import get_logger

logger = get_logger("llm_client")


class LLMError(Exception):
    """Any problem talking to the model."""


class LLMUnavailableError(LLMError):
    """No API key, missing SDK, or invalid key - Gemini cannot be used at all."""


class LLMQuotaError(LLMError):
    """Rate limit / quota exhausted."""


def _classify(exc: Exception) -> tuple[LLMError, bool]:
    """Map an SDK exception to our error types. Returns (error, retriable)."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    msg = str(exc)
    low = msg.lower()
    if code == 429 or "resource_exhausted" in low or "quota" in low:
        return LLMQuotaError("Gemini quota or rate limit reached. Please wait a bit or check your plan."), False
    if code in (401, 403) or "api key" in low or "permission_denied" in low:
        return LLMUnavailableError("Gemini rejected the API key. Check GEMINI_API_KEY in your .env file."), False
    if code == 404 or "not found" in low:
        return LLMError("The Gemini model was not found. Set a valid GEMINI_MODEL in your .env file."), False
    if code in (500, 502, 503, 504):
        return LLMError("Gemini is temporarily unavailable (server error)."), True
    return LLMError(f"Gemini request failed: {msg[:200]}"), False


def parse_json_text(text: str) -> dict:
    """Parse JSON from a model reply, tolerating markdown fences and surrounding text."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise LLMError("The model did not return valid JSON.") from None
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError:
            raise LLMError("The model did not return valid JSON.") from None
    if not isinstance(value, dict):
        raise LLMError("The model returned JSON that is not an object.")
    return value


class GeminiClient:
    """Create once; call generate_text() / generate_json(). The API key never leaves the backend."""

    MAX_ATTEMPTS = 2

    def __init__(self, api_key: str | None = None, model: str | None = None):
        settings = get_settings()
        self.api_key = (api_key if api_key is not None else settings.gemini_api_key).strip()
        self.model = (model or settings.gemini_model).strip()
        self._client = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _get_client(self):
        if not self.is_configured:
            raise LLMUnavailableError("No Gemini API key found. Add GEMINI_API_KEY to your .env file.")
        if self._client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise LLMUnavailableError("The 'google-genai' package is not installed.") from exc
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _call(self, prompt: str, system: str | None, json_mode: bool) -> str:
        client = self._get_client()
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json" if json_mode else None,
        )
        last: LLMError | None = None
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                response = client.models.generate_content(model=self.model, contents=prompt, config=config)
                text = (response.text or "").strip()
                if not text:
                    raise LLMError("Gemini returned an empty response.")
                return text
            except LLMError:
                raise
            except Exception as exc:  # SDK errors vary by version, so classify by code/message
                error, retriable = _classify(exc)
                logger.warning("Gemini call failed (attempt %d): %s", attempt, exc)
                last = error
                if not retriable:
                    raise error from exc
                time.sleep(1.5 * attempt)
        raise last or LLMError("Gemini request failed.")

    def generate_text(self, prompt: str, system: str | None = None) -> str:
        return self._call(prompt, system, json_mode=False)

    def generate_json(self, prompt: str, system: str | None = None) -> dict:
        return parse_json_text(self._call(prompt, system, json_mode=True))
