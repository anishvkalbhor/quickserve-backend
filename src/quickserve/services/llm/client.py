"""Thin async HTTP client for the OpenRouter chat-completions API.

Free OpenRouter models come and go (the models the legacy project hard-coded
are gone), so the client takes an ordered list: ``LLM_MODEL`` first, then
``LLM_FALLBACK_MODELS``. If the active model answers 404 / 5xx or stays
rate-limited, the next one is tried and then kept ("sticky") until it fails.
"""

import asyncio
import json
import logging
from datetime import datetime
from typing import Any, Awaitable, Callable, Dict, List, Optional

import aiohttp

from quickserve.core.config import Settings
from quickserve.services.llm.parsing import extract_message_content, try_extract_response

logger = logging.getLogger(__name__)

ResponseCallback = Callable[[str], Awaitable[None]]

# Sentinel: "this model cannot serve the request right now: try the next one"
_UNAVAILABLE = object()


def _model_unavailable(status: int) -> bool:
    """404 = model removed; 5xx = provider down."""
    return status == 404 or status >= 500


def _json_safe(obj: Any) -> Any:
    """Recursively convert values the JSON encoder cannot handle."""
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    return str(obj)


class OpenRouterClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._session: Optional[aiohttp.ClientSession] = None
        self.is_initialized = False

        candidates = [settings.llm_model] + settings.llm_fallback_models_list
        self._candidates: List[str] = list(dict.fromkeys(m for m in candidates if m))
        self._active = self._candidates[0]

    @property
    def model_name(self) -> str:
        """The model currently in use."""
        return self._active

    def _rotation(self) -> List[str]:
        """Active model first, then the remaining candidates in order."""
        return [self._active] + [m for m in self._candidates if m != self._active]

    def _demote(self, model: str) -> None:
        """Move a slow/failing model to the back and make the next one active."""
        if len(self._candidates) < 2 or model not in self._candidates:
            return
        self._candidates.remove(model)
        self._candidates.append(model)
        logger.warning("Demoting slow LLM model %s; active model is now %s", model, self._candidates[0])
        self._active = self._candidates[0]

    # ── lifecycle ────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Open the HTTP session and find the first model that answers."""
        key = self._settings.openrouter_api_key
        api_key = key.get_secret_value() if key else ""
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is not set in the environment.")

        await self._close_session()
        self._session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=10, limit_per_host=5),
            timeout=aiohttp.ClientTimeout(
                total=self._settings.llm_timeout_seconds,
                connect=self._settings.llm_connect_timeout_seconds,
            ),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": self._settings.llm_referer,
                "X-Title": "QuickServe Voice Assistant",
            },
        )

        for model in self._rotation():
            if await self._probe(model):
                self._active = model
                self.is_initialized = True
                logger.info("OpenRouter client ready (model=%s)", model)
                return

        await self._close_session()
        self.is_initialized = False
        raise RuntimeError(
            f"No usable OpenRouter model (tried {', '.join(self._candidates)}). "
            "Free models are retired often: run scripts/list_openrouter_models.py "
            "and update LLM_MODEL / LLM_FALLBACK_MODELS."
        )

    async def close(self) -> None:
        await self._close_session()
        self.is_initialized = False

    async def _close_session(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    async def _probe(self, model: str) -> bool:
        """Tiny request to check that *model* answers."""
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 10,
            "temperature": 0.1,
        }
        try:
            async with self._session.post(self._settings.llm_base_url, json=payload) as resp:
                if resp.status == 200:
                    return True
                logger.error(
                    "OpenRouter probe failed for %s: HTTP %s %s",
                    model, resp.status, (await resp.text())[:200],
                )
                return False
        except Exception as exc:
            logger.error("OpenRouter probe error for %s: %s", model, exc)
            return False

    # ── requests ─────────────────────────────────────────────────────────

    def _payload(
        self, messages: List[Dict[str, Any]], model: str, stream: bool = False
    ) -> Dict[str, Any]:
        payload = {
            "model": model,
            "messages": _json_safe(messages),
            "max_tokens": self._settings.llm_max_tokens,
            "temperature": self._settings.llm_temperature,
            "top_p": self._settings.llm_top_p,
            "response_format": {"type": "json_object"},
        }
        if self._settings.llm_reasoning_effort:
            payload["reasoning"] = {"effort": self._settings.llm_reasoning_effort}
        if stream:
            payload["stream"] = True
        return payload

    async def complete(self, messages: List[Dict[str, Any]]) -> Optional[str]:
        """Non-streaming completion, rotating models if one is unavailable.

        Returns the text, or ``None`` on failure.
        """
        if self._session is None:
            return None

        for model in self._rotation():
            result = await self._complete_with(model, messages)
            if result is _UNAVAILABLE:
                logger.warning("Model %s unavailable; trying the next candidate", model)
                continue
            if result and model != self._active:
                logger.warning("Switching active LLM model: %s -> %s", self._active, model)
                self._active = model
            return result
        logger.error("All configured LLM models are unavailable: %s", self._candidates)
        return None

    async def _complete_with(self, model: str, messages: List[Dict[str, Any]]):
        payload = self._payload(messages, model)
        url = self._settings.llm_base_url
        try:
            async with self._session.post(url, json=payload) as resp:
                if resp.status >= 400:
                    # OpenRouter explains failures in the body (bad model, JSON mode
                    # unsupported, quota...): keep that in the log
                    logger.error(
                        "OpenRouter HTTP %d for %s: %s", resp.status, model, (await resp.text())[:300]
                    )
                resp.raise_for_status()
                data = await resp.json()

            content = extract_message_content(data)
            if not content:
                choice = (data.get("choices") or [{}])[0] or {}
                logger.warning(
                    "Empty content from OpenRouter (finish_reason=%s)", choice.get("finish_reason")
                )
                return None

            usage = data.get("usage", {})
            logger.info(
                "Token usage: in=%d out=%d", usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
            )
            if ((data.get("choices") or [{}])[0] or {}).get("finish_reason") == "length":
                logger.warning(
                    "LLM output was cut off at LLM_MAX_TOKENS=%d (%s); the JSON turn will not "
                    "parse. Raise LLM_MAX_TOKENS.", self._settings.llm_max_tokens, model,
                )
            return content

        except asyncio.TimeoutError:
            # a model that passes the startup probe can still be too slow for the
            # real prompt: rotate instead of making every turn wait on it
            logger.error("OpenRouter call timed out (%s)", model)
            return _UNAVAILABLE
        except aiohttp.ClientResponseError as exc:
            if exc.status == 429:
                retried = await self._retry_after_rate_limit(url, payload, exc)
                return retried if retried else _UNAVAILABLE  # still limited: try another model
            return _UNAVAILABLE if _model_unavailable(exc.status) else None
        except Exception as exc:
            logger.error("OpenRouter call failed: %s", exc)
            return None

    async def _retry_after_rate_limit(
        self, url: str, payload: Dict[str, Any], exc: aiohttp.ClientResponseError
    ) -> Optional[str]:
        retry_after = int(exc.headers.get("Retry-After", 5)) if exc.headers else 5
        retry_after = min(retry_after, 10)  # cap the wait
        logger.warning("OpenRouter rate-limited (429); retrying in %ds", retry_after)
        await asyncio.sleep(retry_after)
        try:
            async with self._session.post(url, json=payload) as resp:
                resp.raise_for_status()
                return extract_message_content(await resp.json())
        except Exception as retry_exc:
            logger.error("OpenRouter retry failed: %s", retry_exc)
            return None

    async def stream(
        self,
        messages: List[Dict[str, Any]],
        on_response_ready: Optional[ResponseCallback] = None,
    ) -> Optional[str]:
        """Streaming completion (SSE) with the active model.

        Fires *on_response_ready* once, as soon as the ``response`` field of
        the JSON has fully arrived, so TTS can start early. Returns the whole
        accumulated text. A 429 is re-raised, and any other failure returns
        ``None``; the caller then falls back to ``complete()``, which can
        rotate to another model.
        """
        if self._session is None:
            return None

        accumulated = ""
        try:
            payload = self._payload(messages, self._active, stream=True)
            response_fired = False

            async with self._session.post(self._settings.llm_base_url, json=payload) as resp:
                if resp.status >= 400:
                    logger.error(
                        "OpenRouter streaming HTTP %d for %s: %s",
                        resp.status, self._active, (await resp.text())[:300],
                    )
                resp.raise_for_status()
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    for sse_line in line.split("\n"):
                        sse_line = sse_line.strip()
                        if not sse_line.startswith("data:"):
                            continue
                        data_str = sse_line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        delta = (chunk.get("choices") or [{}])[0].get("delta", {})
                        token = delta.get("content", "")
                        if not token:
                            continue
                        accumulated += token

                        if not response_fired and on_response_ready:
                            text = try_extract_response(accumulated)
                            if text is not None:
                                response_fired = True
                                try:
                                    await on_response_ready(text)
                                except Exception as cb_err:
                                    logger.warning("on_response_ready callback error: %s", cb_err)

            if not accumulated.strip():
                logger.warning("Streaming produced an empty response")
                return None
            return accumulated.strip()

        except asyncio.TimeoutError:
            logger.error("OpenRouter streaming call timed out (%s)", self._active)
            if accumulated.strip():
                return accumulated.strip()  # partial JSON: the parser decides what to do
            self._demote(self._active)  # so the caller's complete() starts with another model
            return None
        except aiohttp.ClientResponseError as exc:
            if exc.status == 429:
                logger.warning("OpenRouter streaming rate-limited (429)")
                raise
            logger.error("OpenRouter streaming HTTP error: %d", exc.status)
            return None
        except Exception as exc:
            logger.error("OpenRouter streaming call failed: %s", exc)
            return None
