"""Thin async HTTP client for the OpenRouter chat-completions API."""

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

    @property
    def model_name(self) -> str:
        return self._settings.llm_model

    async def start(self) -> None:
        """Open the HTTP session and verify the key with a tiny request."""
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

        if not await self._test_connection():
            await self._close_session()
            self.is_initialized = False
            raise RuntimeError("Failed to connect to OpenRouter API.")

        self.is_initialized = True
        logger.info("OpenRouter client ready (model=%s)", self.model_name)

    async def close(self) -> None:
        await self._close_session()
        self.is_initialized = False

    async def _close_session(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    async def _test_connection(self) -> bool:
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 10,
            "temperature": 0.1,
        }
        try:
            async with self._session.post(self._settings.llm_base_url, json=payload) as resp:
                if resp.status == 200:
                    return True
                logger.error("OpenRouter connection test failed: %s", resp.status)
                return False
        except Exception as exc:
            logger.error("OpenRouter connection test error: %s", exc)
            return False

    def _payload(self, messages: List[Dict[str, Any]], stream: bool = False) -> Dict[str, Any]:
        payload = {
            "model": self.model_name,
            "messages": _json_safe(messages),
            "max_tokens": self._settings.llm_max_tokens,
            "temperature": self._settings.llm_temperature,
            "top_p": self._settings.llm_top_p,
            "response_format": {"type": "json_object"},
        }
        if stream:
            payload["stream"] = True
        return payload

    async def complete(self, messages: List[Dict[str, Any]]) -> Optional[str]:
        """Non-streaming completion. Returns text, or ``None`` on failure."""
        if self._session is None:
            return None

        payload = self._payload(messages)
        url = self._settings.llm_base_url
        try:
            async with self._session.post(url, json=payload) as resp:
                resp.raise_for_status()
                data = await resp.json()

            content = extract_message_content(data)
            if not content:
                choice = (data.get("choices") or [{}])[0] or {}
                logger.warning(
                    "Empty content from OpenRouter (finish_reason=%s)",
                    choice.get("finish_reason"),
                )
                return None

            usage = data.get("usage", {})
            logger.info(
                "Token usage: in=%d out=%d",
                usage.get("prompt_tokens", 0),
                usage.get("completion_tokens", 0),
            )
            return content

        except asyncio.TimeoutError:
            logger.error("OpenRouter call timed out")
            return None
        except aiohttp.ClientResponseError as exc:
            if exc.status == 429:
                return await self._retry_after_rate_limit(url, payload, exc)
            logger.error("OpenRouter HTTP error: %d", exc.status)
            return None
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
        """Streaming completion (SSE).

        Fires *on_response_ready* once, as soon as the ``response`` field of
        the JSON has fully arrived, so TTS can start early. Returns the whole
        accumulated text. A 429 is re-raised so the caller can fall back.
        """
        if self._session is None:
            return None

        accumulated = ""
        try:
            payload = self._payload(messages, stream=True)
            response_fired = False

            async with self._session.post(self._settings.llm_base_url, json=payload) as resp:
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
            logger.error("OpenRouter streaming call timed out")
            return accumulated.strip() or None
        except aiohttp.ClientResponseError as exc:
            if exc.status == 429:
                logger.warning("OpenRouter streaming rate-limited (429)")
                raise
            logger.error("OpenRouter streaming HTTP error: %d", exc.status)
            return None
        except Exception as exc:
            logger.error("OpenRouter streaming call failed: %s", exc)
            return None
