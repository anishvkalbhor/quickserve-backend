"""OpenRouterClient model rotation, with a scripted fake HTTP session."""

import asyncio

import aiohttp
import pytest
from multidict import CIMultiDict, CIMultiDictProxy
from pydantic import SecretStr
from yarl import URL

from quickserve.core.config import Settings
from quickserve.services.llm import client as client_module
from quickserve.services.llm.client import OpenRouterClient


class FakeResponse:
    def __init__(self, status=200, body=None, lines=()):
        self.status = status
        self._body = body if body is not None else {}
        self.content = self._iter(lines)
        self.headers = None

    async def _iter(self, lines):
        for line in lines:
            yield line

    def raise_for_status(self):
        if self.status >= 400:
            url = URL("https://openrouter.ai/api/v1/chat/completions")
            info = aiohttp.RequestInfo(url, "POST", CIMultiDictProxy(CIMultiDict()), url)  # as aiohttp provides
            raise aiohttp.ClientResponseError(info, (), status=self.status, message="x", headers=None)

    async def json(self):
        return self._body

    async def text(self):
        return f"error body {self.status}"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def ok(text="hi"):
    return FakeResponse(200, {"choices": [{"message": {"content": text}}], "usage": {}})


class FakeSession:
    """Answers by model name: ``plan[model]`` is a list of responses used in order."""

    closed = False

    def __init__(self, plan):
        self.plan = {m: list(r) for m, r in plan.items()}
        self.calls = []

    def post(self, url, json=None):
        model = json["model"]
        self.calls.append(model)
        responses = self.plan[model]
        return responses.pop(0) if len(responses) > 1 else responses[0]

    async def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    async def instant(_):
        return None

    monkeypatch.setattr(client_module.asyncio, "sleep", instant)


def make_client(plan, primary="a/model:free", fallbacks="b/model:free,c/model:free"):
    settings = Settings(
        _env_file=None,
        llm_model=primary,
        llm_fallback_models=fallbacks,
        openrouter_api_key=SecretStr("test-key"),
    )
    client = OpenRouterClient(settings)
    client._session = FakeSession(plan)
    return client


MSG = [{"role": "user", "content": "hi"}]


# ── configuration ───────────────────────────────────────────────────────

def test_candidate_list_is_ordered_and_deduplicated():
    c = make_client({}, primary="a:free", fallbacks=" b:free , a:free ,, c:free")
    assert c._candidates == ["a:free", "b:free", "c:free"]
    assert c.model_name == "a:free"


def test_payload_defaults_to_low_reasoning_effort_and_can_omit_it():
    default = make_client({})._payload(MSG, "a/model:free")
    assert default["reasoning"] == {"effort": "low"}
    assert default["response_format"] == {"type": "json_object"}
    assert default["max_tokens"] == 1024 and "stream" not in default

    off = Settings(_env_file=None, llm_reasoning_effort="", openrouter_api_key=SecretStr("k"))
    payload = OpenRouterClient(off)._payload(MSG, "x:free", stream=True)
    assert "reasoning" not in payload and payload["stream"] is True and payload["model"] == "x:free"


def test_no_fallbacks_configured():
    assert make_client({}, fallbacks="")._candidates == ["a/model:free"]


# ── startup probing ─────────────────────────────────────────────────────

async def test_start_picks_first_model_that_answers(monkeypatch):
    plan = {"a/model:free": [FakeResponse(404)], "b/model:free": [ok()], "c/model:free": [ok()]}
    c = make_client(plan)
    # start() builds its own session; hand it ours instead
    session = FakeSession(plan)
    monkeypatch.setattr(client_module.aiohttp, "ClientSession", lambda **kw: session)
    await c.start()
    assert c.is_initialized and c.model_name == "b/model:free"
    assert session.calls == ["a/model:free", "b/model:free"]          # c was never probed


async def test_start_fails_with_actionable_message_when_every_model_is_gone(monkeypatch):
    plan = {m: [FakeResponse(404)] for m in ("a/model:free", "b/model:free", "c/model:free")}
    c = make_client(plan)
    monkeypatch.setattr(client_module.aiohttp, "ClientSession", lambda **kw: FakeSession(plan))
    with pytest.raises(RuntimeError, match="No usable OpenRouter model.*list_openrouter_models"):
        await c.start()
    assert not c.is_initialized


async def test_start_requires_a_key():
    c = OpenRouterClient(Settings(_env_file=None))
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        await c.start()


# ── rotation at request time ────────────────────────────────────────────

async def test_complete_uses_active_model_when_healthy():
    c = make_client({"a/model:free": [ok("from a")]})
    assert await c.complete(MSG) == "from a"
    assert c._session.calls == ["a/model:free"]


async def test_complete_rotates_when_model_is_gone_and_stays_on_the_new_one():
    c = make_client({"a/model:free": [FakeResponse(404)], "b/model:free": [ok("from b")]})
    assert await c.complete(MSG) == "from b"
    assert c.model_name == "b/model:free"                          # sticky
    c._session.calls.clear()
    assert await c.complete(MSG) == "from b"
    assert c._session.calls == ["b/model:free"]                    # no wasted call on the dead model


@pytest.mark.parametrize("status", [404, 500, 502, 503])
async def test_complete_rotates_on_gone_or_provider_errors(status):
    c = make_client({"a/model:free": [FakeResponse(status)], "b/model:free": [ok("b")]})
    assert await c.complete(MSG) == "b"


async def test_complete_rotates_after_persistent_rate_limit():
    plan = {"a/model:free": [FakeResponse(429), FakeResponse(429)], "b/model:free": [ok("b")]}
    c = make_client(plan)
    assert await c.complete(MSG) == "b"
    assert c._session.calls == ["a/model:free", "a/model:free", "b/model:free"]   # one retry, then rotate


async def test_complete_recovers_from_a_single_rate_limit_without_rotating():
    c = make_client({"a/model:free": [FakeResponse(429), ok("a again")]})
    assert await c.complete(MSG) == "a again"
    assert c.model_name == "a/model:free"


async def test_complete_does_not_rotate_on_client_errors():
    c = make_client({"a/model:free": [FakeResponse(400)], "b/model:free": [ok("b")]})
    assert await c.complete(MSG) is None                            # a bad request is not the model's fault
    assert c._session.calls == ["a/model:free"]


async def test_complete_returns_none_when_every_model_is_down():
    plan = {m: [FakeResponse(503)] for m in ("a/model:free", "b/model:free", "c/model:free")}
    c = make_client(plan)
    assert await c.complete(MSG) is None
    assert c._session.calls == ["a/model:free", "b/model:free", "c/model:free"]


class TimeoutResponse(FakeResponse):
    """A call that never answers within the client timeout."""

    async def __aenter__(self):
        raise asyncio.TimeoutError()


async def test_complete_rotates_on_timeout_instead_of_waiting_on_a_slow_model():
    plan = {"a/model:free": [TimeoutResponse()], "b/model:free": [ok("b")]}
    c = make_client(plan)
    assert await c.complete(MSG) == "b"
    assert c.model_name == "b/model:free"                          # the slow model is no longer first
    assert c._session.calls == ["a/model:free", "b/model:free"]


async def test_stream_timeout_demotes_model_so_the_fallback_call_skips_it():
    plan = {"a/model:free": [TimeoutResponse()], "b/model:free": [ok("b")]}
    c = make_client(plan)
    assert await c.stream(MSG, None) is None                        # nothing arrived in time
    assert c.model_name == "b/model:free" and c._candidates[-1] == "a/model:free"
    c._session.calls.clear()
    assert await c.complete(MSG) == "b"                             # does not retry the slow model first
    assert c._session.calls == ["b/model:free"]


async def test_stream_timeout_after_partial_output_returns_what_arrived():
    class Partial(FakeResponse):
        async def _iter(self, lines):
            yield sse('{"response": "Hi')[0]
            raise asyncio.TimeoutError()

    c = make_client({"a/model:free": [Partial(200)], "b/model:free": [ok("b")]})
    assert await c.stream(MSG, None) == '{"response": "Hi'          # the partial text is returned as is
    assert c.model_name == "a/model:free"                           # it produced output, so not demoted


async def test_single_configured_model_is_never_demoted():
    c = make_client({"a/model:free": [TimeoutResponse()]}, fallbacks="")
    assert await c.stream(MSG, None) is None
    assert c.model_name == "a/model:free"


async def test_complete_without_session_returns_none():
    c = make_client({})
    c._session = None
    assert await c.complete(MSG) is None


# ── streaming ───────────────────────────────────────────────────────────

def sse(*tokens):
    import json as _json
    lines = [f'data: {_json.dumps({"choices": [{"delta": {"content": t}}]})}\n'.encode() for t in tokens]
    return lines + [b"data: [DONE]\n"]


async def test_stream_fires_callback_when_reply_text_is_complete():
    tokens = ['{"response": "Hello ', 'there", "cart": ', "[], ", '"confirm_order": false}']
    c = make_client({"a/model:free": [FakeResponse(200, lines=sse(*tokens))]})
    heard = []

    async def on_ready(text):
        heard.append(text)

    full = await c.stream(MSG, on_ready)
    assert heard == ["Hello there"]                                  # fired once, before the JSON finished
    assert full == '{"response": "Hello there", "cart": [], "confirm_order": false}'


async def test_stream_returns_none_on_model_error_so_caller_can_rotate():
    c = make_client({"a/model:free": [FakeResponse(404)]})
    assert await c.stream(MSG, None) is None


async def test_stream_reraises_rate_limit():
    c = make_client({"a/model:free": [FakeResponse(429)]})
    with pytest.raises(aiohttp.ClientResponseError):
        await c.stream(MSG, None)


async def test_stream_empty_response_is_none():
    c = make_client({"a/model:free": [FakeResponse(200, lines=[b"data: [DONE]\n"])]})
    assert await c.stream(MSG, None) is None
