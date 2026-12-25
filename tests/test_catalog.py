from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from chrysa import (
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_MAX_TOKENS,
    AnyLLMClient,
    ModelProfile,
    ModelRequest,
    UserMessage,
    resolve_model_profile,
    search_models,
)
from chrysa.llm.catalog import _reset_catalog_cache
from tests.conftest import SAMPLE_MODELS_DEV


class _StubAnyLLM:
    def __init__(self, chunks: list[Any]) -> None:
        self._chunks = chunks
        self.calls: list[dict[str, Any]] = []

    async def _gen(self):
        for c in self._chunks:
            yield c

    async def acompletion(self, **kwargs: Any):
        self.calls.append(kwargs)
        return self._gen()

    async def amessages(self, **kwargs: Any):
        self.calls.append(kwargs)
        return self._gen()


def _msg_ok_events() -> list[Any]:
    return [
        SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="text"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="text_delta", text="ok"),
        ),
        SimpleNamespace(type="content_block_stop", index=0),
        SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=None,
        ),
    ]


async def test_catalog_official_preference_and_limit_sanitization() -> None:
    sonnet = await resolve_model_profile("claude-sonnet-4-6")
    assert isinstance(sonnet, ModelProfile)
    assert sonnet.context_window == 1_000_000
    assert sonnet.max_tokens == 128_000
    assert sonnet.reasoning_efforts == ("low", "medium", "high", "max")
    assert sonnet.reasoning_toggle is True

    eden_sonnet = await resolve_model_profile(
        "ep-1", catalog_model="edenai/claude-sonnet-4-6"
    )
    assert eden_sonnet is not None
    assert eden_sonnet.context_window == 200_000
    assert eden_sonnet.max_tokens == 64_000

    ds_chat = await resolve_model_profile("deepseek-chat")
    assert ds_chat is not None
    assert ds_chat.context_window == 131_072
    assert ds_chat.max_tokens is None

    gpt5 = await resolve_model_profile("gpt-5", provider="openai")
    assert gpt5 is not None
    assert gpt5.context_window == 400_000
    assert gpt5.max_input_tokens == 272_000
    assert gpt5.max_tokens == 128_000


async def test_catalog_manual_vs_auto_resolution_and_search() -> None:
    pinned = await resolve_model_profile(
        "ep-202605-internal", catalog_model="deepseek/deepseek-reasoner"
    )
    assert pinned is not None and pinned.model == "deepseek-reasoner"

    with pytest.raises(ValueError, match="not found"):
        await resolve_model_profile("gpt-5", catalog_model="nonexistent-model-xyz")
    with pytest.raises(ValueError, match="must not be empty"):
        await resolve_model_profile("gpt-5", catalog_model="   ")

    assert (
        hit := await resolve_model_profile("gemini-2.5-pro", provider="gemini")
    ) is not None and hit.context_window == 1_048_576
    assert (
        hit := await resolve_model_profile("plan-glm-5")
    ) is not None and hit.model == "glm-5"
    assert (
        hit := await resolve_model_profile("custom-deepseek-reasoner")
    ) is not None and hit.model == "deepseek-reasoner"
    assert (
        hit := await resolve_model_profile("gpt-5-2025-08-07")
    ) is not None and hit.model == "gpt-5"
    assert (
        hit := await resolve_model_profile("gemini-2.5-pro-preview")
    ) is not None and hit.model == "gemini-2.5-pro"
    assert (
        hit := await resolve_model_profile("claude-4.5-sonnet")
    ) is not None and hit.model == "claude-sonnet-4-5"
    assert (
        hit := await resolve_model_profile("claude-sonet-4-6")
    ) is not None and hit.model == "claude-sonnet-4-6"

    assert await resolve_model_profile("gemini-2.9-pro-preview") is None
    assert await resolve_model_profile("my-completely-private-corp-llm") is None

    assert await search_models("") == []
    assert await search_models("sonnet", limit=0) == []
    hits = await search_models("claude-sonnet")
    assert [h.model for h in hits] == ["claude-sonnet-4-5", "claude-sonnet-4-6"]
    prefixed_hits = await search_models("corp-proxy-glm-5")
    assert [h.model for h in prefixed_hits] == ["glm-5"]


async def test_explicit_limits_skip_models_dev_completely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty_cache"))
    _reset_catalog_cache()

    class _ForbiddenAsyncClient:
        def __init__(self, **_: Any) -> None:
            raise AssertionError("models.dev should not be fetched when limits are set")

    monkeypatch.setattr(httpx, "AsyncClient", _ForbiddenAsyncClient)

    comp_chunks = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    delta=SimpleNamespace(
                        reasoning=None,
                        content="ok",
                        tool_calls=None,
                        extra_content=None,
                    ),
                )
            ],
            usage=None,
        )
    ]
    comp_stub = _StubAnyLLM(comp_chunks)
    comp_client = AnyLLMClient(
        "openai",
        "gpt-5.4",
        context_window=128_000,
        client=comp_stub,  # type: ignore[arg-type]
    )
    await comp_client.prepare()
    await comp_client.complete(ModelRequest(messages=(UserMessage.from_content("hi"),)))
    assert comp_client.context_window == 128_000
    assert comp_client.model_profile is None

    msg_stub = _StubAnyLLM(_msg_ok_events())
    msg_client = AnyLLMClient(
        "anthropic",
        "claude-sonnet-4-6",
        api_mode="messages",
        context_window=200_000,
        max_tokens=16_384,
        client=msg_stub,  # type: ignore[arg-type]
    )
    await msg_client.prepare()
    await msg_client.complete(ModelRequest(messages=(UserMessage.from_content("hi"),)))
    assert msg_stub.calls[0]["max_tokens"] == 16_384
    assert msg_client.model_profile is None


async def test_auto_fetch_ttl_cache_and_offline_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_root = tmp_path / "auto_cache"
    cache_file = cache_root / "chrysa" / "models_dev.json"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_root))
    _reset_catalog_cache()

    calls = 0
    should_fail = False

    class _MockAsyncClient:
        def __init__(self, **_: Any) -> None:
            pass

        async def __aenter__(self) -> _MockAsyncClient:
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def get(self, url: str) -> httpx.Response:
            nonlocal calls
            calls += 1
            if should_fail:
                raise httpx.ConnectError("network unreachable")
            return httpx.Response(
                200,
                content=json.dumps(SAMPLE_MODELS_DEV).encode("utf-8"),
                request=httpx.Request("GET", url),
            )

    monkeypatch.setattr(httpx, "AsyncClient", _MockAsyncClient)

    info = await resolve_model_profile("gpt-5.4", provider="openai")
    assert calls == 1
    assert cache_file.exists()
    assert info is not None and info.context_window == 1_050_000

    _reset_catalog_cache()
    info_from_disk = await resolve_model_profile("gpt-5.4", provider="openai")
    assert calls == 1
    assert info_from_disk == info

    expired_mtime = time.time() - 90_000
    os.utime(cache_file, (expired_mtime, expired_mtime))
    _reset_catalog_cache()
    should_fail = True
    stale_ok = await resolve_model_profile("gpt-5.4", provider="openai")
    assert calls == 2
    assert stale_ok == info

    offline_root = tmp_path / "offline_no_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(offline_root))
    _reset_catalog_cache()
    offline_stub = _StubAnyLLM(_msg_ok_events())
    offline_client = AnyLLMClient(
        "anthropic",
        "ep-offline",
        api_mode="messages",
        catalog_model="claude-sonnet-4-6",
        client=offline_stub,  # type: ignore[arg-type]
    )
    await offline_client.complete(
        ModelRequest(messages=(UserMessage.from_content("hi"),))
    )
    assert calls == 3
    assert offline_client.context_window == DEFAULT_CONTEXT_WINDOW
    assert offline_stub.calls[0]["max_tokens"] == DEFAULT_MAX_TOKENS

    await resolve_model_profile("gpt-5.4")
    assert calls == 3
