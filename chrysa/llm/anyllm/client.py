from __future__ import annotations

import re
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal, TypeAlias, Unpack

from any_llm import AnyLLM
from any_llm.exceptions import UnsupportedParameterError

from chrysa.llm.anyllm import _completion, _messages, _responses
from chrysa.llm.anyllm._completion import CompletionDialect, ReasoningField
from chrysa.llm.anyllm._shared import WireMode, translate_exception
from chrysa.llm.base import (
    DEFAULT_MAX_TOKENS,
    BaseModelClient,
    ModelError,
    ModelOptionKwargs,
    ModelRequest,
    ModelStreamEvent,
)
from chrysa.llm.catalog import ModelProfile, resolve_model_profile
from chrysa.types.messages import Message

ApiMode: TypeAlias = Literal["completion", "responses", "messages"]


class AnyLLMClient(BaseModelClient):
    """Built-in BaseModelClient backed by any-llm-sdk.

    All any-llm types stay strictly internal to this package; callers only see
    Chrysa's immutable Messages and ModelStreamEvents.
    """

    def __init__(
        self,
        provider: str,
        model: str,
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        api_mode: ApiMode = "completion",
        openai_compatible: bool = False,
        context_window: int | None = None,
        catalog_model: str | None = None,
        max_retries: int | None = None,
        origin: tuple[str, ...] | None = None,
        reasoning_field: ReasoningField | None = None,
        require_reasoning_content: bool | None = None,
        client: AnyLLM | None = None,
        client_kwargs: dict[str, Any] | None = None,
        **options: Unpack[ModelOptionKwargs],
    ) -> None:
        if catalog_model is not None and not catalog_model.strip():
            raise ValueError("catalog_model must not be empty")
        self._explicit_context_window = context_window
        self.catalog_model = catalog_model
        self.model_profile: ModelProfile | None = None
        self._catalog_resolved = False
        self._configure_base(context_window=context_window, **options)

        self.provider = provider
        self.model = model
        self.api_mode: ApiMode = api_mode
        self._mode = _MODES[api_mode]
        self._dialect = CompletionDialect(
            reasoning_field=_resolve_reasoning_field(
                provider, openai_compatible, reasoning_field
            ),
            require_reasoning_content=(
                (provider == "moonshot")
                if require_reasoning_content is None
                else require_reasoning_content
            ),
            native_tool_media=_supports_native_tool_media(
                provider, openai_compatible, model
            ),
        )
        self._default_include_thoughts = (
            not openai_compatible and provider in _GEMINI_PROVIDERS
        )
        self._origin = (
            origin
            if origin is not None
            else (provider, (api_base or "").rstrip("/"), api_mode, model)
        )
        self._client = client or _create_client(
            provider,
            api_key=api_key,
            api_base=api_base,
            openai_compatible=openai_compatible,
            max_retries=max_retries,
            client_kwargs=client_kwargs,
        )

    @property
    def origin(self) -> tuple[str, ...]:
        return self._origin

    def resolve_request(self, request: ModelRequest) -> ModelRequest:
        resolved = super().resolve_request(request)
        if resolved.builtin_search and resolved.tool_choice is None:
            search_tool = _builtin_search_tool(self.provider, self.api_mode)
            if search_tool is not None and search_tool not in resolved.builtin_tools:
                return replace(
                    resolved, builtin_tools=(*resolved.builtin_tools, search_tool)
                )
        return resolved

    async def prepare(self, *, max_tokens: int | None = None) -> None:
        effective_max = (
            max_tokens if max_tokens is not None else self._options.max_tokens
        )
        needs = (
            self.catalog_model is not None
            or self._explicit_context_window is None
            or (self.api_mode == "messages" and effective_max is None)
        )
        if self._catalog_resolved or not needs:
            return
        self.model_profile = profile = await resolve_model_profile(
            self.model, provider=self.provider, catalog_model=self.catalog_model
        )
        self._catalog_resolved = True
        if self._explicit_context_window is None and profile is not None:
            self._set_limits(profile.context_window, profile.max_input_tokens)

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        resolved = self.resolve_request(request)
        await self.prepare(max_tokens=resolved.max_tokens)
        prepared = self.prepare_messages(resolved.messages)
        kwargs = self._encode_request(resolved, prepared)
        try:
            raw_stream = await self._mode.send(self._client, kwargs)
            async for event in self._mode.decode(raw_stream, self._origin):
                yield event
        except ModelError:
            raise
        except Exception as exc:
            raise translate_exception(exc) from exc

    def _encode_request(
        self, resolved: ModelRequest, prepared: Sequence[Message]
    ) -> dict[str, Any]:
        if self.api_mode == "completion":
            return _completion.encode(
                self.model,
                resolved,
                prepared,
                dialect=self._dialect,
                default_include_thoughts=self._default_include_thoughts,
            )
        if self.api_mode == "messages":
            catalog_max = (
                self.model_profile and self.model_profile.max_tokens
            ) or DEFAULT_MAX_TOKENS
            default_max = min(catalog_max, max(1, self._context_window - 1))
            return _messages.encode(
                self.model, resolved, prepared, default_max_tokens=default_max
            )
        return self._mode.encode(self.model, resolved, prepared)


_GEMINI_PROVIDERS = frozenset({"gemini", "vertexai"})
_GEMINI_MAJOR_RE = re.compile(r"(?:^|/)gemini-(\d+)", re.IGNORECASE)
_REASONING_CONTENT_PROVIDERS = frozenset({"moonshot", "dashscope", "zai"})

_MODES: Mapping[ApiMode, WireMode] = {
    "completion": _completion.MODE,
    "responses": _responses.MODE,
    "messages": _messages.MODE,
}


def _resolve_reasoning_field(
    provider: str,
    openai_compatible: bool,
    explicit: ReasoningField | None,
) -> ReasoningField:
    if explicit is not None:
        return explicit
    if openai_compatible or provider in _REASONING_CONTENT_PROVIDERS:
        return "reasoning_content"
    return "reasoning"


def _supports_native_tool_media(
    provider: str, openai_compatible: bool, model: str
) -> bool:
    if openai_compatible or provider not in _GEMINI_PROVIDERS:
        return False
    match = _GEMINI_MAJOR_RE.search(model)
    return bool(match and int(match.group(1)) >= 3)


def _builtin_search_tool(provider: str, api_mode: ApiMode) -> dict[str, Any] | None:
    if api_mode == "responses":
        return {"type": "web_search"}
    if api_mode == "messages" or provider == "anthropic":
        return {"type": "web_search_20250305", "name": "web_search"}
    if provider in _GEMINI_PROVIDERS:
        return {"google_search": {}}
    return None


def _create_client(
    provider: str,
    *,
    api_key: str | None,
    api_base: str | None,
    openai_compatible: bool,
    max_retries: int | None,
    client_kwargs: Mapping[str, Any] | None,
) -> AnyLLM:
    kwargs = dict(client_kwargs or {})
    explicit = max_retries is not None or "max_retries" in kwargs
    if max_retries is not None:
        kwargs["max_retries"] = max_retries
    elif not explicit:
        kwargs["max_retries"] = 0

    def _make() -> AnyLLM:
        if not openai_compatible:
            return AnyLLM.create(
                provider,
                api_key=api_key,
                api_base=api_base,
                unified_exceptions=True,
                **kwargs,
            )
        if not api_base:
            raise ValueError("api_base is required when openai_compatible=True")
        return AnyLLM.create_openai_compatible(
            name=provider,
            api_base=api_base,
            api_key=api_key,
            allow_env_api_key=False,
            unified_exceptions=True,
            **kwargs,
        )

    try:
        return _make()
    except UnsupportedParameterError:
        if explicit:
            raise
        kwargs.pop("max_retries", None)
        return _make()
