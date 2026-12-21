from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from typing import Any, Literal

from any_llm import AnyLLM

from chrysa.llm.anyllm import completion, messages, responses
from chrysa.llm.anyllm._shared import WireMode, translate_exception
from chrysa.llm.anyllm.completion import ReasoningField
from chrysa.llm.base import (
    BaseModelClient,
    ModelError,
    ModelRequest,
    ModelStreamEvent,
)

ApiMode = Literal["completion", "responses", "messages"]

_REASONING_CONTENT_PROVIDERS = frozenset({"moonshot", "dashscope"})

_MODES: Mapping[ApiMode, WireMode] = {
    "completion": completion.MODE,
    "responses": responses.MODE,
    "messages": messages.MODE,
}


def _create_client(
    provider: str,
    *,
    api_key: str | None,
    api_base: str | None,
    openai_compatible: bool,
    max_retries: int | None,
    client_kwargs: dict[str, Any],
) -> AnyLLM:
    if not openai_compatible:
        return AnyLLM.create(
            provider,
            api_key=api_key,
            api_base=api_base,
            unified_exceptions=True,
            max_retries=max_retries,
            **client_kwargs,
        )
    if not api_base:
        raise ValueError("api_base is required when openai_compatible=True")
    compat_kwargs = dict(client_kwargs)
    if max_retries is not None:
        compat_kwargs.setdefault("max_retries", max_retries)
    return AnyLLM.create_openai_compatible(
        name=provider,
        api_base=api_base,
        api_key=api_key,
        allow_env_api_key=False,
        unified_exceptions=True,
        **compat_kwargs,
    )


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
        max_retries: int | None = None,
        origin: tuple[str, ...] | None = None,
        reasoning_field: ReasoningField | None = None,
        require_reasoning_content: bool = False,
        client: AnyLLM | None = None,
        client_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if context_window is not None and context_window <= 0:
            raise ValueError("context_window must be > 0")
        self.provider = provider
        self.model = model
        self.api_mode: ApiMode = api_mode
        self._context_window = context_window
        self._mode = _MODES[api_mode]
        self._reasoning_field: ReasoningField = (
            reasoning_field
            if reasoning_field is not None
            else (
                "reasoning_content"
                if openai_compatible or provider in _REASONING_CONTENT_PROVIDERS
                else "reasoning"
            )
        )
        self._require_reasoning_content = require_reasoning_content
        normalized_base = (api_base or "").rstrip("/")
        self._origin = (
            tuple(origin)
            if origin is not None
            else (provider, normalized_base, api_mode, model)
        )
        self._client = (
            client
            if client is not None
            else _create_client(
                provider,
                api_key=api_key,
                api_base=api_base,
                openai_compatible=openai_compatible,
                max_retries=max_retries,
                client_kwargs=dict(client_kwargs or {}),
            )
        )

    @property
    def origin(self) -> tuple[str, ...]:
        return self._origin

    @property
    def context_window(self) -> int | None:
        return self._context_window

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        prepared = self.prepare_messages(request.messages)
        if self.api_mode == "completion":
            kwargs = completion.encode(
                self.model,
                request,
                prepared,
                reasoning_field=self._reasoning_field,
                require_reasoning_content=self._require_reasoning_content,
            )
        else:
            kwargs = self._mode.encode(self.model, request, prepared)
        try:
            raw_stream = await self._mode.send(self._client, kwargs)
            async for event in self._mode.decode(raw_stream, self._origin):
                yield event
        except ModelError:
            raise
        except Exception as exc:
            raise translate_exception(exc) from exc
