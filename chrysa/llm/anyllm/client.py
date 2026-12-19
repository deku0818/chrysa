from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from typing import Any, Literal

from any_llm import AnyLLM

from chrysa.llm.anyllm import completion, messages, responses
from chrysa.llm.anyllm._shared import WireMode, translate_exception
from chrysa.llm.base import (
    BaseModelClient,
    ModelError,
    ModelRequest,
    ModelStreamEvent,
)

ApiMode = Literal["completion", "responses", "messages"]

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
    return AnyLLM.create_openai_compatible(
        name=provider,
        api_base=api_base,
        api_key=api_key,
        allow_env_api_key=False,
        unified_exceptions=True,
        **client_kwargs,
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
        max_retries: int | None = None,
        client: AnyLLM | None = None,
        client_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.api_mode: ApiMode = api_mode
        self._mode = _MODES[api_mode]
        self._origin = (provider, api_mode, model)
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

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        kwargs = self._mode.encode(
            self.model, request, self.prepare_messages(request.messages)
        )
        try:
            raw_stream = await self._mode.send(self._client, kwargs)
            async for event in self._mode.decode(raw_stream, self._origin):
                yield event
        except ModelError:
            raise
        except Exception as exc:
            raise translate_exception(exc) from exc
