from __future__ import annotations

from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from any_llm import AnyLLM
from any_llm.exceptions import (
    ContextLengthExceededError,
    GatewayTimeoutError,
    InsufficientFundsError,
    MissingApiKeyError,
    ProviderError,
    RateLimitError as AnyRateLimit,
    UnsupportedParameterError,
    UpstreamProviderError,
)

from chrysa import (
    AnyLLMClient,
    AssistantMessage,
    AuthenticationError,
    DocumentBlock,
    ImageBlock,
    ModelCompletedEvent,
    ModelError,
    ModelRequest,
    PromptTooLongError,
    RateLimitError,
    SearchEndEvent,
    SearchStartEvent,
    ServerToolResultBlock,
    ServerToolUseBlock,
    TextBlock,
    TextDeltaEvent,
    ThinkingBlock,
    ThinkingDeltaEvent,
    ToolCall,
    ToolCallGeneratingEvent,
    ToolResultMessage,
    ToolSpec,
    TransientModelError,
    Usage,
    UsageEvent,
    UserMessage,
    text_content,
    thinking_content,
)
from chrysa.llm import strip_foreign_reasoning
from chrysa.testing import FakeModelClient, ModelClientContract, ScriptedTurn


class TestFakeModelClientContract(ModelClientContract):
    @pytest.fixture
    async def model_client(self) -> FakeModelClient:
        return FakeModelClient(
            [
                ScriptedTurn(text="hello world", chunk_size=3),
                ScriptedTurn(text="hello world"),
            ]
        )


def test_strip_foreign_reasoning_preserves_same_origin_only() -> None:
    origin_a = ("anthropic", "messages", "claude")
    origin_b = ("openai", "completion", "gpt-5")
    a_msg = AssistantMessage(
        content=(
            ThinkingBlock(text="secret", signature="sig-1"),
            TextBlock("visible"),
        ),
        tool_calls=(
            ToolCall(id="c1", name="read", arguments={"p": "x"}, extra={"sig": "g"}),
        ),
        origin=origin_a,
        provider_extra={"anthropic": {"signature": "sig-1"}},
    )
    same = strip_foreign_reasoning([a_msg], origin_a)
    assert same == [a_msg]

    foreign = strip_foreign_reasoning([a_msg], origin_b)
    assert len(foreign) == 1
    out = foreign[0]
    assert isinstance(out, AssistantMessage)
    assert out.content == (TextBlock("visible"),)
    assert out.tool_calls == (ToolCall(id="c1", name="read", arguments={"p": "x"}),)
    assert out.provider_extra == {}
    assert out.origin == ()


class _StubAnyLLM:
    def __init__(self, *, chunks=(), error: Exception | None = None) -> None:
        self._chunks = list(chunks)
        self._error = error
        self.calls: list[dict[str, Any]] = []

    async def _gen(self):
        for c in self._chunks:
            yield c

    async def acompletion(self, **kwargs):
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._gen()

    async def aresponses(self, **kwargs):
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._gen()

    async def amessages(self, **kwargs):
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._gen()


async def test_anyllm_completion_streaming_and_tool_calls() -> None:
    chunks = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=None,
                    delta=SimpleNamespace(
                        reasoning=SimpleNamespace(content="plan"),
                        content=None,
                        tool_calls=None,
                        extra_content={"anthropic": {"signature": "sig-xyz"}},
                    ),
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=None,
                    delta=SimpleNamespace(
                        reasoning=None,
                        content="Hi!",
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="tc_1",
                                function=SimpleNamespace(
                                    name="echo", arguments='{"x":'
                                ),
                                extra_content={"google": {"thought_signature": "ts1"}},
                            )
                        ],
                        extra_content=None,
                    ),
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    delta=SimpleNamespace(
                        reasoning=None,
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id=None,
                                function=SimpleNamespace(name=None, arguments="1}"),
                                extra_content=None,
                            )
                        ],
                        extra_content={
                            "anthropic": {
                                "content_blocks": [
                                    {
                                        "type": "web_search_tool_result",
                                        "tool_use_id": "srv_1",
                                        "content": [
                                            {"title": "T", "url": "https://t.test"}
                                        ],
                                    }
                                ]
                            }
                        },
                    ),
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
                prompt_tokens_details=SimpleNamespace(
                    cached_tokens=60, cache_write_tokens=10
                ),
                completion_tokens_details=SimpleNamespace(reasoning_tokens=5),
            ),
        ),
    ]
    stub = _StubAnyLLM(chunks=chunks)
    client = AnyLLMClient("anthropic", "claude-sonnet", client=stub)

    req = ModelRequest(
        messages=(
            UserMessage.from_content("hello"),
            ToolResultMessage.from_content("prev", "echo", "ok"),
        ),
        system_prompt="Be concise.",
        tools=(ToolSpec(name="echo", description="echo tool"),),
        extra_body={"enable_thinking": True},
    )
    events = [ev async for ev in client.stream(req)]

    assert any(isinstance(e, ThinkingDeltaEvent) and e.delta == "plan" for e in events)
    assert any(isinstance(e, TextDeltaEvent) and e.delta == "Hi!" for e in events)
    assert any(isinstance(e, ToolCallGeneratingEvent) for e in events)
    assert any(isinstance(e, SearchEndEvent) and e.call_id == "srv_1" for e in events)
    assert any(
        isinstance(e, UsageEvent) and e.usage.cache_read_tokens == 60 for e in events
    )

    done = next(e for e in events if isinstance(e, ModelCompletedEvent)).message
    assert text_content(done) == "Hi!"
    assert thinking_content(done) == "plan"
    assert done.tool_calls == (
        ToolCall(
            id="tc_1",
            name="echo",
            arguments={"x": 1},
            extra={"google": {"thought_signature": "ts1"}},
        ),
    )
    assert done.finish_reason == "tool_calls"
    assert done.usage == Usage(
        input_tokens=100,
        output_tokens=20,
        cache_read_tokens=60,
        cache_write_tokens=10,
        reasoning_tokens=5,
        total_tokens=120,
    )
    assert stub.calls[0]["extra_body"] == {"enable_thinking": True}


async def test_anyllm_responses_streaming_and_function_calls() -> None:
    resp_events = [
        SimpleNamespace(
            type="response.output_item.added",
            item=SimpleNamespace(type="web_search_call", id="ws_1"),
        ),
        SimpleNamespace(type="response.reasoning_summary_text.delta", delta="think"),
        SimpleNamespace(type="response.output_text.delta", delta="answer"),
        SimpleNamespace(
            type="response.output_item.added",
            item=SimpleNamespace(
                type="function_call", id="item_1", call_id="call_1", name="ping"
            ),
        ),
        SimpleNamespace(
            type="response.function_call_arguments.delta",
            item_id="item_1",
            delta='{"n":2}',
        ),
        SimpleNamespace(
            type="response.output_item.done",
            item=SimpleNamespace(
                type="function_call",
                id="item_1",
                call_id="call_1",
                name="ping",
                arguments='{"n":2}',
            ),
        ),
        SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(
                usage=SimpleNamespace(input_tokens=12, output_tokens=8)
            ),
        ),
    ]
    client_r = AnyLLMClient(
        "openai", "gpt-5", api_mode="responses", client=_StubAnyLLM(chunks=resp_events)
    )
    evs_r = [
        ev
        async for ev in client_r.stream(
            ModelRequest(messages=(UserMessage.from_content("go"),))
        )
    ]
    assert any(isinstance(e, SearchStartEvent) and e.call_id == "ws_1" for e in evs_r)
    msg_r = next(e for e in evs_r if isinstance(e, ModelCompletedEvent)).message
    assert text_content(msg_r) == "answer"
    assert thinking_content(msg_r) == "think"
    assert msg_r.tool_calls == (ToolCall(id="call_1", name="ping", arguments={"n": 2}),)


async def test_anyllm_messages_thinking_and_signature() -> None:
    msg_events = [
        SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="thinking", signature=""),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="thinking_delta", thinking="deep"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="signature_delta", signature="sig-9"),
        ),
        SimpleNamespace(type="content_block_stop", index=0),
        SimpleNamespace(
            type="content_block_start",
            index=1,
            content_block=SimpleNamespace(type="text"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=1,
            delta=SimpleNamespace(type="text_delta", text="ok"),
        ),
        SimpleNamespace(type="content_block_stop", index=1),
        SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=SimpleNamespace(input_tokens=5, output_tokens=3),
        ),
    ]
    client_m = AnyLLMClient(
        "anthropic",
        "claude-sonnet",
        api_mode="messages",
        client=_StubAnyLLM(chunks=msg_events),
    )
    msg_m = await client_m.complete(
        ModelRequest(messages=(UserMessage.from_content("hi"),))
    )
    assert text_content(msg_m) == "ok"
    assert msg_m.content[0] == ThinkingBlock(text="deep", signature="sig-9")


async def test_anyllm_error_translation() -> None:
    ptl_client = AnyLLMClient(
        "openai",
        "gpt-5",
        client=_StubAnyLLM(error=ContextLengthExceededError("too long")),
    )
    with pytest.raises(PromptTooLongError):
        await ptl_client.complete(
            ModelRequest(messages=(UserMessage.from_content("x"),))
        )

    rl_client = AnyLLMClient(
        "openai",
        "gpt-5",
        client=_StubAnyLLM(error=AnyRateLimit("429")),
    )
    with pytest.raises(RateLimitError):
        await rl_client.complete(
            ModelRequest(messages=(UserMessage.from_content("x"),))
        )


async def test_anyllm_cache_control_applied_to_system_and_tail() -> None:
    msg_events = [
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
            usage=SimpleNamespace(input_tokens=10, output_tokens=2),
        ),
    ]
    stub = _StubAnyLLM(chunks=msg_events)
    client = AnyLLMClient(
        "anthropic",
        "claude-sonnet",
        api_mode="messages",
        client=stub,
    )
    cc = {"type": "ephemeral", "ttl": "1h"}
    await client.complete(
        ModelRequest(
            system_prompt="You are helpful.",
            messages=(
                UserMessage.from_content("m1"),
                AssistantMessage.from_content("a1"),
                UserMessage.from_content("m2"),
            ),
            cache_control=cc,
        )
    )
    assert len(stub.calls) == 1
    call = stub.calls[0]
    assert call["system"] == [
        {"type": "text", "text": "You are helpful.", "cache_control": cc}
    ]
    sent_msgs = call["messages"]
    assert len(sent_msgs) == 3
    assert "cache_control" not in sent_msgs[0]["content"][-1]
    assert "cache_control" not in sent_msgs[1]["content"][-1]
    assert sent_msgs[2]["content"][-1]["cache_control"] == cc


async def test_anyllm_messages_tool_result_preserves_image_blocks() -> None:
    msg_events = [
        SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="text"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="text_delta", text="saw image"),
        ),
        SimpleNamespace(type="content_block_stop", index=0),
        SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=SimpleNamespace(input_tokens=10, output_tokens=2),
        ),
    ]
    stub = _StubAnyLLM(chunks=msg_events)
    client = AnyLLMClient(
        "anthropic", "claude-sonnet", api_mode="messages", client=stub
    )
    await client.complete(
        ModelRequest(
            messages=(
                UserMessage.from_content("show chart"),
                AssistantMessage(tool_calls=(ToolCall(id="c1", name="snap"),)),
                ToolResultMessage(
                    tool_call_id="c1",
                    tool_name="snap",
                    content=(
                        TextBlock("captured"),
                        ImageBlock(
                            source_type="base64", data="AQID", media_type="image/png"
                        ),
                    ),
                ),
            )
        )
    )
    tr_msg = stub.calls[0]["messages"][-1]
    assert tr_msg["role"] == "user"
    tr_block = tr_msg["content"][0]
    assert tr_block["type"] == "tool_result"
    assert tr_block["content"] == [
        {"type": "text", "text": "captured"},
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": "AQID"},
        },
    ]


async def test_anyllm_sends_injected_before_user_content_across_modes() -> None:
    msg = UserMessage.from_content("user question", injected="<env>\nws: /a\n</env>")

    # completion mode
    comp_stub = _StubAnyLLM(chunks=[])
    c_comp = AnyLLMClient("openai", "gpt-5", api_mode="completion", client=comp_stub)
    await c_comp.complete(ModelRequest(messages=(msg,)))
    assert comp_stub.calls[0]["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "<env>\nws: /a\n</env>"},
                {"type": "text", "text": "user question"},
            ],
        }
    ]

    # messages mode
    msg_stub = _StubAnyLLM(chunks=[])
    c_msg = AnyLLMClient("anthropic", "claude", api_mode="messages", client=msg_stub)
    await c_msg.complete(ModelRequest(messages=(msg,)))
    assert msg_stub.calls[0]["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "<env>\nws: /a\n</env>"},
                {"type": "text", "text": "user question"},
            ],
        }
    ]

    # responses mode
    resp_stub = _StubAnyLLM(chunks=[])
    c_resp = AnyLLMClient("openai", "gpt-5", api_mode="responses", client=resp_stub)
    await c_resp.complete(ModelRequest(messages=(msg,)))
    assert resp_stub.calls[0]["input_data"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "<env>\nws: /a\n</env>"},
                {"type": "input_text", "text": "user question"},
            ],
        }
    ]


async def test_anyllm_messages_merges_usage_and_folds_cache() -> None:
    # Official Anthropic pattern: input/cache in message_start, only output in message_delta.
    official_events = [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=200,
                    output_tokens=0,
                    cache_read_input_tokens=800,
                    cache_creation_input_tokens=100,
                )
            ),
        ),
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
            usage=SimpleNamespace(
                input_tokens=None,
                output_tokens=50,
                cache_read_input_tokens=None,
                cache_creation_input_tokens=None,
            ),
        ),
    ]
    c1 = AnyLLMClient(
        "anthropic",
        "claude-sonnet",
        api_mode="messages",
        client=_StubAnyLLM(chunks=official_events),
    )
    m1 = await c1.complete(ModelRequest(messages=(UserMessage.from_content("hi"),)))
    assert m1.usage == Usage(
        input_tokens=1100,
        output_tokens=50,
        cache_read_tokens=800,
        cache_write_tokens=100,
        total_tokens=1150,
    )
    assert m1.usage.window_tokens == 1150

    # Gateway pattern: zeros in message_start, real input + cache_read in message_delta.
    gateway_events = [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=0,
                    output_tokens=0,
                    cache_read_input_tokens=0,
                    cache_creation_input_tokens=0,
                )
            ),
        ),
        SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=SimpleNamespace(
                input_tokens=294,
                output_tokens=255,
                cache_read_input_tokens=1152,
                cache_creation_input_tokens=None,
            ),
        ),
    ]
    c2 = AnyLLMClient(
        "anthropic",
        "qwen3.7-plus",
        api_mode="messages",
        client=_StubAnyLLM(chunks=gateway_events),
    )
    m2 = await c2.complete(ModelRequest(messages=(UserMessage.from_content("hi"),)))
    assert m2.usage == Usage(
        input_tokens=1446,
        output_tokens=255,
        cache_read_tokens=1152,
        cache_write_tokens=0,
        total_tokens=1701,
    )
    assert m2.usage.window_tokens == 1701


async def test_anyllm_messages_web_search_events() -> None:
    msg_events = [
        SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(
                type="server_tool_use",
                id="srv_1",
                name="web_search",
                input={"query": "chrysa runtime"},
            ),
        ),
        SimpleNamespace(type="content_block_stop", index=0),
        SimpleNamespace(
            type="content_block_start",
            index=1,
            content_block=SimpleNamespace(
                type="web_search_tool_result",
                tool_use_id="srv_1",
                content=[
                    SimpleNamespace(title="Doc A", url="https://a.test"),
                    SimpleNamespace(title="Doc A dup", url="https://a.test"),
                    SimpleNamespace(title="Doc B", url="https://b.test"),
                ],
            ),
        ),
        SimpleNamespace(type="content_block_stop", index=1),
        SimpleNamespace(
            type="content_block_start",
            index=2,
            content_block=SimpleNamespace(type="text"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=2,
            delta=SimpleNamespace(type="text_delta", text="done"),
        ),
        SimpleNamespace(type="content_block_stop", index=2),
    ]
    cm = AnyLLMClient(
        "anthropic",
        "claude-sonnet",
        api_mode="messages",
        client=_StubAnyLLM(chunks=msg_events),
    )
    evs_m = [
        ev
        async for ev in cm.stream(
            ModelRequest(messages=(UserMessage.from_content("search"),))
        )
    ]
    assert any(
        isinstance(e, SearchStartEvent)
        and e.call_id == "srv_1"
        and e.query == "chrysa runtime"
        for e in evs_m
    )
    end_m = next(e for e in evs_m if isinstance(e, SearchEndEvent))
    assert end_m.call_id == "srv_1"
    assert end_m.sources == (
        {"title": "Doc A", "url": "https://a.test"},
        {"title": "Doc B", "url": "https://b.test"},
    )
    msg_m = next(e for e in evs_m if isinstance(e, ModelCompletedEvent)).message
    assert any(
        isinstance(b, ServerToolUseBlock) and b.id == "srv_1" for b in msg_m.content
    )
    assert any(
        isinstance(b, ServerToolResultBlock)
        and b.tool_use_id == "srv_1"
        and b.sources == end_m.sources
        for b in msg_m.content
    )


async def test_anyllm_responses_web_search_citation_fallback() -> None:
    resp_events = [
        SimpleNamespace(
            type="response.output_item.added",
            item=SimpleNamespace(
                type="web_search_call",
                id="ws_1",
                action=SimpleNamespace(query="python 3.11"),
            ),
        ),
        SimpleNamespace(
            type="response.output_item.done",
            item=SimpleNamespace(
                type="web_search_call",
                id="ws_1",
                action=SimpleNamespace(query="python 3.11", sources=None),
                results=None,
            ),
        ),
        SimpleNamespace(type="response.output_text.delta", delta="Python 3.11"),
        SimpleNamespace(
            type="response.output_item.done",
            item=SimpleNamespace(
                type="message",
                content=[
                    SimpleNamespace(
                        type="output_text",
                        annotations=[
                            SimpleNamespace(
                                type="url_citation",
                                title="Python Docs",
                                url="https://docs.python.org",
                            )
                        ],
                    )
                ],
            ),
        ),
    ]
    cr = AnyLLMClient(
        "openai",
        "gpt-5",
        api_mode="responses",
        client=_StubAnyLLM(chunks=resp_events),
    )
    evs_r = [
        ev
        async for ev in cr.stream(
            ModelRequest(messages=(UserMessage.from_content("search"),))
        )
    ]
    assert any(
        isinstance(e, SearchStartEvent)
        and e.call_id == "ws_1"
        and e.query == "python 3.11"
        for e in evs_r
    )
    end_r = next(e for e in evs_r if isinstance(e, SearchEndEvent))
    assert end_r.call_id == "ws_1"
    assert end_r.sources == (
        {"title": "Python Docs", "url": "https://docs.python.org"},
    )
    msg_r = next(e for e in evs_r if isinstance(e, ModelCompletedEvent)).message
    assert any(
        isinstance(b, ServerToolResultBlock) and b.tool_use_id == "ws_1"
        for b in msg_r.content
    )


def test_anyllm_origin_includes_normalized_api_base_and_override() -> None:
    stub = _StubAnyLLM()
    a1 = AnyLLMClient(
        "anthropic",
        "claude-sonnet",
        api_base="https://proxy-a.test/v1/",
        api_mode="messages",
        client=stub,
    )
    a2 = AnyLLMClient(
        "anthropic",
        "claude-sonnet",
        api_base="https://proxy-a.test/v1",
        api_mode="messages",
        client=stub,
    )
    b = AnyLLMClient(
        "anthropic",
        "claude-sonnet",
        api_base="https://proxy-b.test/v1",
        api_mode="messages",
        client=stub,
    )
    custom = AnyLLMClient(
        "anthropic",
        "claude-sonnet",
        api_base="https://proxy-b.test/v1",
        api_mode="messages",
        origin=("profile-1", "claude-sonnet"),
        client=stub,
    )
    assert a1.origin == a2.origin
    assert a1.origin != b.origin
    assert custom.origin == ("profile-1", "claude-sonnet")


async def test_anyllm_completion_reasoning_details_and_reasoning_content_replay() -> (
    None
):
    chunks = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=None,
                    delta=SimpleNamespace(
                        reasoning=None,
                        content=None,
                        tool_calls=None,
                        extra_content=None,
                        reasoning_details=[
                            {"type": "reasoning.text", "id": "r1", "text": "step "},
                        ],
                    ),
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=None,
                    delta=SimpleNamespace(
                        reasoning=None,
                        content="ok",
                        tool_calls=None,
                        extra_content=None,
                        reasoning_details=[
                            {"type": "reasoning.text", "id": "r1", "text": "two"},
                            {"type": "encrypted", "index": 1, "data": "enc-blob"},
                        ],
                    ),
                )
            ],
            usage=None,
        ),
    ]
    stub = _StubAnyLLM(chunks=chunks)
    client = AnyLLMClient(
        "openrouter",
        "kimi-k2",
        api_base="https://openrouter.ai/api/v1",
        reasoning_field="reasoning_content",
        require_reasoning_content=True,
        client=stub,
    )
    evs = [
        ev
        async for ev in client.stream(
            ModelRequest(messages=(UserMessage.from_content("go"),))
        )
    ]
    assert [e.delta for e in evs if isinstance(e, ThinkingDeltaEvent)] == [
        "step ",
        "two",
    ]
    done = next(e for e in evs if isinstance(e, ModelCompletedEvent)).message
    assert done.provider_extra["reasoning_details"] == [
        {"type": "reasoning.text", "id": "r1", "text": "step two"},
        {"type": "encrypted", "data": "enc-blob"},
    ]

    # Replay same-origin message + a foreign tool-calling assistant message lacking thinking.
    replay_stub = _StubAnyLLM(chunks=[])
    replayer = AnyLLMClient(
        "openrouter",
        "kimi-k2",
        api_base="https://openrouter.ai/api/v1",
        reasoning_field="reasoning_content",
        require_reasoning_content=True,
        client=replay_stub,
    )
    foreign_tool_msg = AssistantMessage(
        tool_calls=(ToolCall(id="c1", name="echo", arguments={}),),
        origin=("other", "", "completion", "other-model"),
    )
    await replayer.complete(
        ModelRequest(
            messages=(
                UserMessage.from_content("go"),
                done,
                UserMessage.from_content("next"),
                foreign_tool_msg,
                ToolResultMessage.from_content("c1", "echo", "res"),
            )
        )
    )
    wire = replay_stub.calls[0]["messages"]
    assert wire[1]["reasoning_details"] == [
        {"type": "reasoning.text", "id": "r1", "text": "step two"},
        {"type": "encrypted", "data": "enc-blob"},
    ]
    assert wire[1]["reasoning_content"] == "step two"
    assert "extra_content" not in wire[1]
    assert wire[3]["reasoning_content"] == " "


def test_messages_encode_skips_empty_interrupted_thinking_assistant() -> None:
    from chrysa.llm.anyllm import messages as anthropic_messages

    interrupted = AssistantMessage(
        content=(ThinkingBlock(text="partial thought", signature=""),),
        finish_reason="cancelled",
        interrupted=True,
    )
    req = ModelRequest(
        messages=(
            UserMessage.from_content("hi"),
            interrupted,
            UserMessage.from_content("retry"),
        )
    )
    payload = anthropic_messages.encode("claude-sonnet-4-6", req, req.messages)
    assert payload["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hi"},
                {"type": "text", "text": "retry"},
            ],
        }
    ]

    compact_and_tail_req = ModelRequest(
        messages=(
            UserMessage.synthetic("<compact>\nsummary\n</compact>"),
            UserMessage.from_content("kept question"),
            AssistantMessage(tool_calls=(ToolCall(id="c1", name="ping"),)),
            ToolResultMessage.from_content("c1", "ping", "pong"),
            UserMessage.synthetic("<system-reminder>\nhook note\n</system-reminder>"),
        ),
        cache_control={"type": "ephemeral"},
    )
    merged_payload = anthropic_messages.encode(
        "claude-sonnet-4-6", compact_and_tail_req, compact_and_tail_req.messages
    )
    assert [m["role"] for m in merged_payload["messages"]] == [
        "user",
        "assistant",
        "user",
    ]
    assert merged_payload["messages"][0]["content"] == [
        {"type": "text", "text": "<compact>\nsummary\n</compact>"},
        {"type": "text", "text": "kept question"},
    ]
    assert merged_payload["messages"][2]["content"][0]["type"] == "tool_result"
    assert merged_payload["messages"][2]["content"][1] == {
        "type": "text",
        "text": "<system-reminder>\nhook note\n</system-reminder>",
        "cache_control": {"type": "ephemeral"},
    }


async def test_responses_replays_encrypted_reasoning_and_tool_image() -> None:
    from chrysa.llm.anyllm import responses as responses_mode
    from chrysa.types import ImageBlock

    async def raw_events():
        yield SimpleNamespace(
            type="response.output_item.done",
            item=SimpleNamespace(
                type="reasoning",
                id="rs_1",
                summary=[{"type": "summary_text", "text": "thought"}],
                encrypted_content="enc_xyz",
            ),
        )
        yield SimpleNamespace(type="response.output_text.delta", delta="done")
        yield SimpleNamespace(
            type="response.completed", response=SimpleNamespace(usage=None)
        )

    decoded = [
        ev
        async for ev in responses_mode.decode(
            raw_events(), ("openai", "", "responses", "gpt-5")
        )
    ]
    completed = next(e for e in decoded if isinstance(e, ModelCompletedEvent)).message
    assert completed.provider_extra["responses_reasoning"] == [
        {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [{"type": "summary_text", "text": "thought"}],
            "encrypted_content": "enc_xyz",
        }
    ]

    img_result = ToolResultMessage(
        tool_call_id="tc_img",
        tool_name="read",
        content=(
            TextBlock("image ok"),
            ImageBlock(source_type="base64", data="AQID", media_type="image/png"),
        ),
    )
    req = ModelRequest(messages=(UserMessage.from_content("go"), completed, img_result))
    payload = responses_mode.encode("gpt-5", req, req.messages)
    items = payload["input_data"]
    assert (
        items[1]["type"] == "reasoning" and items[1]["encrypted_content"] == "enc_xyz"
    )
    assert items[-1]["type"] == "function_call_output"
    assert isinstance(items[-1]["output"], list)
    assert items[-1]["output"][1]["type"] == "input_image"

    doc_msg = UserMessage.from_content(
        [
            DocumentBlock(source_type="base64", data="JVBERi0=", filename="report.pdf"),
            DocumentBlock(source_type="base64", data="JVBERi0="),
        ]
    )
    doc_payload = responses_mode.encode(
        "gpt-5", ModelRequest(messages=(doc_msg,)), (doc_msg,)
    )
    doc_items = doc_payload["input_data"][0]["content"]
    assert doc_items[0]["filename"] == "report.pdf"
    assert doc_items[1]["filename"] == "document.pdf"


async def test_anyllm_precise_exception_hierarchy_retry_after_and_default_zero_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert issubclass(RateLimitError, TransientModelError)

    async def _raise(err: Exception) -> ModelError:
        client = AnyLLMClient("openai", "gpt-5", client=_StubAnyLLM(error=err))
        with pytest.raises(ModelError) as info:
            await client.complete(
                ModelRequest(messages=(UserMessage.from_content("x"),))
            )
        return info.value

    funds = await _raise(InsufficientFundsError("no balance", status_code=402))
    assert type(funds) is ModelError and funds.code == "insufficient_funds"

    quota = await _raise(
        AnyRateLimit(
            "You exceeded your current quota",
            status_code=429,
            code="insufficient_quota",
        )
    )
    assert type(quota) is ModelError and quota.code == "insufficient_quota"
    assert isinstance(
        await _raise(MissingApiKeyError("OPENAI_API_KEY", "openai")),
        AuthenticationError,
    )

    rl_num = AnyRateLimit("slow down", status_code=429)
    rl_num.retry_after = "3.5"
    e_num = await _raise(rl_num)
    assert isinstance(e_num, RateLimitError) and e_num.retry_after == 3.5

    rl_date = AnyRateLimit("slow down", status_code=429)
    rl_date.retry_after = format_datetime(
        datetime.now(UTC) + timedelta(seconds=12), usegmt=True
    )
    e_date = await _raise(rl_date)
    assert isinstance(e_date, RateLimitError) and e_date.retry_after is not None
    assert 5.0 <= e_date.retry_after <= 15.0

    rl_past = AnyRateLimit("slow down", status_code=429)
    rl_past.retry_after = format_datetime(
        datetime.now(UTC) - timedelta(seconds=30), usegmt=True
    )
    e_past = await _raise(rl_past)
    assert isinstance(e_past, RateLimitError) and e_past.retry_after == 0.0

    raw_hdr_exc = ProviderError(
        "throttled", status_code=429, original_exception=Exception("orig")
    )
    raw_hdr_exc.original_exception.response = SimpleNamespace(  # type: ignore[attr-defined]
        headers={"Retry-After-Ms": "1500"}
    )
    e_ms = await _raise(raw_hdr_exc)
    assert isinstance(e_ms, RateLimitError) and e_ms.retry_after == 1.5

    for transient_src in (
        UpstreamProviderError("bad gateway", status_code=502),
        GatewayTimeoutError("gateway timeout", status_code=504),
        ProviderError("overloaded", status_code=529),
        ProviderError(
            "stream overloaded", status_code=200, error_type="overloaded_error"
        ),
        ProviderError(
            "read timed out",
            status_code=None,
            original_exception=httpx.ReadTimeout("timed out"),
        ),
        httpx.PoolTimeout("pool exhausted"),
    ):
        err = await _raise(transient_src)
        assert isinstance(err, TransientModelError) and not isinstance(
            err, RateLimitError
        )

    created_calls: list[dict[str, Any]] = []
    stub_instance = _StubAnyLLM()

    def _fake_create(provider: str, **kwargs: Any) -> Any:
        created_calls.append({"provider": provider, **kwargs})
        if provider == "no_retry_provider" and "max_retries" in kwargs:
            raise UnsupportedParameterError("max_retries", provider)
        return stub_instance

    monkeypatch.setattr(AnyLLM, "create", _fake_create)
    AnyLLMClient("openai", "gpt-5", api_key="k")
    assert created_calls[-1]["max_retries"] == 0

    created_calls.clear()
    AnyLLMClient("no_retry_provider", "m1", api_key="k")
    assert len(created_calls) == 2 and "max_retries" not in created_calls[1]

    created_calls.clear()
    AnyLLMClient("openai", "gpt-5", api_key="k", max_retries=4)
    assert created_calls[-1]["max_retries"] == 4


async def test_model_options_defaults_and_with_options_sharing_client() -> None:
    chunks = [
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
    stub = _StubAnyLLM(chunks=chunks)
    base = AnyLLMClient(
        "anthropic",
        "claude-sonnet-4-6",
        client=stub,  # type: ignore[arg-type]
        max_tokens=4096,
        temperature=0.2,
        cache_control={"type": "ephemeral"},
        builtin_tools=({"type": "web_search"},),
        extra_headers={"X-Base": "1"},
        provider_options={"top_p": 0.9},
    )
    await base.complete(ModelRequest(messages=(UserMessage.from_content("hi"),)))
    assert stub.calls[0]["max_tokens"] == 4096
    assert stub.calls[0]["temperature"] == 0.2
    assert stub.calls[0]["tools"] == [{"type": "web_search"}]
    assert stub.calls[0]["extra_headers"] == {"X-Base": "1"}
    assert stub.calls[0]["top_p"] == 0.9

    derived = base.with_options(
        max_tokens=None,
        temperature=0.7,
        extra_headers={"X-Derived": "2"},
    )
    assert derived._client is base._client
    assert base.options.max_tokens == 4096
    assert derived.options.max_tokens is None

    stub.chunks = list(chunks)  # type: ignore[attr-defined]
    await derived.complete(
        ModelRequest(
            messages=(UserMessage.from_content("hi2"),),
            max_tokens=1024,
            extra_headers={"X-Req": "3"},
        )
    )
    assert stub.calls[1]["max_tokens"] == 1024
    assert stub.calls[1]["temperature"] == 0.7
    assert stub.calls[1]["extra_headers"] == {"X-Derived": "2", "X-Req": "3"}
    with pytest.raises(TypeError):
        base.with_options(unknown_option=1)  # type: ignore[call-arg]
