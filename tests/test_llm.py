from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from any_llm.exceptions import (
    ContextLengthExceededError,
    RateLimitError as AnyRateLimit,
)

from chrysa.llm import (
    AnyLLMClient,
    ModelCompletedEvent,
    ModelRequest,
    PromptTooLongError,
    RateLimitError,
    ToolSpec,
    strip_foreign_reasoning,
)
from chrysa.testing import FakeModelClient, ModelClientContract, ScriptedTurn
from chrysa.types import (
    AssistantMessage,
    ImageBlock,
    SearchEndEvent,
    SearchStartEvent,
    TextBlock,
    TextDeltaEvent,
    ThinkingBlock,
    ThinkingDeltaEvent,
    ToolCall,
    ToolCallGeneratingEvent,
    ToolResultMessage,
    Usage,
    UsageEvent,
    UserMessage,
    text_content,
    thinking_content,
)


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


async def test_anyllm_responses_and_messages_modes() -> None:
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
