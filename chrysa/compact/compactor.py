from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from chrysa.compact.base import BaseCompactor
from chrysa.llm.base import BaseModelClient, ModelRequest, PromptTooLongError
from chrysa.stores.base import CompactionRecord, ModelContext
from chrysa.types.messages import (
    AssistantMessage,
    ContentBlock,
    DocumentBlock,
    ImageBlock,
    Message,
    TextBlock,
    UserMessage,
    has_media,
    text_content,
)
from chrysa.types.sizing import context_window_tokens
from chrysa.types.xml import COMPACT_TAG, wrap_tag

DEFAULT_COMPACT_PROMPT = (
    "请为另一个将接替任务的 LLM 创建一份上下文交接摘要。"
    "它无法看到被摘要替换的原始消息，只能根据这份摘要继续工作。\n\n"
    "请保留：\n"
    "- 用户当前希望解决的问题、获得的结果，以及尚未完成的请求。\n"
    "- 仍然有效的约束、偏好、禁止项和授权范围。\n"
    "- 当前进展、已完成的成果、关键决策及其理由。\n"
    "- 尚未解决的问题、当前停止位置和明确的下一步。\n"
    "- 继续工作所需的关键数据、示例、引用、产物位置及其他必要上下文。\n\n"
    "以用户最新有效的要求为准，保留未被取消的原任务；区分已验证事实、推测、建议和计划，"
    "不将未发生的事写成已完成。\n"
    "若历史中包含旧摘要，将其与新消息合并、去重并更新，移除已失效的信息。"
    "省略重复过程和无关细节；需要保留的具体标识、数字和关键措辞应保持准确。\n"
    "保持简洁、有条理，以便后续模型直接接手。只输出摘要，不继续执行对话中的任务，不调用工具。"
)


class Compactor(BaseCompactor):
    """Compacts all active conversation history into a single summary carrier
    by reusing the main loop's exact model and request prefix.

    Trigger threshold is configured as a fraction of ``model.context_window``.
    If compaction itself hits PromptTooLongError, it degrades in two stages:
    1. Strip image/document blocks to placeholders (once).
    2. Drop head API rounds by ``drop_ratio`` up to ``overflow_retries`` times.
    """

    def __init__(
        self,
        *,
        threshold: float = 0.8,
        overflow_retries: int = 3,
        drop_ratio: float = 0.25,
        compact_prompt: str = DEFAULT_COMPACT_PROMPT,
    ) -> None:
        if not 0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1.0]")
        if overflow_retries < 0:
            raise ValueError("overflow_retries must be >= 0")
        if not 0 < drop_ratio < 1.0:
            raise ValueError("drop_ratio must be in (0, 1.0)")
        self.threshold = threshold
        self.overflow_retries = overflow_retries
        self.drop_ratio = drop_ratio
        self.compact_prompt = compact_prompt

    def should_compact(
        self,
        context: ModelContext,
        *,
        model: BaseModelClient,
        pending: Sequence[Message] = (),
        force: bool = False,
    ) -> bool:
        if not context.tail:
            return False
        if force:
            return True
        return context_window_tokens(
            [*context.messages, *pending]
        ) >= self._token_limit(model)

    async def compact(
        self,
        context: ModelContext,
        *,
        model: BaseModelClient,
        base_request: ModelRequest,
        force: bool = False,
    ) -> CompactionRecord | None:
        if not context.tail:
            return None

        work = list(context.messages)
        prompt_msg = UserMessage.from_content(self.compact_prompt)
        media_stripped = False

        for attempt in range(self.overflow_retries + 1):
            try:
                reply = await model.complete(
                    replace(base_request, messages=(*work, prompt_msg))
                )
                break
            except PromptTooLongError:
                if attempt == self.overflow_retries:
                    raise
                if not media_stripped and _messages_have_media(work):
                    work = _strip_media(work)
                    media_stripped = True
                    continue
                if (trimmed := _drop_head_rounds(work, self.drop_ratio)) is None:
                    raise
                work = trimmed

        compact_text = text_content(reply).strip()
        if reply.tool_calls or not compact_text:
            raise ValueError(
                "Compaction model returned empty text or unexpected tool_calls"
            )
        return CompactionRecord(
            up_to_seq=context.tail[-1].seq,
            message=UserMessage.synthetic(wrap_tag(COMPACT_TAG, compact_text)),
            usage=reply.usage,
        )

    def _token_limit(self, model: BaseModelClient) -> int:
        if model.context_window is None or model.context_window <= 0:
            raise ValueError("model.context_window must be set to use Compactor")
        return max(1, int(model.context_window * self.threshold))


def _messages_have_media(messages: Sequence[Message]) -> bool:
    return any(
        has_media(m.wire_content if isinstance(m, UserMessage) else m.content)
        for m in messages
    )


def _strip_blocks(blocks: Sequence[ContentBlock]) -> tuple[ContentBlock, ...]:
    return tuple(
        TextBlock("[image]")
        if isinstance(b, ImageBlock)
        else TextBlock("[document]")
        if isinstance(b, DocumentBlock)
        else b
        for b in blocks
    )


def _strip_media(messages: Sequence[Message]) -> list[Message]:
    return [
        replace(
            msg,
            content=_strip_blocks(msg.content),
            injected=_strip_blocks(msg.injected),
        )
        if isinstance(msg, UserMessage)
        else replace(msg, content=_strip_blocks(msg.content))
        for msg in messages
    ]


def _split_into_rounds(messages: Sequence[Message]) -> list[list[Message]]:
    rounds: list[list[Message]] = []
    cur: list[Message] = []
    seen_assistant = False
    for msg in messages:
        starts_new = bool(cur) and (
            isinstance(msg, UserMessage)
            or (isinstance(msg, AssistantMessage) and seen_assistant)
        )
        if starts_new:
            rounds.append(cur)
            cur = [msg]
            seen_assistant = isinstance(msg, AssistantMessage)
        else:
            cur.append(msg)
            seen_assistant = seen_assistant or isinstance(msg, AssistantMessage)
    if cur:
        rounds.append(cur)
    return rounds


def _drop_head_rounds(
    messages: Sequence[Message], drop_ratio: float
) -> list[Message] | None:
    rounds = _split_into_rounds(messages)
    if len(rounds) <= 1:
        return None
    drop_n = min(max(1, int(len(rounds) * drop_ratio)), len(rounds) - 1)
    remaining = [msg for grp in rounds[drop_n:] for msg in grp]
    if remaining and not isinstance(remaining[0], UserMessage):
        remaining = [UserMessage.synthetic("[earlier history omitted]"), *remaining]
    return remaining
