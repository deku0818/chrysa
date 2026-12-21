from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from chrysa.compact.base import BaseCompactor, active_messages
from chrysa.llm.base import BaseModelClient, ModelRequest, PromptTooLongError
from chrysa.stores.base import ActiveContext, CompactionRecord
from chrysa.types.messages import (
    AssistantMessage,
    ContentBlock,
    DocumentBlock,
    ImageBlock,
    Message,
    TextBlock,
    UserMessage,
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


def _has_media(messages: Sequence[Message]) -> bool:
    return any(
        isinstance(b, (ImageBlock, DocumentBlock))
        for m in messages
        for b in (m.wire_content if isinstance(m, UserMessage) else m.content)
    )


def _media_placeholder(block: ContentBlock) -> ContentBlock:
    match block:
        case ImageBlock():
            return TextBlock("[image]")
        case DocumentBlock():
            return TextBlock("[document]")
        case _:
            return block


def _strip_media(messages: Sequence[Message]) -> list[Message]:
    out: list[Message] = []
    for msg in messages:
        if isinstance(msg, UserMessage):
            out.append(
                replace(
                    msg,
                    content=tuple(_media_placeholder(b) for b in msg.content),
                    injected=tuple(_media_placeholder(b) for b in msg.injected),
                )
            )
        else:
            out.append(
                replace(msg, content=tuple(_media_placeholder(b) for b in msg.content))
            )
    return out


def _split_into_rounds(messages: Sequence[Message]) -> list[list[Message]]:
    rounds: list[list[Message]] = []
    cur: list[Message] = []
    seen_assistant = False
    for m in messages:
        starts_new = bool(cur) and (
            isinstance(m, UserMessage)
            or (isinstance(m, AssistantMessage) and seen_assistant)
        )
        if starts_new:
            rounds.append(cur)
            cur = [m]
            seen_assistant = isinstance(m, AssistantMessage)
        else:
            cur.append(m)
            if isinstance(m, AssistantMessage):
                seen_assistant = True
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
    remaining = [m for grp in rounds[drop_n:] for m in grp]
    if remaining and not isinstance(remaining[0], UserMessage):
        remaining = [UserMessage.synthetic("[earlier history omitted]"), *remaining]
    return remaining


class ThresholdCompactor(BaseCompactor):
    """Compacts all active conversation history into a single summary carrier
    by reusing the main loop's exact model and request prefix.

    Trigger threshold is configured as a fraction of ``model.context_window``.
    If compaction itself hits PromptTooLongError, it degrades in two stages:
    1. Strip image/document blocks to placeholders (once).
    2. Drop head API rounds by ``drop_ratio`` up to ``ptl_retries`` times.
    """

    def __init__(
        self,
        *,
        threshold: float = 0.8,
        ptl_retries: int = 3,
        drop_ratio: float = 0.25,
        compact_prompt: str = DEFAULT_COMPACT_PROMPT,
    ) -> None:
        if not 0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1.0]")
        if not 0 < drop_ratio < 1.0:
            raise ValueError("drop_ratio must be in (0, 1.0)")
        self.threshold = threshold
        self.ptl_retries = ptl_retries
        self.drop_ratio = drop_ratio
        self.compact_prompt = compact_prompt

    def _token_limit(self, model: BaseModelClient) -> int:
        if model.context_window is None or model.context_window <= 0:
            raise ValueError(
                "model.context_window must be set to use ThresholdCompactor"
            )
        return max(1, int(model.context_window * self.threshold))

    def should_compact(
        self,
        active: ActiveContext,
        *,
        model: BaseModelClient,
        pending: Sequence[Message] = (),
        force: bool = False,
    ) -> bool:
        if not active.tail:
            return False
        if force:
            return True
        return context_window_tokens(
            [*active_messages(active), *pending]
        ) >= self._token_limit(model)

    async def compact(
        self,
        active: ActiveContext,
        *,
        model: BaseModelClient,
        base_request: ModelRequest,
        force: bool = False,
    ) -> CompactionRecord | None:
        if not active.tail:
            return None

        work: list[Message] = [
            *([active.compaction.message] if active.compaction is not None else []),
            *(item.message for item in active.tail),
        ]
        prompt_msg = UserMessage.from_content(self.compact_prompt)
        media_stripped = False

        for attempt in range(self.ptl_retries + 1):
            try:
                reply = await model.complete(
                    replace(base_request, messages=(*work, prompt_msg))
                )
                break
            except PromptTooLongError:
                if attempt == self.ptl_retries:
                    raise
                if not media_stripped and _has_media(work):
                    work = _strip_media(work)
                    media_stripped = True
                    continue
                trimmed = _drop_head_rounds(work, self.drop_ratio)
                if trimmed is None:
                    raise
                work = trimmed

        compact_text = text_content(reply).strip()
        if reply.tool_calls or not compact_text:
            raise ValueError(
                "Compaction model returned empty text or unexpected tool_calls"
            )
        return CompactionRecord(
            up_to_seq=active.tail[-1].seq,
            message=UserMessage.synthetic(wrap_tag(COMPACT_TAG, compact_text)),
        )
