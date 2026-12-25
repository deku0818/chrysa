from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from chrysa.compact.base import BaseCompactor
from chrysa.llm.base import BaseModelClient, ModelRequest, PromptTooLongError
from chrysa.stores.base import CompactionRecord, ModelContext, StoredMessage
from chrysa.types import (
    COMPACT_TAG,
    PRE_COMPACT_USAGE_IDS_KEY,
    AssistantMessage,
    ContentBlock,
    DocumentBlock,
    ImageBlock,
    Message,
    TextBlock,
    ToolResultMessage,
    UserMessage,
    context_window_tokens,
    estimate_tokens,
    has_media,
    message_size,
    text_content,
    wrap_tag,
)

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
    """Compacts older conversation history into a summary carrier while
    retaining recent atomic rounds within ``keep_recent_tokens`` and reusing
    the main loop's request prefix for KV cache hits.
    """

    def __init__(
        self,
        *,
        threshold: float = 0.85,
        reserve_tokens: int = 24_000,
        keep_recent_tokens: int = 20_000,
        overflow_retries: int = 3,
        drop_ratio: float = 0.25,
        compact_prompt: str = DEFAULT_COMPACT_PROMPT,
    ) -> None:
        if not 0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1.0]")
        if not 0 < drop_ratio < 1.0:
            raise ValueError("drop_ratio must be in (0, 1.0)")
        for name, val in (
            ("reserve_tokens", reserve_tokens),
            ("keep_recent_tokens", keep_recent_tokens),
            ("overflow_retries", overflow_retries),
        ):
            if val < 0:
                raise ValueError(f"{name} must be >= 0")
        self.threshold = threshold
        self.reserve_tokens = reserve_tokens
        self.keep_recent_tokens = keep_recent_tokens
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
        if context_window_tokens([*context.messages, *pending]) < self._token_limit(
            model
        ):
            return False
        groups = _group_tail_units(context.tail)
        return (
            self._select_cut_group(
                context, groups, model=model, force=False, keep_recent=True
            )
            > 0
        )

    async def compact(
        self,
        context: ModelContext,
        *,
        model: BaseModelClient,
        base_request: ModelRequest,
        force: bool = False,
        keep_recent: bool = True,
    ) -> CompactionRecord | None:
        if not context.tail:
            return None

        groups = _group_tail_units(context.tail)
        cut_idx = self._select_cut_group(
            context, groups, model=model, force=force, keep_recent=keep_recent
        )
        if cut_idx <= 0:
            return None

        archived = [item for grp in groups[:cut_idx] for item in grp]
        kept = [item for grp in groups[cut_idx:] for item in grp]
        work: list[Message] = [
            *([context.compaction.message] if context.compaction else ()),
            *(item.message for item in archived),
        ]

        reply = await self._complete_summary(
            work, model=model, base_request=base_request
        )
        compact_text = text_content(reply).strip()
        if reply.finish_reason == "length" or reply.tool_calls or not compact_text:
            raise ValueError(
                "Compaction model returned truncated, empty, or tool-calling output"
            )

        stale_ids = [
            item.message.id
            for item in kept
            if isinstance(item.message, AssistantMessage)
            and item.message.usage is not None
        ]
        meta = {PRE_COMPACT_USAGE_IDS_KEY: stale_ids} if stale_ids else None
        return CompactionRecord(
            up_to_seq=archived[-1].seq,
            message=UserMessage.synthetic(
                wrap_tag(COMPACT_TAG, compact_text), meta=meta
            ),
            usage=reply.usage,
        )

    async def _complete_summary(
        self,
        work: list[Message],
        *,
        model: BaseModelClient,
        base_request: ModelRequest,
    ) -> AssistantMessage:
        prompt_msg = UserMessage.from_content(self.compact_prompt)
        media_stripped = False
        for attempt in range(self.overflow_retries + 1):
            try:
                return await model.complete(
                    replace(
                        base_request,
                        messages=(*work, prompt_msg),
                        tool_choice=None,
                        response_format=None,
                    )
                )
            except PromptTooLongError:
                if attempt == self.overflow_retries:
                    raise
                if not media_stripped and _has_any_media(work):
                    work = _strip_media(work)
                    media_stripped = True
                    continue
                if (trimmed := _drop_head_rounds(work, self.drop_ratio)) is None:
                    raise
                work = trimmed
        raise AssertionError("Unreachable")

    def _token_limit(self, model: BaseModelClient) -> int:
        window = model.context_window
        reserve = max(self.reserve_tokens, model.options.max_tokens or 0)
        reserve_cap = max(int(window * _MIN_TRIGGER_WINDOW_FRACTION), window - reserve)
        limit = min(int(window * self.threshold), reserve_cap)
        if model.max_input_tokens is not None:
            limit = min(limit, int(model.max_input_tokens * self.threshold))
        return max(1, limit)

    def _keep_budget(self, model: BaseModelClient, *, keep_recent: bool) -> int:
        if not keep_recent or self.keep_recent_tokens <= 0:
            return 0
        return min(
            self.keep_recent_tokens,
            int(model.context_window * _MAX_KEEP_WINDOW_FRACTION),
        )

    def _select_cut_group(
        self,
        context: ModelContext,
        groups: Sequence[tuple[StoredMessage, ...]],
        *,
        model: BaseModelClient,
        force: bool,
        keep_recent: bool,
    ) -> int:
        if not groups:
            return 0
        keep_budget = self._keep_budget(model, keep_recent=keep_recent)
        if keep_budget <= 0:
            return len(groups)

        total_tokens = context_window_tokens(context.messages)
        cut_idx = len(groups)
        for idx in range(len(groups) - 1, -1, -1):
            if _kept_suffix_tokens(context, groups, idx, total_tokens) <= keep_budget:
                cut_idx = idx
            else:
                break

        last_msg = context.tail[-1].message
        mid_turn = not (
            isinstance(last_msg, AssistantMessage) and not last_msg.tool_calls
        )

        if cut_idx == 0:
            return len(groups) if force else 0

        if mid_turn and cut_idx == len(groups):
            if not force:
                cut_idx = len(groups) - 1
            elif len(groups) >= 2 and _kept_suffix_tokens(
                context, groups, len(groups) - 1, total_tokens
            ) <= int(model.context_window * _MIN_TRIGGER_WINDOW_FRACTION):
                cut_idx = len(groups) - 1

        if not force and (cut_idx == 0 or not _has_assistant(groups[:cut_idx])):
            return 0
        return cut_idx


_MAX_KEEP_WINDOW_FRACTION = 0.20
_MIN_TRIGGER_WINDOW_FRACTION = 0.50


def _group_tail_units(
    tail: Sequence[StoredMessage],
) -> list[tuple[StoredMessage, ...]]:
    groups: list[list[StoredMessage]] = []
    for item in tail:
        msg = item.message
        attaches_to_prev = bool(groups) and (
            isinstance(msg, ToolResultMessage)
            or (isinstance(msg, AssistantMessage) and not msg.tool_calls)
        )
        if attaches_to_prev:
            groups[-1].append(item)
        else:
            groups.append([item])
    return [tuple(grp) for grp in groups]


def _has_assistant(groups: Sequence[tuple[StoredMessage, ...]]) -> bool:
    return any(
        isinstance(item.message, AssistantMessage) for grp in groups for item in grp
    )


def _kept_suffix_tokens(
    context: ModelContext,
    groups: Sequence[tuple[StoredMessage, ...]],
    start_idx: int,
    total_tokens: int,
) -> int:
    kept_msgs = [item.message for grp in groups[start_idx:] for item in grp]
    est_kept = sum(estimate_tokens(message_size(msg)) for msg in kept_msgs)
    if start_idx == 0:
        return max(est_kept, total_tokens)
    prefix_msgs = [
        *([context.compaction.message] if context.compaction else ()),
        *(item.message for grp in groups[:start_idx] for item in grp),
    ]
    prefix_tokens = context_window_tokens(prefix_msgs)
    return max(est_kept, total_tokens - prefix_tokens)


def _has_any_media(messages: Sequence[Message]) -> bool:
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


def _split_drop_rounds(messages: Sequence[Message]) -> list[list[Message]]:
    rounds: list[list[Message]] = []
    cur: list[Message] = []
    seen_assistant = False
    for msg in messages:
        starts_new = bool(cur) and (
            isinstance(msg, UserMessage)
            or (
                isinstance(msg, AssistantMessage)
                and bool(msg.tool_calls)
                and seen_assistant
            )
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
    rounds = _split_drop_rounds(messages)
    if len(rounds) <= 1:
        return None
    drop_n = min(max(1, int(len(rounds) * drop_ratio)), len(rounds) - 1)
    remaining = [msg for round_msgs in rounds[drop_n:] for msg in round_msgs]
    if remaining and not isinstance(remaining[0], UserMessage):
        remaining = [UserMessage.synthetic("[earlier history omitted]"), *remaining]
    return remaining
