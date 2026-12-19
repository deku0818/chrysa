from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from chrysa.compact.base import BaseCompactor
from chrysa.llm.base import BaseModelClient, ModelRequest, PromptTooLongError
from chrysa.stores.base import ActiveContext, CompactionRecord
from chrysa.types.messages import (
    AssistantMessage,
    ContentBlock,
    DocumentBlock,
    ImageBlock,
    Message,
    TextBlock,
    ToolResultMessage,
    UserMessage,
    is_real_user_turn,
    text_content,
)
from chrysa.types.sizing import context_window_tokens
from chrysa.types.xml import COMPACT_TAG, wrap_tag

DEFAULT_COMPACT_PROMPT = (
    "Compact the conversation above concisely while preserving key facts, "
    "decisions, file paths, identifiers, and unfinished tasks so work can "
    "continue seamlessly without losing context."
)


def _find_split_index(
    messages: Sequence[Message], *, keep_recent: int, force: bool
) -> int:
    n = len(messages)
    if n <= 1:
        return 0

    target = max(1, n - keep_recent)
    if not force:
        last_user_idx = next(
            (i for i in range(n - 1, -1, -1) if is_real_user_turn(messages[i])),
            n,
        )
        target = min(target, last_user_idx)

    # Never split in the middle of a tool_call / tool_result exchange.
    while target > 0 and isinstance(messages[target], ToolResultMessage):
        target -= 1
    if (
        target > 0
        and isinstance(messages[target - 1], AssistantMessage)
        and messages[target - 1].tool_calls
    ):
        target -= 1

    if target == 0 and force and n > 1:
        candidate = n - 1
        while candidate > 0 and isinstance(messages[candidate], ToolResultMessage):
            candidate -= 1
        target = candidate
    return target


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
    for m in messages:
        if isinstance(m, AssistantMessage) and cur:
            rounds.append(cur)
            cur = [m]
        else:
            cur.append(m)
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
    return [m for grp in rounds[drop_n:] for m in grp]


class ThresholdCompactor(BaseCompactor):
    """Compacts older conversation prefix by reusing the main loop's exact model
    and request prefix (system, tools, cache_control, provider options).

    First attempt preserves original media bytes to keep prefix caches warm. If
    compaction itself hits PromptTooLongError, it degrades in two stages:
    1. Strip image/document blocks to placeholders (once).
    2. Drop head API rounds by ``drop_ratio`` up to ``ptl_retries`` times.
    """

    def __init__(
        self,
        *,
        token_threshold: int = 80_000,
        keep_recent: int = 6,
        ptl_retries: int = 3,
        drop_ratio: float = 0.25,
        compact_prompt: str = DEFAULT_COMPACT_PROMPT,
    ) -> None:
        self.token_threshold = token_threshold
        self.keep_recent = keep_recent
        self.ptl_retries = ptl_retries
        self.drop_ratio = drop_ratio
        self.compact_prompt = compact_prompt

    def should_compact(
        self,
        active_messages: Sequence[Message],
        *,
        force: bool = False,
    ) -> bool:
        if len(active_messages) <= 1:
            return False
        if force:
            return True
        return context_window_tokens(active_messages) >= self.token_threshold

    async def compact(
        self,
        active: ActiveContext,
        *,
        model: BaseModelClient,
        base_request: ModelRequest,
        force: bool = False,
    ) -> CompactionRecord | None:
        raw_messages = [item.message for item in active.tail]
        split_idx = _find_split_index(
            raw_messages, keep_recent=self.keep_recent, force=force
        )
        if split_idx <= 0:
            return None

        work: list[Message] = [
            *([active.compaction.message] if active.compaction is not None else []),
            *raw_messages[:split_idx],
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
            up_to_seq=active.tail[split_idx - 1].seq,
            anchor_seq=active.tail[-1].seq,
            message=UserMessage.synthetic(wrap_tag(COMPACT_TAG, compact_text)),
        )
