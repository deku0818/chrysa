from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from chrysa.tools.base import ToolResult
from chrysa.types.messages import DocumentBlock, ImageBlock, TextBlock
from chrysa.types.sizing import text_size, truncate_text_to_max_bytes

MIN_TOOL_RESULT_BYTES = 4096


@runtime_checkable
class OverflowSink(Protocol):
    """Optional sink for offloading oversized tool outputs.

    Returns the full replacement text to feed back to the model (for example a
    path reference and a short preview). If ``save`` raises an exception,
    truncation falls back cleanly to plain byte truncation.
    """

    async def save(
        self,
        *,
        tool_name: str,
        tool_call_id: str,
        content: str,
        max_bytes: int,
    ) -> str: ...


def _has_multimodal(result: ToolResult) -> bool:
    return any(isinstance(b, (ImageBlock, DocumentBlock)) for b in result.content)


def _format_truncated(full_text: str, max_bytes: int) -> str:
    orig_bytes = text_size(full_text)
    orig_lines = full_text.count("\n") + 1
    head_raw = truncate_text_to_max_bytes(full_text, max_bytes)
    shown_bytes = text_size(head_raw)
    shown_lines = head_raw.count("\n") + 1
    footer = (
        f"\n\n[Output truncated: shown {shown_bytes}/{orig_bytes} bytes "
        f"({shown_lines}/{orig_lines} lines), "
        f"remaining {orig_bytes - shown_bytes} bytes "
        f"({orig_lines - shown_lines} lines), limit {max_bytes} bytes]"
    )
    budget = max(max_bytes - text_size(footer), 1)
    head = truncate_text_to_max_bytes(full_text, budget)
    return head + footer


async def truncate_tool_result(
    result: ToolResult,
    *,
    max_bytes: int,
    sink: OverflowSink | None = None,
    tool_name: str = "",
    tool_call_id: str = "",
) -> ToolResult:
    if max_bytes <= 0 or _has_multimodal(result):
        return result

    total_bytes = sum(
        text_size(b.text) for b in result.content if isinstance(b, TextBlock)
    )
    if total_bytes <= max_bytes:
        return result

    full_text = "\n".join(b.text for b in result.content if isinstance(b, TextBlock))

    replacement: str | None = None
    if sink is not None:
        try:
            replacement = await sink.save(
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                content=full_text,
                max_bytes=max_bytes,
            )
        except Exception:
            replacement = None

    if not replacement:
        replacement = _format_truncated(full_text, max_bytes)

    return ToolResult(
        content=(TextBlock(replacement),),
        is_error=result.is_error,
        meta={**result.meta, "truncated": True, "original_bytes": total_bytes},
    )


async def truncate_tool_batch(
    items: Sequence[tuple[str, str, ToolResult]],
    *,
    tool_max_bytes: int,
    round_max_bytes: int | None = None,
    min_bytes: int = MIN_TOOL_RESULT_BYTES,
    sink: OverflowSink | None = None,
) -> list[ToolResult]:
    """Truncate a batch of ``(tool_name, tool_call_id, ToolResult)`` entries.

    Enforces ``tool_max_bytes`` per result and tightens to a fair share
    ``max(round_max_bytes // N, min_bytes)`` when total text bytes across the
    batch exceed ``round_max_bytes``. Multimodal results are left untouched.
    """
    if tool_max_bytes <= 0:
        return [res for _, _, res in items]

    text_sizes: list[int] = [
        0
        if _has_multimodal(res)
        else sum(text_size(b.text) for b in res.content if isinstance(b, TextBlock))
        for _, _, res in items
    ]
    text_count = sum(1 for sz in text_sizes if sz > 0)
    effective_cap = tool_max_bytes
    if (
        round_max_bytes is not None
        and round_max_bytes > 0
        and text_count > 0
        and sum(text_sizes) > round_max_bytes
    ):
        effective_cap = min(
            effective_cap, max(round_max_bytes // text_count, min_bytes)
        )

    out: list[ToolResult] = []
    for (name, call_id, res), sz in zip(items, text_sizes, strict=True):
        if sz <= effective_cap:
            out.append(res)
        else:
            out.append(
                await truncate_tool_result(
                    res,
                    max_bytes=effective_cap,
                    sink=sink,
                    tool_name=name,
                    tool_call_id=call_id,
                )
            )
    return out
