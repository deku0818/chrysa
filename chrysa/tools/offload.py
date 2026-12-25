from __future__ import annotations

import asyncio
import posixpath
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, TypeAlias, runtime_checkable
from uuid import uuid4

from chrysa.tools.base import ToolResult
from chrysa.types.messages import TextBlock, has_media
from chrysa.types.paths import workspace_temp_dir
from chrysa.types.sizing import text_size, truncate_utf8

MIN_TOOL_RESULT_BYTES = 4096
_SAFE_COMPONENT_RE = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass(frozen=True)
class OffloadContext:
    tool_name: str
    tool_call_id: str
    session_id: str = ""
    workspace: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)

    def temp_dir(self, *parts: str) -> Path:
        return workspace_temp_dir(self.workspace, *parts)


@runtime_checkable
class OffloadWriter(Protocol):
    """Writes oversized tool outputs to the target execution environment and
    returns the path string accessible to the model's tools.
    """

    async def write(self, content: str, ctx: OffloadContext) -> str: ...


OffloadFn: TypeAlias = Callable[[str, OffloadContext], Awaitable[str]]


@dataclass(frozen=True)
class FileOffloadWriter:
    root_dir: str | Path | None = None
    visible_dir: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.root_dir, str):
            object.__setattr__(self, "root_dir", Path(self.root_dir))

    async def write(self, content: str, ctx: OffloadContext) -> str:
        safe_session = _safe_component(ctx.session_id, "default")
        safe_tool = _safe_component(ctx.tool_name, "tool")
        safe_call = _safe_component(ctx.tool_call_id, uuid4().hex[:8])
        filename = f"{safe_tool}_{safe_call}.txt"
        base_dir = (
            Path(self.root_dir)
            if self.root_dir is not None
            else ctx.temp_dir("offload")
        )
        host_path = base_dir / safe_session / filename
        await asyncio.to_thread(_write_utf8, host_path, content)
        if self.visible_dir is not None:
            return posixpath.join(self.visible_dir, safe_session, filename)
        return str(host_path)


WriterSpec: TypeAlias = OffloadWriter | OffloadFn | str | Path


@dataclass(frozen=True)
class ToolOffloader:
    max_bytes: int = 64_000
    round_max_bytes: int | None = 200_000
    preview_bytes: int = 2_000
    writer: WriterSpec = field(default_factory=FileOffloadWriter)

    def __post_init__(self) -> None:
        if self.max_bytes <= 0:
            raise ValueError("max_bytes must be > 0")
        if self.round_max_bytes is not None and self.round_max_bytes <= 0:
            raise ValueError("round_max_bytes must be > 0 or None")
        if self.preview_bytes <= 0:
            raise ValueError("preview_bytes must be > 0")
        if isinstance(self.writer, (str, Path)):
            object.__setattr__(self, "writer", FileOffloadWriter(self.writer))

    async def offload(
        self,
        result: ToolResult,
        *,
        ctx: OffloadContext | None = None,
        max_bytes: int | None = None,
    ) -> ToolResult:
        cap = self.max_bytes if max_bytes is None else max_bytes
        if cap <= 0:
            raise ValueError("max_bytes must be > 0")
        if has_media(result.content):
            return result

        total_bytes = _result_text_bytes(result)
        if total_bytes <= cap:
            return result

        full_text = "\n".join(
            b.text for b in result.content if isinstance(b, TextBlock)
        )
        call_ctx = ctx or OffloadContext(tool_name="tool", tool_call_id="")
        path = await _try_write(self.writer, full_text, call_ctx)
        if path is not None:
            formatted = _format_offloaded(
                full_text,
                total_bytes=total_bytes,
                limit_bytes=cap,
                preview_bytes=min(self.preview_bytes, cap),
                path=path,
            )
            return ToolResult(
                content=(TextBlock(formatted),),
                is_error=result.is_error,
                meta={
                    **result.meta,
                    "offloaded": True,
                    "offloaded_path": path,
                    "original_bytes": total_bytes,
                },
            )

        return ToolResult(
            content=(TextBlock(_format_truncated(full_text, cap)),),
            is_error=result.is_error,
            meta={**result.meta, "truncated": True, "original_bytes": total_bytes},
        )

    async def offload_batch(
        self,
        items: Sequence[tuple[OffloadContext, ToolResult]],
        *,
        min_bytes: int = MIN_TOOL_RESULT_BYTES,
    ) -> list[ToolResult]:
        text_sizes = [
            0 if has_media(res.content) else _result_text_bytes(res) for _, res in items
        ]
        text_count = sum(1 for size in text_sizes if size > 0)
        effective_cap = self.max_bytes
        if (
            self.round_max_bytes is not None
            and text_count > 0
            and sum(text_sizes) > self.round_max_bytes
        ):
            effective_cap = min(
                effective_cap, max(self.round_max_bytes // text_count, min_bytes)
            )

        return [
            res
            if size <= effective_cap
            else await self.offload(res, ctx=ctx, max_bytes=effective_cap)
            for (ctx, res), size in zip(items, text_sizes, strict=True)
        ]


DEFAULT_TOOL_OFFLOADER = ToolOffloader()


async def _try_write(
    writer: WriterSpec, content: str, ctx: OffloadContext
) -> str | None:
    resolved = FileOffloadWriter(writer) if isinstance(writer, (str, Path)) else writer
    try:
        raw = (
            await resolved.write(content, ctx)
            if isinstance(resolved, OffloadWriter)
            else await resolved(content, ctx)
        )
    except Exception:
        return None
    cleaned = raw.strip() if isinstance(raw, str) else ""
    return cleaned or None


def _write_utf8(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _safe_component(value: str, fallback: str) -> str:
    cleaned = _SAFE_COMPONENT_RE.sub("_", value).strip("._")
    return cleaned or fallback


def _result_text_bytes(result: ToolResult) -> int:
    return sum(text_size(b.text) for b in result.content if isinstance(b, TextBlock))


def _tail_utf8(text: str, max_bytes: int) -> str:
    return (
        text[-max_bytes:].encode("utf-8")[-max_bytes:].decode("utf-8", errors="ignore")
    )


def _format_offloaded(
    full_text: str,
    *,
    total_bytes: int,
    limit_bytes: int,
    preview_bytes: int,
    path: str,
) -> str:
    total_lines = full_text.count("\n") + 1
    head_budget = max(preview_bytes // 2, 1)
    tail_budget = max(preview_bytes - head_budget, 1)

    head = truncate_utf8(full_text, head_budget)
    if len(head) < len(full_text) and (cut := head.rsplit("\n", 1)[0]).strip():
        head = cut

    stripped_tail_src = full_text.rstrip("\n") or full_text
    tail = _tail_utf8(stripped_tail_src, tail_budget)
    if (
        len(tail) < len(stripped_tail_src)
        and "\n" in tail
        and (cut := tail.split("\n", 1)[1]).strip()
    ):
        tail = cut

    body = (
        full_text
        if len(head) + len(tail) >= len(full_text)
        else f"{head}\n... [middle omitted] ...\n{tail}"
    )
    return (
        f"[Output offloaded: {total_bytes} bytes ({total_lines} lines) "
        f"exceeded limit {limit_bytes} bytes. Full output saved to: {path}]\n"
        f"Preview (head & tail, {preview_bytes} bytes budget):\n"
        f"---\n"
        f"{body}\n"
        f"---"
    )


def _format_truncated(full_text: str, max_bytes: int) -> str:
    orig_bytes = text_size(full_text)
    orig_lines = full_text.count("\n") + 1
    head_raw = truncate_utf8(full_text, max_bytes)
    shown_bytes = text_size(head_raw)
    shown_lines = head_raw.count("\n") + 1
    footer = (
        f"\n\n[Output truncated: shown {shown_bytes}/{orig_bytes} bytes "
        f"({shown_lines}/{orig_lines} lines), "
        f"remaining {orig_bytes - shown_bytes} bytes "
        f"({orig_lines - shown_lines} lines), limit {max_bytes} bytes]"
    )
    budget = max(max_bytes - text_size(footer), 1)
    return truncate_utf8(full_text, budget) + footer
