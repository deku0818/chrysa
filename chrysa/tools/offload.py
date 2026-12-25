from __future__ import annotations

import asyncio
import posixpath
import re
from abc import ABC, abstractmethod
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


@dataclass(frozen=True)
class OffloadContext:
    tool_name: str
    tool_call_id: str
    session_id: str = ""
    workspace: str = ""
    tool_arguments: dict[str, Any] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)

    def temp_dir(self, *parts: str) -> Path:
        return workspace_temp_dir(self.workspace, *parts)


@runtime_checkable
class OffloadWriter(Protocol):
    """Writes oversized tool outputs to the target execution environment and
    returns the path string accessible to the model's tools.
    """

    async def write(self, content: str, context: OffloadContext, /) -> str: ...


OffloadHandler: TypeAlias = Callable[[str, OffloadContext], Awaitable[str]]
WriterSpec: TypeAlias = OffloadWriter | OffloadHandler | str | Path


@dataclass(frozen=True)
class FileOffloadWriter:
    root_dir: str | Path | None = None
    visible_dir: str | None = None

    def __post_init__(self) -> None:
        if self.root_dir is not None and not isinstance(self.root_dir, Path):
            object.__setattr__(self, "root_dir", Path(self.root_dir))

    def resolve_target(self, context: OffloadContext) -> tuple[Path, str]:
        safe_session = _safe_component(context.session_id, "default")
        safe_tool = _safe_component(context.tool_name, "tool")
        safe_call = _safe_component(context.tool_call_id, uuid4().hex[:8])
        filename = f"{safe_tool}_{safe_call}.txt"
        base_dir = (
            Path(self.root_dir)
            if self.root_dir is not None
            else context.temp_dir("offload")
        )
        host_path = base_dir / safe_session / filename
        visible_path = (
            posixpath.join(self.visible_dir, safe_session, filename)
            if self.visible_dir is not None
            else str(host_path)
        )
        return host_path, visible_path

    async def write(self, content: str, context: OffloadContext) -> str:
        host_path, visible_path = self.resolve_target(context)
        await asyncio.to_thread(_write_utf8, host_path, content)
        return visible_path


class BaseToolOffloader(ABC):
    """Standard abstract base class for oversized tool output offloading strategies."""

    @abstractmethod
    async def offload(
        self,
        result: ToolResult,
        *,
        context: OffloadContext | None = None,
        max_bytes: int | None = None,
    ) -> ToolResult: ...

    async def offload_batch(
        self,
        items: Sequence[tuple[OffloadContext, ToolResult]],
    ) -> list[ToolResult]:
        return [await self.offload(res, context=ctx) for ctx, res in items]


@dataclass(frozen=True)
class ToolOffloader(BaseToolOffloader):
    max_bytes: int = 64_000
    round_max_bytes: int | None = 200_000
    preview_bytes: int = 2_000
    writer: WriterSpec | None = None
    min_result_bytes: int = field(default=MIN_TOOL_RESULT_BYTES, kw_only=True)

    def __post_init__(self) -> None:
        if self.max_bytes <= 0 or self.preview_bytes <= 0 or self.min_result_bytes <= 0:
            raise ValueError(
                "max_bytes, preview_bytes, and min_result_bytes must be > 0"
            )
        if self.round_max_bytes is not None and self.round_max_bytes <= 0:
            raise ValueError("round_max_bytes must be > 0 or None")
        resolved: OffloadWriter | OffloadHandler = (
            FileOffloadWriter()
            if self.writer is None
            else FileOffloadWriter(self.writer)
            if isinstance(self.writer, (str, Path))
            else self.writer
        )
        object.__setattr__(self, "writer", resolved)

    def resolve_limit(
        self,
        result: ToolResult,
        *,
        context: OffloadContext,
        max_bytes: int | None = None,
    ) -> int | None:
        if has_media(result.content):
            return None
        limit = self.max_bytes if max_bytes is None else max_bytes
        if limit <= 0:
            raise ValueError("max_bytes must be > 0")
        return limit

    def format_offloaded(
        self,
        full_text: str,
        *,
        total_bytes: int,
        limit_bytes: int,
        preview_bytes: int,
        path: str,
        context: OffloadContext,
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

    def format_truncated(
        self,
        full_text: str,
        *,
        total_bytes: int,
        limit_bytes: int,
        context: OffloadContext,
    ) -> str:
        orig_lines = full_text.count("\n") + 1
        head_raw = truncate_utf8(full_text, limit_bytes)
        shown_bytes = text_size(head_raw)
        shown_lines = head_raw.count("\n") + 1
        footer = (
            f"\n\n[Output truncated: shown {shown_bytes}/{total_bytes} bytes "
            f"({shown_lines}/{orig_lines} lines), "
            f"remaining {max(total_bytes - shown_bytes, 0)} bytes "
            f"({orig_lines - shown_lines} lines), limit {limit_bytes} bytes]"
        )
        budget = max(limit_bytes - text_size(footer), 1)
        return truncate_utf8(full_text, budget) + footer

    async def offload(
        self,
        result: ToolResult,
        *,
        context: OffloadContext | None = None,
        max_bytes: int | None = None,
    ) -> ToolResult:
        ctx = context or OffloadContext(tool_name="tool", tool_call_id="")
        limit = self.resolve_limit(result, context=ctx, max_bytes=max_bytes)
        if limit is None:
            return result
        if limit <= 0:
            raise ValueError("limit_bytes must be > 0")
        total_bytes = _measure_text_bytes(result)
        if total_bytes <= limit:
            return result

        full_text = "\n".join(
            b.text for b in result.content if isinstance(b, TextBlock)
        )
        path = await _try_write(self.writer, full_text, ctx)  # type: ignore[arg-type]
        if path is not None:
            formatted = self.format_offloaded(
                full_text,
                total_bytes=total_bytes,
                limit_bytes=limit,
                preview_bytes=min(self.preview_bytes, limit),
                path=path,
                context=ctx,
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

        formatted_trunc = self.format_truncated(
            full_text,
            total_bytes=total_bytes,
            limit_bytes=limit,
            context=ctx,
        )
        return ToolResult(
            content=(TextBlock(formatted_trunc),),
            is_error=result.is_error,
            meta={**result.meta, "truncated": True, "original_bytes": total_bytes},
        )

    async def offload_batch(
        self,
        items: Sequence[tuple[OffloadContext, ToolResult]],
    ) -> list[ToolResult]:
        sizes = [
            0 if has_media(res.content) else _measure_text_bytes(res)
            for _, res in items
        ]
        text_count = sum(1 for size in sizes if size > 0)
        round_cap = (
            min(
                self.max_bytes,
                max(self.round_max_bytes // text_count, self.min_result_bytes),
            )
            if (
                self.round_max_bytes is not None
                and text_count > 0
                and sum(sizes) > self.round_max_bytes
            )
            else self.max_bytes
        )
        return [
            await self.offload(res, context=ctx, max_bytes=round_cap)
            for ctx, res in items
        ]


DEFAULT_TOOL_OFFLOADER = ToolOffloader()

_SAFE_COMPONENT_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _measure_text_bytes(result: ToolResult) -> int:
    blocks = [b.text for b in result.content if isinstance(b, TextBlock)]
    return sum(text_size(t) for t in blocks) + (len(blocks) - 1) if blocks else 0


async def _try_write(
    writer: OffloadWriter | OffloadHandler, content: str, ctx: OffloadContext
) -> str | None:
    try:
        raw = (
            await writer.write(content, ctx)
            if isinstance(writer, OffloadWriter)
            else await writer(content, ctx)
        )
    except Exception:
        return None
    return (raw.strip() or None) if isinstance(raw, str) else None


def _write_utf8(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _safe_component(value: str, fallback: str) -> str:
    cleaned = _SAFE_COMPONENT_RE.sub("_", value).strip("._")
    return cleaned or fallback


def _tail_utf8(text: str, max_bytes: int) -> str:
    return (
        text[-max_bytes:].encode("utf-8")[-max_bytes:].decode("utf-8", errors="ignore")
    )
