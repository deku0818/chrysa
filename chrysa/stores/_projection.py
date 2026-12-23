from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, TypeAlias

from chrysa.types.messages import (
    AssistantMessage,
    DocumentBlock,
    ImageBlock,
    UserMessage,
    is_real_user_turn,
    text_content,
)

if TYPE_CHECKING:
    from chrysa.stores.base import SessionRecord, StoredMessage

SearchScope: TypeAlias = Literal["title", "input", "output"]
MessageIndexKind: TypeAlias = Literal["input", "output"]
ALL_SEARCH_SCOPES: frozenset[SearchScope] = frozenset({"title", "input", "output"})


@dataclass(frozen=True)
class TurnSummary:
    turn_index: int
    user_seq: int
    end_seq: int
    created_at: float
    input_preview: str = ""
    output_preview: str = ""
    assistant_seq: int | None = None
    has_image: bool = False
    has_document: bool = False


@dataclass(frozen=True)
class SearchHit:
    session_id: str
    scope: SearchScope
    snippet: str
    session_title: str = ""
    workspace: str = ""
    seq: int | None = None
    turn_seq: int | None = None
    created_at: float = 0.0


@dataclass(frozen=True)
class ProjectedMessage:
    seq: int
    turn_seq: int | None
    kind: MessageIndexKind
    created_at: float
    text: str
    has_image: bool = False
    has_document: bool = False


def needs_initial_turn_seq(rows: Sequence[StoredMessage]) -> bool:
    for item in rows:
        if is_real_user_turn(item.message):
            return False
        if (
            isinstance(item.message, AssistantMessage)
            and text_content(item.message).strip()
        ):
            return True
    return False


def project_messages(
    rows: Iterable[StoredMessage], initial_turn_seq: int | None = None
) -> list[ProjectedMessage]:
    out: list[ProjectedMessage] = []
    turn_seq = initial_turn_seq
    for stored in rows:
        msg = stored.message
        if is_real_user_turn(msg):
            assert isinstance(msg, UserMessage)
            turn_seq = stored.seq
            out.append(
                ProjectedMessage(
                    seq=stored.seq,
                    turn_seq=stored.seq,
                    kind="input",
                    created_at=stored.created_at,
                    text=text_content(msg, include_injected=False),
                    has_image=any(isinstance(b, ImageBlock) for b in msg.content),
                    has_document=any(isinstance(b, DocumentBlock) for b in msg.content),
                )
            )
        elif isinstance(msg, AssistantMessage) and (body := text_content(msg)).strip():
            out.append(
                ProjectedMessage(
                    seq=stored.seq,
                    turn_seq=turn_seq,
                    kind="output",
                    created_at=stored.created_at,
                    text=body,
                )
            )
    return out


def build_turns(
    entries: Iterable[ProjectedMessage], *, max_seq: int, preview_chars: int
) -> list[TurnSummary]:
    if preview_chars <= 0:
        raise ValueError("preview_chars must be > 0")
    turns: list[TurnSummary] = []
    for entry in entries:
        if entry.kind == "input":
            if turns:
                turns[-1] = replace(turns[-1], end_seq=entry.seq - 1)
            turns.append(
                TurnSummary(
                    turn_index=len(turns) + 1,
                    user_seq=entry.seq,
                    end_seq=entry.seq,
                    created_at=entry.created_at,
                    input_preview=collapse_whitespace(entry.text)[:preview_chars],
                    has_image=entry.has_image,
                    has_document=entry.has_document,
                )
            )
        elif turns and entry.text.strip():
            turns[-1] = replace(
                turns[-1],
                output_preview=collapse_whitespace(entry.text)[:preview_chars],
                assistant_seq=entry.seq,
            )
    if turns:
        turns[-1] = replace(turns[-1], end_seq=max(turns[-1].user_seq, max_seq))
    return turns


def normalize_search_args(
    query: str,
    *,
    scopes: Collection[SearchScope],
    per_session_limit: int | None,
    snippet_chars: int,
    limit: int,
    offset: int,
) -> tuple[str, frozenset[SearchScope]] | None:
    if limit < 1 or offset < 0 or snippet_chars < 1:
        raise ValueError("limit >= 1, offset >= 0, and snippet_chars >= 1 are required")
    if per_session_limit is not None and per_session_limit < 1:
        raise ValueError("per_session_limit must be >= 1")
    scope_set = frozenset(scopes)
    if invalid := scope_set - ALL_SEARCH_SCOPES:
        raise ValueError(f"Unsupported search scopes: {sorted(invalid)!r}")
    needle = query.strip()
    return (needle, scope_set) if needle and scope_set else None


def compile_literal_pattern(needle: str) -> re.Pattern[str]:
    return re.compile(re.escape(needle), re.IGNORECASE)


def build_snippet(
    text: str, pattern: re.Pattern[str], snippet_chars: int
) -> str | None:
    match = pattern.search(text)
    if match is None:
        return None
    start, end = match.span()
    hit = collapse_whitespace(text[start:end])
    if len(hit) >= snippet_chars:
        return hit[:snippet_chars]

    prefix = collapse_whitespace(text[:start])
    suffix = collapse_whitespace(text[end:])
    left = f"{prefix} " if prefix and text[start - 1].isspace() else prefix
    right = f" {suffix}" if suffix and text[end].isspace() else suffix

    budget = snippet_chars - len(hit)
    left_keep, right_keep = split_window(len(left), len(right), budget, budget // 2)
    kept_left = left[-left_keep:] if left_keep else ""
    return f"{kept_left}{hit}{right[:right_keep]}".strip()


def collect_session_hits(
    session: SessionRecord,
    entries: Sequence[ProjectedMessage],
    *,
    pattern: re.Pattern[str],
    scopes: frozenset[SearchScope],
    per_session_limit: int | None,
    snippet_chars: int,
) -> list[SearchHit]:
    hits: list[SearchHit] = []
    if (
        "title" in scopes
        and session.title
        and (snippet := build_snippet(session.title, pattern, snippet_chars))
        is not None
    ):
        hits.append(
            SearchHit(
                session_id=session.session_id,
                scope="title",
                snippet=snippet,
                session_title=session.title,
                workspace=session.workspace,
                created_at=session.updated_at,
            )
        )
        if per_session_limit is not None and len(hits) >= per_session_limit:
            return hits

    msg_scopes = scopes & {"input", "output"}
    for entry in reversed(entries) if msg_scopes else ():
        if entry.kind not in msg_scopes or not entry.text:
            continue
        snippet = build_snippet(entry.text, pattern, snippet_chars)
        if snippet is None:
            continue
        hits.append(
            SearchHit(
                session_id=session.session_id,
                scope=entry.kind,
                snippet=snippet,
                session_title=session.title,
                workspace=session.workspace,
                seq=entry.seq,
                turn_seq=entry.turn_seq,
                created_at=entry.created_at,
            )
        )
        if per_session_limit is not None and len(hits) >= per_session_limit:
            break
    return hits


def collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def split_window(
    left_len: int, right_len: int, total: int, left_target: int
) -> tuple[int, int]:
    left_keep = min(left_len, left_target)
    right_keep = min(right_len, total - left_keep)
    return min(left_len, total - right_keep), right_keep
