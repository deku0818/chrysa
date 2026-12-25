from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Literal, Protocol, TypeAlias, assert_never, runtime_checkable

from chrysa.tools.base import ToolContext
from chrysa.types.interaction import InteractionRequest
from chrysa.types.messages import ToolCall

PolicyAction: TypeAlias = Literal["allow", "ask", "deny"]


@dataclass(frozen=True)
class Allow:
    pass


@dataclass(frozen=True)
class Deny:
    reason: str = ""


@dataclass(frozen=True)
class Ask:
    request: InteractionRequest


PolicyDecision: TypeAlias = Allow | Deny | Ask


@runtime_checkable
class ToolPolicy(Protocol):
    async def check(
        self, call: ToolCall, context: ToolContext, /
    ) -> PolicyDecision: ...


class BaseToolPolicy(ABC):
    """Standard abstract base class for tool execution and approval policies."""

    @abstractmethod
    async def check(self, call: ToolCall, context: ToolContext) -> PolicyDecision: ...

    def approval_request(
        self, call: ToolCall, context: ToolContext
    ) -> InteractionRequest:
        return build_approval_request((call,))

    def deny_reason(self, call: ToolCall, context: ToolContext) -> str:
        return f"Tool '{call.name}' denied by policy."


class AllowAllPolicy(BaseToolPolicy):
    async def check(self, call: ToolCall, context: ToolContext) -> PolicyDecision:
        return Allow()


@dataclass(frozen=True, kw_only=True)
class RulePolicy(BaseToolPolicy):
    """Declarative rule-based tool policy with ``deny > ask > allow > default`` precedence."""

    allow: str | Iterable[str] = ()
    ask: str | Iterable[str] = ()
    deny: str | Iterable[str] = ()
    default: PolicyAction = "ask"

    def __post_init__(self) -> None:
        if self.default not in _VALID_ACTIONS:
            raise ValueError(f"Unsupported policy action: {self.default!r}")
        for name in ("allow", "ask", "deny"):
            object.__setattr__(self, name, _normalize_patterns(getattr(self, name)))

    def match_action(self, call: ToolCall, context: ToolContext) -> PolicyAction:
        if _matches_any(call.name, self.deny):
            return "deny"
        if _matches_any(call.name, self.ask):
            return "ask"
        if _matches_any(call.name, self.allow):
            return "allow"
        return self.default

    async def check(self, call: ToolCall, context: ToolContext) -> PolicyDecision:
        match self.match_action(call, context):
            case "allow":
                return Allow()
            case "deny":
                return Deny(self.deny_reason(call, context))
            case "ask":
                return Ask(self.approval_request(call, context))
            case _ as unreachable:
                assert_never(unreachable)


DEFAULT_TOOL_POLICY = AllowAllPolicy()


def build_approval_request(calls: Sequence[ToolCall]) -> InteractionRequest:
    return InteractionRequest(
        kind="tool_approval",
        payload={
            "tool_calls": [
                {"id": c.id, "name": c.name, "arguments": c.arguments} for c in calls
            ],
        },
    )


_VALID_ACTIONS: frozenset[str] = frozenset({"allow", "ask", "deny"})


def _normalize_patterns(patterns: str | Iterable[str]) -> tuple[str, ...]:
    if isinstance(patterns, str):
        return (patterns,) if patterns else ()
    return tuple(p for p in patterns if p)


def _matches_any(name: str, patterns: Iterable[str]) -> bool:
    return any(name == pat or fnmatchcase(name, pat) for pat in patterns)
