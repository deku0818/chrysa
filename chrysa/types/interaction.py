from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

InteractionStage: TypeAlias = Literal["authorize", "tool"]

APPROVE_DECISIONS = frozenset({"approve", "allow"})


def new_interaction_id() -> str:
    return f"int_{uuid.uuid4().hex}"


@dataclass(frozen=True)
class InteractionRequest:
    kind: str
    payload: dict[str, Any] = field(default_factory=dict)
    interaction_id: str = field(default_factory=new_interaction_id)


@dataclass(frozen=True)
class PendingInteraction:
    """An InteractionRequest bound by the runner to the tool call(s) and stage it suspends."""

    request: InteractionRequest
    tool_call_id: str
    stage: InteractionStage
    created_at: float = field(default_factory=time.time)
    tool_call_ids: tuple[str, ...] = ()

    @property
    def interaction_id(self) -> str:
        return self.request.interaction_id

    @property
    def target_call_ids(self) -> tuple[str, ...]:
        return self.tool_call_ids or ((self.tool_call_id,) if self.tool_call_id else ())


@dataclass(frozen=True)
class InteractionResponse:
    interaction_id: str
    decision: str
    data: dict[str, Any] = field(default_factory=dict)
    stop: bool = False

    @property
    def approved(self) -> bool:
        return self.decision in APPROVE_DECISIONS


@dataclass(frozen=True)
class PauseSignal:
    pending: PendingInteraction
