from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, TypeAlias, get_type_hints, overload, runtime_checkable

from jsonschema import Draft202012Validator, SchemaError
from pydantic import BaseModel, create_model

from chrysa.types.interaction import (
    InteractionRequest,
    InteractionResponse,
    PauseSignal,
)
from chrysa.types.messages import ContentBlock, TextBlock, ToolSpec
from chrysa.types.paths import workspace_temp_dir

InteractionRequester: TypeAlias = Callable[
    [InteractionRequest], Awaitable[InteractionResponse | PauseSignal]
]


@dataclass(frozen=True)
class ToolContext:
    session_id: str = ""
    tool_call_id: str = ""
    workspace: str = ""
    tool_arguments: dict[str, Any] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)
    request_interaction: InteractionRequester | None = None

    def temp_dir(self, *parts: str) -> Path:
        return workspace_temp_dir(self.workspace, *parts)


@dataclass(frozen=True)
class ToolResult:
    content: tuple[ContentBlock, ...] = ()
    is_error: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def text(
        cls, value: str, *, is_error: bool = False, meta: dict[str, Any] | None = None
    ) -> ToolResult:
        return cls(
            content=(TextBlock(value),) if value else (),
            is_error=is_error,
            meta=dict(meta or {}),
        )

    @classmethod
    def error(cls, message: str, *, meta: dict[str, Any] | None = None) -> ToolResult:
        return cls.text(message, is_error=True, meta=meta)

    @classmethod
    def from_value(cls, value: Any) -> ToolResult:
        if isinstance(value, ToolResult):
            return value
        if isinstance(value, str):
            return cls.text(value)
        if isinstance(value, ContentBlock):
            return cls(content=(value,))
        if isinstance(value, Sequence) and all(
            isinstance(x, ContentBlock) for x in value
        ):
            return cls(content=tuple(value))
        if value is None:
            return cls()
        return cls.text(json.dumps(value, ensure_ascii=False, default=str))


ToolHandler: TypeAlias = Callable[[dict[str, Any], ToolContext], Awaitable[ToolResult]]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    validate_arguments: bool = True
    timeout: float | None = None

    def __post_init__(self) -> None:
        if self.timeout is not None and self.timeout <= 0:
            raise ValueError("Tool timeout must be > 0 or None")

    def to_spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=self.parameters,
        )

    async def execute(
        self, arguments: dict[str, Any], context: ToolContext | None = None
    ) -> ToolResult:
        ctx = context or ToolContext()
        if (
            self.validate_arguments
            and self.parameters
            and (err := _validate_arguments(arguments, self.parameters)) is not None
        ):
            return ToolResult.error(f"Invalid arguments for '{self.name}': {err}")
        try:
            async with asyncio.timeout(self.timeout) as cm:
                return await self.handler(arguments, ctx)
        except Exception as exc:
            if isinstance(exc, TimeoutError) and cm.expired():
                return ToolResult.error(
                    f"Tool '{self.name}' timed out after {self.timeout:g}s"
                )
            return ToolResult.error(f"Tool '{self.name}' failed: {exc}")


@runtime_checkable
class ToolProvider(Protocol):
    async def get_tools(self, names: Sequence[str] | None = None) -> Sequence[Tool]: ...


@overload
def tool(func: Callable[..., Any]) -> Tool: ...


@overload
def tool(
    *,
    name: str | None = None,
    description: str | None = None,
    schema: type[BaseModel] | dict[str, Any] | None = None,
    validate_arguments: bool = True,
    timeout: float | None = None,
) -> Callable[[Callable[..., Any]], Tool]: ...


def tool(
    func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    schema: type[BaseModel] | dict[str, Any] | None = None,
    validate_arguments: bool = True,
    timeout: float | None = None,
) -> Tool | Callable[[Callable[..., Any]], Tool]:
    """Decorator turning a sync or async Python function into a Chrysa Tool.

    If a parameter is annotated as ``ToolContext`` (works cleanly with
    ``from __future__ import annotations``), it is injected automatically at
    call time and excluded from the LLM JSON Schema.
    """

    def decorator(target: Callable[..., Any]) -> Tool:
        tool_name = name or target.__name__
        tool_desc = inspect.cleandoc(
            description if description is not None else (target.__doc__ or "")
        )
        ctx_param, fields = _inspect_tool_signature(target)
        resolved_schema, schema_model = _resolve_tool_schema(
            target.__name__, fields, schema
        )
        is_async = inspect.iscoroutinefunction(target)

        async def _handler(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
            if schema_model is not None:
                parsed = schema_model.model_validate(args)
                call_kwargs = {k: getattr(parsed, k) for k in schema_model.model_fields}
            else:
                call_kwargs = dict(args)
            if ctx_param is not None:
                call_kwargs[ctx_param] = ctx
            out = (
                await target(**call_kwargs)
                if is_async
                else await asyncio.to_thread(target, **call_kwargs)
            )
            return ToolResult.from_value(out)

        return Tool(
            name=tool_name,
            description=tool_desc,
            parameters=resolved_schema,
            handler=_handler,
            validate_arguments=validate_arguments,
            timeout=timeout,
        )

    return decorator(func) if func is not None else decorator


def _validate_arguments(
    arguments: dict[str, Any], schema: dict[str, Any]
) -> str | None:
    try:
        errors = list(Draft202012Validator(schema).iter_errors(arguments))
    except SchemaError:
        return None
    if not errors:
        return None
    return "; ".join(
        f"{'/'.join(map(str, err.absolute_path)) or '<root>'}: {err.message}"
        for err in errors[:5]
    )


def _is_tool_context_param(param: inspect.Parameter, resolved_ann: Any) -> bool:
    if resolved_ann is ToolContext:
        return True
    ann = param.annotation
    return (
        isinstance(ann, str)
        and ann.split("|")[0].strip().rsplit(".", 1)[-1] == "ToolContext"
    )


def _inspect_tool_signature(
    fn: Callable[..., Any],
) -> tuple[str | None, dict[str, Any]]:
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn, include_extras=True)
    except Exception:
        hints = {}

    ctx_param_name: str | None = None
    model_fields: dict[str, Any] = {}
    for pname, param in sig.parameters.items():
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        resolved = hints.get(pname, param.annotation)
        if _is_tool_context_param(param, resolved):
            ctx_param_name = pname
            continue
        field_type = Any if resolved is inspect.Parameter.empty else resolved
        default = ... if param.default is inspect.Parameter.empty else param.default
        model_fields[pname] = (field_type, default)
    return ctx_param_name, model_fields


def _resolve_tool_schema(
    func_name: str,
    model_fields: dict[str, Any],
    schema: type[BaseModel] | dict[str, Any] | None,
) -> tuple[dict[str, Any], type[BaseModel] | None]:
    if isinstance(schema, dict):
        return dict(schema), None
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return schema.model_json_schema(), schema
    if not model_fields:
        return {"type": "object", "properties": {}}, None

    dyn_model = create_model(f"{func_name}_Args", **model_fields)
    json_schema = dyn_model.model_json_schema()
    json_schema.pop("title", None)
    return json_schema, dyn_model
