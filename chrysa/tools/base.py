from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, get_type_hints, overload, runtime_checkable

from jsonschema import Draft202012Validator, SchemaError
from pydantic import BaseModel, create_model

from chrysa.llm.base import ToolSpec
from chrysa.types.interaction import (
    InteractionRequest,
    InteractionResponse,
    PauseSignal,
)
from chrysa.types.messages import ContentBlock, TextBlock

InteractionRequester = Callable[
    [InteractionRequest], Awaitable[InteractionResponse | PauseSignal]
]


@dataclass(frozen=True)
class ToolContext:
    session_id: str = ""
    tool_call_id: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)
    request_interaction: InteractionRequester | None = None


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
            meta=dict(meta) if meta else {},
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


ToolHandler = Callable[[dict[str, Any], ToolContext], Awaitable[ToolResult]]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    validate_args: bool = True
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
        self, arguments: dict[str, Any], ctx: ToolContext | None = None
    ) -> ToolResult:
        call_ctx = ctx or ToolContext()
        if self.validate_args and self.parameters:
            err = _validate_arguments(arguments, self.parameters)
            if err is not None:
                return ToolResult.error(f"Invalid arguments for '{self.name}': {err}")
        try:
            async with asyncio.timeout(self.timeout) as cm:
                return await self.handler(arguments, call_ctx)
        except Exception as exc:
            if isinstance(exc, TimeoutError) and cm.expired():
                return ToolResult.error(
                    f"Tool '{self.name}' timed out after {self.timeout:g}s"
                )
            return ToolResult.error(f"Tool '{self.name}' failed: {exc}")


@runtime_checkable
class ToolProvider(Protocol):
    async def get_tools(self, names: Sequence[str] | None = None) -> Sequence[Tool]: ...


def _validate_arguments(
    arguments: dict[str, Any], schema: dict[str, Any]
) -> str | None:
    try:
        validator = Draft202012Validator(schema)
        errors = list(validator.iter_errors(arguments))
    except SchemaError:
        return None
    if not errors:
        return None
    formatted = []
    for err in errors[:5]:
        path = "/".join(str(p) for p in err.absolute_path) or "<root>"
        formatted.append(f"{path}: {err.message}")
    return "; ".join(formatted)


def _is_tool_context_param(param: inspect.Parameter, resolved_ann: Any) -> bool:
    if resolved_ann is ToolContext:
        return True
    ann = param.annotation
    if isinstance(ann, str):
        base = ann.split("|")[0].strip().rsplit(".", 1)[-1]
        if base == "ToolContext":
            return True
    return False


def _infer_schema(
    fn: Callable[..., Any],
    args_schema: type[BaseModel] | dict[str, Any] | None,
) -> tuple[dict[str, Any], str | None, type[BaseModel] | None]:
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

    if isinstance(args_schema, dict):
        return dict(args_schema), ctx_param_name, None
    if isinstance(args_schema, type) and issubclass(args_schema, BaseModel):
        return args_schema.model_json_schema(), ctx_param_name, args_schema
    if not model_fields:
        return {"type": "object", "properties": {}}, ctx_param_name, None

    dyn_model = create_model(f"{fn.__name__}_Args", **model_fields)
    schema = dyn_model.model_json_schema()
    schema.pop("title", None)
    return schema, ctx_param_name, dyn_model


@overload
def tool(fn: Callable[..., Any]) -> Tool: ...


@overload
def tool(
    *,
    name: str | None = None,
    description: str | None = None,
    args_schema: type[BaseModel] | dict[str, Any] | None = None,
    validate_args: bool = True,
    timeout: float | None = None,
) -> Callable[[Callable[..., Any]], Tool]: ...


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    args_schema: type[BaseModel] | dict[str, Any] | None = None,
    validate_args: bool = True,
    timeout: float | None = None,
) -> Tool | Callable[[Callable[..., Any]], Tool]:
    """Decorator turning a sync or async Python function into a Chrysa Tool.

    If a parameter is annotated as ``ToolContext`` (works cleanly with
    ``from __future__ import annotations``), it is injected automatically at
    call time and excluded from the LLM JSON Schema.
    """

    def decorator(func: Callable[..., Any]) -> Tool:
        tool_name = name or func.__name__
        raw_doc = description if description is not None else (func.__doc__ or "")
        tool_desc = inspect.cleandoc(raw_doc) if raw_doc else ""
        schema, ctx_param, schema_model = _infer_schema(func, args_schema)
        is_async = inspect.iscoroutinefunction(func)

        async def _handler(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
            if schema_model is not None:
                parsed = schema_model.model_validate(args)
                call_kwargs = {k: getattr(parsed, k) for k in schema_model.model_fields}
            else:
                call_kwargs = dict(args)
            if ctx_param is not None:
                call_kwargs[ctx_param] = ctx
            out = (
                await func(**call_kwargs)
                if is_async
                else await asyncio.to_thread(func, **call_kwargs)
            )
            return ToolResult.from_value(out)

        return Tool(
            name=tool_name,
            description=tool_desc,
            parameters=schema,
            handler=_handler,
            validate_args=validate_args,
            timeout=timeout,
        )

    if fn is not None:
        return decorator(fn)
    return decorator
