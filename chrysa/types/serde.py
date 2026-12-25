from __future__ import annotations

from functools import cache
from typing import Any, TypeVar

from pydantic import TypeAdapter

T = TypeVar("T")


def to_data(value: Any) -> Any:
    return _adapter(type(value)).dump_python(value, mode="json")


def from_data(target_type: type[T], data: Any) -> T:
    return _adapter(target_type).validate_python(data)


@cache
def _adapter(tp: Any) -> TypeAdapter[Any]:
    return TypeAdapter(tp)
