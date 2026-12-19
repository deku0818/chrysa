from __future__ import annotations

from functools import cache
from typing import Any, TypeVar

from pydantic import TypeAdapter

T = TypeVar("T")


@cache
def _adapter(tp: Any) -> TypeAdapter[Any]:
    return TypeAdapter(tp)


def to_data(value: Any) -> Any:
    return _adapter(type(value)).dump_python(value, mode="json")


def from_data(tp: type[T], data: Any) -> T:
    return _adapter(tp).validate_python(data)
