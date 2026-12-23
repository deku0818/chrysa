from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")


class Unset:
    __slots__ = ()


UNSET = Unset()


def resolve_unset(value: T | Unset, default: T) -> T:
    return default if isinstance(value, Unset) else value
