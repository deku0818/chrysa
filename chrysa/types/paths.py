from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

_SEP_AND_UNSAFE_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def workspace_slug(workspace: str | Path = "") -> str:
    raw = str(workspace).strip()
    if not raw:
        return "-default"
    if raw.startswith("~"):
        raw = os.path.expanduser(raw)
    if not raw.startswith("/") and not _is_windows_abs(raw):
        raw = str(Path(raw).resolve())
    slug = _SEP_AND_UNSAFE_RE.sub("-", raw.rstrip("/\\"))
    return "-root" if slug in {"", ".", "..", "-"} else slug


def workspace_temp_dir(workspace: str | Path = "", *parts: str) -> Path:
    return Path(tempfile.gettempdir()).joinpath(workspace_slug(workspace), *parts)


def _is_windows_abs(raw: str) -> bool:
    return raw.startswith("\\\\") or (
        len(raw) >= 3 and raw[0].isalpha() and raw[1] == ":" and raw[2] in ("/", "\\")
    )
