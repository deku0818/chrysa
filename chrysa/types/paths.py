from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path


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


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


_SEP_AND_UNSAFE_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def _is_windows_abs(raw: str) -> bool:
    return raw.startswith("\\\\") or (
        len(raw) >= 3 and raw[0].isalpha() and raw[1] == ":" and raw[2] in ("/", "\\")
    )
