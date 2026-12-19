from __future__ import annotations

REMINDER_TAG = "system-reminder"
COMPACT_TAG = "compact"


def wrap_tag(tag: str, body: str) -> str:
    text = body.strip()
    if not text:
        return ""
    open_tag = f"<{tag}>"
    close_tag = f"</{tag}>"
    if text.startswith(open_tag) and text.endswith(close_tag):
        return text
    return f"{open_tag}\n{text}\n{close_tag}"


def render_tagged(tag: str | None, body: str) -> str:
    return wrap_tag(tag, body) if tag else body
