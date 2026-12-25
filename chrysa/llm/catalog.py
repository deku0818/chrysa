from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import tempfile
import time
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_MODELS_DEV_URL = "https://models.dev/api.json"
_CACHE_TTL = 86_400.0
_RETRY_BACKOFF = 300.0
_FETCH_TIMEOUT = 15.0
_SIMILARITY_THRESHOLD = 0.85

_OFFICIAL_PROVIDERS = frozenset(
    "anthropic openai google google-vertex google-vertex-anthropic deepseek "
    "alibaba alibaba-cn moonshotai moonshotai-cn zhipuai zai minimax "
    "minimax-cn xai mistral".split()
)
_PROVIDER_ALIASES = {
    "gemini": "google",
    "vertexai": "google-vertex",
    "moonshot": "moonshotai",
    "dashscope": "alibaba",
}
_TOKEN_RE = re.compile(r"[^a-z0-9]+")
_DATE_RE = re.compile(r"(?:^|(?<=[^a-z0-9]))20\d{2}(?:[-_/.]?\d{2}){2}(?=$|[^a-z0-9])")


@dataclass(frozen=True)
class ModelInfo:
    model: str
    context_window: int | None = None
    max_input_tokens: int | None = None
    max_tokens: int | None = None
    reasoning: bool = False
    reasoning_efforts: tuple[str, ...] = ()
    reasoning_toggle: bool = False


@dataclass(frozen=True)
class _CatalogIndex:
    bare: dict[str, ModelInfo]
    qualified: dict[str, ModelInfo]
    by_tokens: dict[tuple[str, ...], ModelInfo]
    by_sorted_tokens: dict[tuple[str, ...], ModelInfo]
    by_nums: dict[tuple[str, ...], tuple[str, ...]]


_cached_index: _CatalogIndex | None = None
_cached_expires_at = 0.0
_retry_after = 0.0
_loop_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    weakref.WeakKeyDictionary()
)


async def resolve_model_info(
    model: str,
    *,
    provider: str | None = None,
    catalog_model: str | None = None,
) -> ModelInfo | None:
    if catalog_model is not None:
        target = catalog_model.strip()
        if not target:
            raise ValueError("catalog_model must not be empty")
        if (idx := await _ensure_index()) is None:
            return None
        if (hit := _lookup_exact(idx, target)) is None:
            raise ValueError(f"Model {catalog_model!r} not found in models.dev catalog")
        return hit

    q = model.strip().lower()
    if not q or (idx := await _ensure_index()) is None:
        return None
    prov = (
        _PROVIDER_ALIASES.get(p, p) if (p := (provider or "").strip().lower()) else ""
    )
    return _resolve_auto(idx, q, prov)


async def search_models(query: str, *, limit: int = 20) -> list[ModelInfo]:
    q = query.strip().lower()
    if limit <= 0 or not q or (idx := await _ensure_index()) is None:
        return []

    def _hits(needle: str) -> list[ModelInfo]:
        return [info for key, info in idx.bare.items() if needle in key]

    hits = _hits(q)
    if not hits:
        suffixes = (q[i + 1 :] for i, ch in enumerate(q) if not ch.isalnum())
        hits = next((found for s in suffixes if s and (found := _hits(s))), [])
    hits.sort(key=lambda info: (len(info.model), info.model.lower()))
    return hits[:limit]


def _cache_path() -> Path:
    root = (
        Path(env)
        if (env := os.environ.get("XDG_CACHE_HOME"))
        else Path.home() / ".cache"
    )
    return root / "chrysa" / "models_dev.json"


def _reset_catalog_cache() -> None:
    global _cached_index, _cached_expires_at, _retry_after
    _cached_index = None
    _cached_expires_at = _retry_after = 0.0


def _cache_ready() -> bool:
    now = time.monotonic()
    return (
        _cached_index is not None and now < _cached_expires_at
    ) or now < _retry_after


async def _ensure_index() -> _CatalogIndex | None:
    global _cached_index, _cached_expires_at, _retry_after
    if _cache_ready():
        return _cached_index

    lock = _loop_locks.setdefault(asyncio.get_running_loop(), asyncio.Lock())
    async with lock:
        if _cache_ready():
            return _cached_index

        path = _cache_path()
        disk_idx = _load_disk_index(path) if path.exists() else None
        if path.exists() and disk_idx is None:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
        if disk_idx is not None:
            with contextlib.suppress(OSError):
                age = max(0.0, time.time() - path.stat().st_mtime)
                if age < _CACHE_TTL:
                    _cached_index = disk_idx
                    _cached_expires_at = time.monotonic() + (_CACHE_TTL - age)
                    return _cached_index

        try:
            async with httpx.AsyncClient(
                timeout=_FETCH_TIMEOUT, follow_redirects=True
            ) as client:
                resp = await client.get(_MODELS_DEV_URL)
                resp.raise_for_status()
                raw = resp.json()
            if (idx := _parse_index(raw)) is None:
                raise ValueError("Empty models.dev catalog payload")
        except Exception as exc:
            logger.warning("Failed to fetch models.dev (%s); using fallback", exc)
            if disk_idx is not None:
                _cached_index = disk_idx
            _retry_after = time.monotonic() + _RETRY_BACKOFF
            return _cached_index

        with contextlib.suppress(OSError):
            _atomic_write_json(path, raw)
        _cached_index = idx
        _cached_expires_at = time.monotonic() + _CACHE_TTL
        _retry_after = 0.0
        return _cached_index


def _parse_index(raw: Any) -> _CatalogIndex | None:
    if not isinstance(raw, Mapping):
        return None
    idx = _build_index(raw)
    return idx if idx.bare else None


def _load_disk_index(path: Path) -> _CatalogIndex | None:
    try:
        return _parse_index(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return None


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(data, separators=(",", ":")).encode("utf-8")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(blob)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _lookup_exact(idx: _CatalogIndex, model: str) -> ModelInfo | None:
    key = model.strip().lower()
    if "/" in key:
        prov, rest = key.split("/", 1)
        aliased = f"{_PROVIDER_ALIASES.get(prov, prov)}/{rest}"
        if (hit := idx.qualified.get(aliased) or idx.qualified.get(key)) is not None:
            return hit
    return idx.bare.get(key)


def _tokenize(text: str) -> tuple[str, ...]:
    return tuple(t for t in _TOKEN_RE.split(text) if t)


def _core_tokens(text: str) -> tuple[str, ...]:
    return _tokenize(_DATE_RE.sub(" ", text)) or _tokenize(text)


def _num_sig(tokens: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(t for t in tokens if any(c.isdigit() for c in t))


def _resolve_auto(idx: _CatalogIndex, query: str, provider: str) -> ModelInfo | None:
    candidates = [query]
    if provider:
        candidates.insert(0, f"{provider}/{query}")
    if "/" in query:
        tail = query.rsplit("/", 1)[-1]
        if provider:
            candidates.append(f"{provider}/{tail}")
        candidates.append(tail)
    for cand in candidates:
        if (hit := _lookup_exact(idx, cand)) is not None:
            return hit

    q_tokens = _tokenize(query)
    if not q_tokens:
        return None

    for length in range(len(q_tokens), 0, -1):
        best_hit: ModelInfo | None = None
        best_chars = -1
        for start in range(len(q_tokens) - length + 1):
            sub = q_tokens[start : start + length]
            if length == 1 and not any(c.isdigit() for c in sub[0]):
                continue
            if (hit := idx.by_tokens.get(sub)) is not None:
                chars = sum(len(t) for t in sub)
                if chars > best_chars:
                    best_chars, best_hit = chars, hit
        if best_hit is not None:
            return best_hit

    core = _core_tokens(query)
    sorted_key = tuple(sorted(set(core)))
    if (
        len(sorted_key) >= 2
        and (hit := idx.by_sorted_tokens.get(sorted_key)) is not None
    ):
        return hit

    pool = idx.by_nums.get(_num_sig(core), ())
    best = max(pool, key=lambda k: SequenceMatcher(None, query, k).ratio(), default="")
    return (
        idx.bare[best]
        if best and SequenceMatcher(None, query, best).ratio() >= _SIMILARITY_THRESHOLD
        else None
    )


def _pos_int(val: Any) -> int | None:
    return (
        val if isinstance(val, int) and not isinstance(val, bool) and val > 0 else None
    )


def _parse_model_info(model_id: str, data: Mapping[str, Any]) -> ModelInfo:
    lim = data.get("limit")
    lim_map = lim if isinstance(lim, Mapping) else {}
    ctx = _pos_int(lim_map.get("context"))
    inp = _pos_int(lim_map.get("input"))
    out = _pos_int(lim_map.get("output"))
    reasoning = bool(data.get("reasoning"))
    raw_opts = data.get("reasoning_options") if reasoning else None
    opts = (
        [o for o in raw_opts if isinstance(o, Mapping)]
        if isinstance(raw_opts, list)
        else []
    )
    efforts = tuple(
        v
        for o in opts
        if o.get("type") == "effort"
        for v in (o.get("values") or ())
        if isinstance(v, str) and v and v != "auto"
    )
    return ModelInfo(
        model=model_id,
        context_window=ctx,
        max_input_tokens=inp if inp and (not ctx or inp < ctx) else None,
        max_tokens=out if out and (not ctx or out < ctx) else None,
        reasoning=reasoning,
        reasoning_efforts=efforts,
        reasoning_toggle=any(o.get("type") == "toggle" for o in opts),
    )


def _build_index(raw: Mapping[str, Any]) -> _CatalogIndex:
    bare: dict[str, ModelInfo] = {}
    qualified: dict[str, ModelInfo] = {}
    scores: dict[str, tuple[Any, ...]] = {}
    toggles: set[str] = set()

    for prov_id, prov_data in raw.items():
        models = prov_data.get("models") if isinstance(prov_data, Mapping) else None
        if not isinstance(models, Mapping):
            continue
        pnorm = str(prov_id).strip().lower()
        for mid, m in models.items():
            if not isinstance(m, Mapping) or not (key := str(mid).strip().lower()):
                continue
            info = _parse_model_info(str(mid), m)
            qualified[f"{pnorm}/{key}"] = info
            if info.reasoning_toggle:
                toggles.add(key)
            score = (
                pnorm in _OFFICIAL_PROVIDERS,
                len(info.reasoning_efforts),
                info.reasoning,
                info.reasoning_toggle,
                bool(info.context_window),
                bool(info.max_tokens),
            )
            if key not in bare or score > scores[key]:
                bare[key], scores[key] = info, score

    by_tokens: dict[tuple[str, ...], ModelInfo] = {}
    by_sorted: dict[tuple[str, ...], ModelInfo] = {}
    by_nums: dict[tuple[str, ...], list[str]] = {}
    for key, info in list(bare.items()):
        if key in toggles and info.reasoning and not info.reasoning_toggle:
            bare[key] = info = replace(info, reasoning_toggle=True)
        if toks := _tokenize(key):
            if toks not in by_tokens or (
                "/" not in key and "/" in by_tokens[toks].model
            ):
                by_tokens[toks] = info
            core = _core_tokens(key)
            skey = tuple(sorted(set(core)))
            if len(skey) >= 2 and skey not in by_sorted:
                by_sorted[skey] = info
            by_nums.setdefault(_num_sig(core), []).append(key)

    return _CatalogIndex(
        bare,
        qualified,
        by_tokens,
        by_sorted,
        {k: tuple(v) for k, v in by_nums.items()},
    )
