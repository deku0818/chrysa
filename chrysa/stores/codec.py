from __future__ import annotations

import json
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class PayloadCodec(Protocol):
    def encode(self, data: dict[str, Any]) -> bytes: ...

    def decode(self, raw: bytes) -> dict[str, Any]: ...


class JsonCodec:
    def encode(self, data: dict[str, Any]) -> bytes:
        return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )

    def decode(self, raw: bytes) -> dict[str, Any]:
        loaded = json.loads(raw.decode("utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected JSON object payload, got {type(loaded)!r}")
        return loaded


class AesCodec:
    def __init__(
        self,
        key: bytes,
        *,
        inner: PayloadCodec | None = None,
        allow_plaintext_read: bool = True,
    ) -> None:
        if len(key) not in (16, 24, 32):
            raise ValueError(f"AES key must be 16, 24, or 32 bytes, got {len(key)}")
        try:
            from Crypto.Cipher import AES
            from Crypto.Random import get_random_bytes
        except ImportError as exc:
            raise ImportError(
                "AesCodec requires pycryptodome: install 'chrysa[encryption]'"
            ) from exc
        self._aes = AES
        self._random = get_random_bytes
        self._key = key
        self._inner = inner or JsonCodec()
        self._allow_plaintext_read = allow_plaintext_read

    def encode(self, data: dict[str, Any]) -> bytes:
        plaintext = self._inner.encode(data)
        nonce = self._random(_NONCE_SIZE)
        cipher = self._aes.new(self._key, self._aes.MODE_GCM, nonce=nonce)
        ciphertext, tag = cipher.encrypt_and_digest(plaintext)
        return _AES_MAGIC + nonce + tag + ciphertext

    def decode(self, raw: bytes) -> dict[str, Any]:
        if not raw.startswith(_AES_MAGIC):
            if self._allow_plaintext_read:
                return self._inner.decode(raw)
            raise ValueError("Payload is not AES-encrypted")
        body = raw[len(_AES_MAGIC) :]
        if len(body) < _NONCE_SIZE + _TAG_SIZE:
            raise ValueError("Truncated AES payload")
        nonce = body[:_NONCE_SIZE]
        tag = body[_NONCE_SIZE : _NONCE_SIZE + _TAG_SIZE]
        ciphertext = body[_NONCE_SIZE + _TAG_SIZE :]
        cipher = self._aes.new(self._key, self._aes.MODE_GCM, nonce=nonce)
        plaintext = cipher.decrypt_and_verify(ciphertext, tag)
        return self._inner.decode(plaintext)


_AES_MAGIC = b"CHRYSA_AES1:"
_NONCE_SIZE = 12
_TAG_SIZE = 16
