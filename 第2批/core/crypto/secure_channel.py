"""Hybrid ML-KEM-768 + HKDF-SHA256 + AES-256-GCM transport protection."""

from dataclasses import dataclass
import struct
import time
from typing import Dict, Tuple

from .ml_kem import encapsulate, decapsulate


_MAGIC = b"SKFL1"
_HEADER = struct.Struct(">5sHBI")
_HKDF_INFO = b"ckks-fl/ml-kem-768/aes-256-gcm/v1"


def _crypto_primitives():
    try:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    except ImportError as exc:  # pragma: no cover - exercised without extras
        raise RuntimeError(
            "AEAD backend is unavailable. Install requirements-crypto.txt."
        ) from exc
    return hashes, AESGCM, HKDF


def _derive_key(shared_secret: bytes, nonce: bytes) -> bytes:
    hashes, _, HKDF = _crypto_primitives()
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=nonce,
        info=_HKDF_INFO,
    ).derive(shared_secret)


@dataclass(frozen=True)
class SecureEnvelope:
    kem_ciphertext: bytes
    nonce: bytes
    ciphertext: bytes

    def serialize(self) -> bytes:
        header = _HEADER.pack(
            _MAGIC,
            len(self.kem_ciphertext),
            len(self.nonce),
            len(self.ciphertext),
        )
        return header + self.kem_ciphertext + self.nonce + self.ciphertext

    @classmethod
    def deserialize(cls, wire: bytes) -> "SecureEnvelope":
        if len(wire) < _HEADER.size:
            raise ValueError("Secure envelope is truncated")
        magic, kem_len, nonce_len, ciphertext_len = _HEADER.unpack_from(wire)
        if magic != _MAGIC:
            raise ValueError("Invalid secure envelope magic/version")
        expected = _HEADER.size + kem_len + nonce_len + ciphertext_len
        if len(wire) != expected:
            raise ValueError("Secure envelope length mismatch")
        offset = _HEADER.size
        kem_ciphertext = wire[offset : offset + kem_len]
        offset += kem_len
        nonce = wire[offset : offset + nonce_len]
        offset += nonce_len
        ciphertext = wire[offset:]
        return cls(kem_ciphertext, nonce, ciphertext)


def seal(public_key: bytes, plaintext: bytes, aad: bytes) -> Tuple[SecureEnvelope, Dict[str, float]]:
    """Protect a payload for the ML-KEM private-key holder."""
    _, AESGCM, _ = _crypto_primitives()
    import os

    started = time.perf_counter_ns()
    kem_ciphertext, shared_secret = encapsulate(public_key)
    kem_ms = (time.perf_counter_ns() - started) / 1e6

    nonce = os.urandom(12)
    key = _derive_key(shared_secret, nonce)
    started = time.perf_counter_ns()
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, kem_ciphertext + aad)
    aead_ms = (time.perf_counter_ns() - started) / 1e6
    return SecureEnvelope(kem_ciphertext, nonce, ciphertext), {
        "kem_encaps_ms": kem_ms,
        "aead_encrypt_ms": aead_ms,
    }


def open_envelope(secret_key: bytes, envelope: SecureEnvelope, aad: bytes) -> Tuple[bytes, Dict[str, float]]:
    """Authenticate and decrypt a protected payload."""
    _, AESGCM, _ = _crypto_primitives()

    started = time.perf_counter_ns()
    shared_secret = decapsulate(secret_key, envelope.kem_ciphertext)
    kem_ms = (time.perf_counter_ns() - started) / 1e6

    key = _derive_key(shared_secret, envelope.nonce)
    started = time.perf_counter_ns()
    plaintext = AESGCM(key).decrypt(
        envelope.nonce,
        envelope.ciphertext,
        envelope.kem_ciphertext + aad,
    )
    aead_ms = (time.perf_counter_ns() - started) / 1e6
    return plaintext, {
        "kem_decaps_ms": kem_ms,
        "aead_decrypt_ms": aead_ms,
    }


def seal_session(
    session_key: bytes,
    plaintext: bytes,
    aad: bytes,
    *,
    nonce: bytes | None = None,
) -> Tuple[SecureEnvelope, Dict[str, float]]:
    """Protect one upload with an already authenticated persistent session.

    ML-KEM is intentionally absent from the per-upload envelope: it is used once
    during the ML-DSA-authenticated handshake.  A fresh 96-bit nonce is still
    mandatory for every AES-GCM invocation under the session key.
    """
    _, AESGCM, _ = _crypto_primitives()
    import os

    actual_nonce = os.urandom(12) if nonce is None else bytes(nonce)
    if len(actual_nonce) != 12:
        raise ValueError("AES-GCM session nonce must be exactly 12 bytes")
    if len(session_key) != 32:
        raise ValueError("AES-256-GCM session key must be exactly 32 bytes")
    started = time.perf_counter_ns()
    ciphertext = AESGCM(bytes(session_key)).encrypt(actual_nonce, plaintext, aad)
    aead_ms = (time.perf_counter_ns() - started) / 1e6
    return SecureEnvelope(b"", actual_nonce, ciphertext), {
        "kem_encaps_ms": 0.0,
        "aead_encrypt_ms": aead_ms,
    }


def open_session(
    session_key: bytes,
    envelope: SecureEnvelope,
    aad: bytes,
) -> Tuple[bytes, Dict[str, float]]:
    """Authenticate and decrypt an upload from a persistent ML-KEM session."""
    _, AESGCM, _ = _crypto_primitives()
    if envelope.kem_ciphertext:
        raise ValueError("Persistent-session envelope must not contain a KEM ciphertext")
    if len(envelope.nonce) != 12:
        raise ValueError("AES-GCM session nonce must be exactly 12 bytes")
    if len(session_key) != 32:
        raise ValueError("AES-256-GCM session key must be exactly 32 bytes")
    started = time.perf_counter_ns()
    plaintext = AESGCM(bytes(session_key)).decrypt(
        envelope.nonce,
        envelope.ciphertext,
        aad,
    )
    aead_ms = (time.perf_counter_ns() - started) / 1e6
    return plaintext, {
        "kem_decaps_ms": 0.0,
        "aead_decrypt_ms": aead_ms,
    }
