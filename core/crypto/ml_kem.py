"""ML-KEM-768 key encapsulation helpers.

The module deliberately exposes only the KEM operations needed by the secure
upload protocol.  ML-KEM establishes a shared secret; it is not used to encrypt
the (potentially very large) model-update payload directly.
"""

from dataclasses import dataclass
from typing import Tuple


class MLKEMUnavailableError(RuntimeError):
    """Raised when the optional ML-KEM backend is not installed."""


def _backend():
    try:
        from pqcrypto.kem import ml_kem_768
    except ImportError as exc:  # pragma: no cover - exercised without extras
        raise MLKEMUnavailableError(
            "ML-KEM backend is unavailable. Install the crypto requirements "
            "from requirements-crypto.txt."
        ) from exc
    return ml_kem_768


@dataclass(frozen=True)
class MLKEMKeyPair:
    public_key: bytes
    secret_key: bytes
    algorithm: str = "ML-KEM-768"


def generate_keypair() -> MLKEMKeyPair:
    """Generate a fresh ML-KEM-768 key pair."""
    kem = _backend()
    public_key, secret_key = kem.keygen()
    return MLKEMKeyPair(bytes(public_key), bytes(secret_key))


def encapsulate(public_key: bytes) -> Tuple[bytes, bytes]:
    """Return ``(kem_ciphertext, shared_secret)`` for a recipient public key."""
    kem = _backend()
    if len(public_key) != kem.PUBLIC_KEY_SIZE:
        raise ValueError(f"Invalid ML-KEM-768 public key length: {len(public_key)}")
    kem_ciphertext, shared_secret = kem.encaps(public_key)
    return bytes(kem_ciphertext), bytes(shared_secret)


def decapsulate(secret_key: bytes, kem_ciphertext: bytes) -> bytes:
    """Recover the ML-KEM shared secret for a received KEM ciphertext."""
    kem = _backend()
    if len(secret_key) != kem.SECRET_KEY_SIZE:
        raise ValueError(f"Invalid ML-KEM-768 secret key length: {len(secret_key)}")
    if len(kem_ciphertext) != kem.CIPHERTEXT_SIZE:
        raise ValueError(f"Invalid ML-KEM-768 ciphertext length: {len(kem_ciphertext)}")
    return bytes(kem.decaps(secret_key, kem_ciphertext))
