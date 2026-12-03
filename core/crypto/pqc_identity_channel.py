from __future__ import annotations

"""Post-quantum authenticated control plane for the FL research prototype.

This module deliberately separates two security jobs:

* ML-KEM-768 (FIPS 203): establishes a per-client session secret.
* ML-DSA-65 (FIPS 204): authenticates the server offer and client response.
* HMAC-SHA256 (keyed by the PQ-established session key): authenticates round
  metadata / CKKS ciphertext manifests without re-signing every ciphertext.

The model update itself remains protected by the project's CKKS aggregation
path. This control-plane module does *not* claim that CKKS is ML-KEM/ML-DSA or
that the entire prototype is a certified cryptographic product.

Runtime dependency: ``pqcrypto`` (install with ``pip install pqcrypto``).
"""

from dataclasses import dataclass
import base64
import hashlib
import hmac
import json
import secrets
from time import perf_counter
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple


PROTOCOL_VERSION = "PQC-FL-CTRL/1"
KEM_ALGORITHM = "ML-KEM-768"
SIGNATURE_ALGORITHM = "ML-DSA-65"
KDF_ALGORITHM = "HKDF-SHA256"
MAC_ALGORITHM = "HMAC-SHA256"


class PQCUnavailableError(RuntimeError):
    pass


class AuthenticationError(RuntimeError):
    pass


def _load_pqcrypto():
    try:
        from pqcrypto.kem.ml_kem_768 import keygen as kem_keygen, encaps, decaps
        from pqcrypto.sign.ml_dsa_65 import keygen as sig_keygen, sign, verify
    except Exception as exc:  # pragma: no cover - exercised on deployment host
        raise PQCUnavailableError(
            "The competition PQC module requires the current 'pqcrypto' package. "
            "Install it in the active environment with: pip install pqcrypto"
        ) from exc
    return kem_keygen, encaps, decaps, sig_keygen, sign, verify


def _b64e(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _b64d(data: str) -> bytes:
    return base64.b64decode(data.encode("ascii"), validate=True)


def canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    """Stable bytes for signing/MACing protocol metadata."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hkdf_sha256(ikm: bytes, *, salt: bytes, info: bytes, length: int = 32) -> bytes:
    """Small RFC5869-style HKDF-SHA256 implementation used to avoid extra deps."""
    if length <= 0 or length > 255 * hashlib.sha256().digest_size:
        raise ValueError("Invalid HKDF output length")
    if not salt:
        salt = bytes(hashlib.sha256().digest_size)
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    out = b""
    previous = b""
    counter = 1
    while len(out) < length:
        previous = hmac.new(prk, previous + info + bytes([counter]), hashlib.sha256).digest()
        out += previous
        counter += 1
    return out[:length]


@dataclass(frozen=True)
class SignatureIdentity:
    identity_id: str
    public_key: bytes
    secret_key: bytes

    @classmethod
    def generate(cls, identity_id: str) -> "SignatureIdentity":
        _, _, _, sig_keygen, _, _ = _load_pqcrypto()
        pk, sk = sig_keygen()
        return cls(identity_id=str(identity_id), public_key=bytes(pk), secret_key=bytes(sk))


@dataclass(frozen=True)
class ServerOffer:
    session_id: str
    server_id: str
    nonce: str
    kem_public_key: bytes
    signature: bytes
    created_ns: int

    def signed_payload(self) -> Dict[str, Any]:
        return {
            "protocol": PROTOCOL_VERSION,
            "session_id": self.session_id,
            "server_id": self.server_id,
            "nonce": self.nonce,
            "kem_algorithm": KEM_ALGORITHM,
            "signature_algorithm": SIGNATURE_ALGORITHM,
            "kem_public_key_b64": _b64e(self.kem_public_key),
            "created_ns": int(self.created_ns),
        }

    def to_wire_bytes(self) -> bytes:
        payload = self.signed_payload()
        payload["signature_b64"] = _b64e(self.signature)
        return canonical_json_bytes(payload)


@dataclass(frozen=True)
class ClientResponse:
    session_id: str
    client_id: str
    server_offer_sha256: str
    kem_ciphertext: bytes
    signature: bytes

    def signed_payload(self) -> Dict[str, Any]:
        return {
            "protocol": PROTOCOL_VERSION,
            "session_id": self.session_id,
            "client_id": self.client_id,
            "server_offer_sha256": self.server_offer_sha256,
            "kem_algorithm": KEM_ALGORITHM,
            "signature_algorithm": SIGNATURE_ALGORITHM,
            "kem_ciphertext_b64": _b64e(self.kem_ciphertext),
        }

    def to_wire_bytes(self) -> bytes:
        payload = self.signed_payload()
        payload["signature_b64"] = _b64e(self.signature)
        return canonical_json_bytes(payload)


@dataclass(frozen=True)
class EstablishedSession:
    session_id: str
    client_id: str
    session_key: bytes
    offer_bytes: int
    response_bytes: int
    kem_ciphertext_bytes: int
    handshake_time_s: float

    @property
    def total_wire_bytes(self) -> int:
        return int(self.offer_bytes + self.response_bytes)

    def manifest_mac(self, manifest: Mapping[str, Any]) -> str:
        msg = canonical_json_bytes(manifest)
        return hmac.new(self.session_key, msg, hashlib.sha256).hexdigest()

    def verify_manifest_mac(self, manifest: Mapping[str, Any], mac_hex: str) -> bool:
        expected = self.manifest_mac(manifest)
        return hmac.compare_digest(expected, str(mac_hex))


class PQCServer:
    """Logical FL coordinator for the authenticated PQ control plane."""

    def __init__(self, identity: SignatureIdentity):
        self.identity = identity
        self._active: Dict[str, Tuple[bytes, ServerOffer]] = {}
        self._trusted_client_keys: Dict[str, bytes] = {}

    @classmethod
    def create(cls, server_id: str = "fl-server") -> "PQCServer":
        return cls(SignatureIdentity.generate(server_id))

    def create_offer(self, session_id: Optional[str] = None) -> ServerOffer:
        kem_keygen, _, _, _, sign, _ = _load_pqcrypto()
        kem_pk, kem_sk = kem_keygen()
        sid = session_id or secrets.token_hex(16)
        unsigned = ServerOffer(
            session_id=sid,
            server_id=self.identity.identity_id,
            nonce=secrets.token_hex(16),
            kem_public_key=bytes(kem_pk),
            signature=b"",
            created_ns=__import__("time").time_ns(),
        )
        signature = sign(self.identity.secret_key, canonical_json_bytes(unsigned.signed_payload()))
        offer = ServerOffer(**{**unsigned.__dict__, "signature": bytes(signature)})
        self._active[sid] = (bytes(kem_sk), offer)
        return offer

    def register_client_identity(self, client_id: str, public_key: bytes) -> None:
        """Pin a client's ML-DSA public key in the coordinator trust registry."""
        cid = str(client_id)
        key = bytes(public_key)
        existing = self._trusted_client_keys.get(cid)
        if existing is not None and not hmac.compare_digest(existing, key):
            raise AuthenticationError(f"Refusing ML-DSA identity replacement for client {cid}")
        self._trusted_client_keys[cid] = key

    def accept_response(
        self,
        response: ClientResponse,
        *,
        client_signature_public_key: bytes,
    ) -> EstablishedSession:
        _, _, decaps, _, _, verify = _load_pqcrypto()
        if response.session_id not in self._active:
            raise AuthenticationError("Unknown or expired session_id")
        pinned_key = self._trusted_client_keys.get(response.client_id)
        if pinned_key is not None and not hmac.compare_digest(
            pinned_key, bytes(client_signature_public_key)
        ):
            raise AuthenticationError("Client identity key does not match the pinned registry")
        kem_sk, offer = self._active[response.session_id]
        offer_wire = offer.to_wire_bytes()
        if response.server_offer_sha256 != sha256_hex(offer_wire):
            raise AuthenticationError("Client response is bound to a different server offer")
        try:
            verify(
                client_signature_public_key,
                canonical_json_bytes(response.signed_payload()),
                response.signature,
            )
        except Exception as exc:
            raise AuthenticationError("Invalid ML-DSA client signature") from exc

        t0 = perf_counter()
        shared_secret = bytes(decaps(kem_sk, response.kem_ciphertext))
        key = _derive_session_key(shared_secret, offer, response.client_id)
        dt = perf_counter() - t0
        # One-time server offer: consume the ephemeral KEM secret after a
        # successful authenticated response so the same handshake transcript
        # cannot be accepted repeatedly.
        self._active.pop(response.session_id, None)
        return EstablishedSession(
            session_id=offer.session_id,
            client_id=response.client_id,
            session_key=key,
            offer_bytes=len(offer_wire),
            response_bytes=len(response.to_wire_bytes()),
            kem_ciphertext_bytes=len(response.kem_ciphertext),
            handshake_time_s=float(dt),
        )


class PQCClient:
    def __init__(self, identity: SignatureIdentity, trusted_server_signature_public_key: bytes):
        self.identity = identity
        self.trusted_server_signature_public_key = bytes(trusted_server_signature_public_key)

    @classmethod
    def create(
        cls,
        client_id: str,
        *,
        trusted_server_signature_public_key: bytes,
    ) -> "PQCClient":
        return cls(SignatureIdentity.generate(client_id), trusted_server_signature_public_key)

    def respond_to_offer(self, offer: ServerOffer) -> Tuple[ClientResponse, EstablishedSession]:
        _, encaps, _, _, sign, verify = _load_pqcrypto()
        try:
            verify(
                self.trusted_server_signature_public_key,
                canonical_json_bytes(offer.signed_payload()),
                offer.signature,
            )
        except Exception as exc:
            raise AuthenticationError("Invalid ML-DSA server signature") from exc

        t0 = perf_counter()
        kem_ct, shared_secret = encaps(offer.kem_public_key)
        offer_wire = offer.to_wire_bytes()
        unsigned = ClientResponse(
            session_id=offer.session_id,
            client_id=self.identity.identity_id,
            server_offer_sha256=sha256_hex(offer_wire),
            kem_ciphertext=bytes(kem_ct),
            signature=b"",
        )
        signature = sign(self.identity.secret_key, canonical_json_bytes(unsigned.signed_payload()))
        response = ClientResponse(**{**unsigned.__dict__, "signature": bytes(signature)})
        key = _derive_session_key(bytes(shared_secret), offer, self.identity.identity_id)
        dt = perf_counter() - t0
        session = EstablishedSession(
            session_id=offer.session_id,
            client_id=self.identity.identity_id,
            session_key=key,
            offer_bytes=len(offer_wire),
            response_bytes=len(response.to_wire_bytes()),
            kem_ciphertext_bytes=len(response.kem_ciphertext),
            handshake_time_s=float(dt),
        )
        return response, session


def _derive_session_key(shared_secret: bytes, offer: ServerOffer, client_id: str) -> bytes:
    salt = hashlib.sha256(offer.to_wire_bytes()).digest()
    info = canonical_json_bytes(
        {
            "protocol": PROTOCOL_VERSION,
            "purpose": "fl-control-plane",
            "session_id": offer.session_id,
            "server_id": offer.server_id,
            "client_id": str(client_id),
            "kem": KEM_ALGORITHM,
            "sig": SIGNATURE_ALGORITHM,
        }
    )
    return hkdf_sha256(shared_secret, salt=salt, info=info, length=32)


def build_ckks_round_manifest(
    *,
    session_id: str,
    client_id: str,
    round_index: int,
    selected_pack_indices: Iterable[int],
    serialized_ciphertexts: Optional[Iterable[bytes]] = None,
) -> Dict[str, Any]:
    """Build metadata that can be HMAC-authenticated before server aggregation.

    The manifest authenticates selected pack indices and, when ciphertext bytes
    are provided, their SHA-256 digests. The CKKS payload itself remains binary.
    """
    packs = [int(x) for x in selected_pack_indices]
    digests = [] if serialized_ciphertexts is None else [sha256_hex(bytes(x)) for x in serialized_ciphertexts]
    return {
        "protocol": PROTOCOL_VERSION,
        "session_id": str(session_id),
        "client_id": str(client_id),
        "round": int(round_index),
        "pack_indices": packs,
        "ciphertext_sha256": digests,
    }


def public_algorithm_metadata() -> Dict[str, str]:
    return {
        "protocol": PROTOCOL_VERSION,
        "kem": KEM_ALGORITHM,
        "signature": SIGNATURE_ALGORITHM,
        "kdf": KDF_ALGORITHM,
        "manifest_mac": MAC_ALGORITHM,
    }
