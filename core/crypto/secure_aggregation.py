"""End-to-end secure upload and ciphertext aggregation protocol."""

from dataclasses import dataclass
import hashlib
import struct
import time
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .ckks_context import CKKSParameters, CKKSPublicEngine, EncryptedPackedVector
from .ml_kem import MLKEMKeyPair, generate_keypair
from .pqc_fl_integration import PQCFLControlPlane, PQCIntegrationStats
from .pqc_identity_channel import EstablishedSession, PROTOCOL_VERSION
from .secure_channel import SecureEnvelope, open_envelope, open_session, seal, seal_session
from .support_audit import audit_pack_support


_UPLOAD_MAGIC = b"SCU1"
_UPLOAD_HEADER = struct.Struct(">4sIII")
_SESSION_UPLOAD_MAGIC = b"SCU2"
_SESSION_UPLOAD_HEADER = struct.Struct(">4sIIQHBI")
_BOUND_SESSION_UPLOAD_MAGIC = b"SCU3"
_BOUND_SESSION_UPLOAD_HEADER = struct.Struct(">4sIIQHHBI")

# Sequence numbers are untrusted wire data.  Keep both the accepted jump and
# retained rejected-gap history explicitly bounded so validation work and
# memory usage cannot be selected by an attacker.
MAX_AUTHENTICATED_SEQUENCE = 2**32 - 1
MAX_AUTHENTICATED_SEQUENCE_GAP = 1024
MAX_REJECTED_SEQUENCE_RECORDS = 1024


def _aad(client_id: int, round_id: int) -> bytes:
    return f"ckks-fl/v1/client={int(client_id)}/round={int(round_id)}".encode("ascii")


def _session_aad(session_id: str, client_id: int, round_id: int, sequence: int) -> bytes:
    return (
        f"{PROTOCOL_VERSION}/aes-256-gcm/client={int(client_id)}/round={int(round_id)}"
        f"/session={session_id}/sequence={int(sequence)}"
    ).encode("ascii")


def _bound_session_aad(
    session_id: str,
    client_id: int,
    round_id: int,
    sequence: int,
    binding: bytes,
) -> bytes:
    """Bind the canonical transport contract without retransmitting it as AAD."""
    return _session_aad(session_id, client_id, round_id, sequence) + (
        b"/binding-sha256=" + hashlib.sha256(binding).hexdigest().encode("ascii")
    )


@dataclass(frozen=True)
class SecureClientUpload:
    client_id: int
    round_id: int
    envelope: SecureEnvelope
    session_id: str = ""
    sequence: int = 0
    authenticated_binding: bytes = b""

    def serialize(self) -> bytes:
        envelope_wire = self.envelope.serialize()
        if self.session_id:
            session_wire = self.session_id.encode("utf-8")
            if self.authenticated_binding:
                if len(self.authenticated_binding) > 65535:
                    raise ValueError("Authenticated transport binding is too large")
                return _BOUND_SESSION_UPLOAD_HEADER.pack(
                    _BOUND_SESSION_UPLOAD_MAGIC,
                    self.client_id,
                    self.round_id,
                    self.sequence,
                    len(session_wire),
                    len(self.authenticated_binding),
                    len(self.envelope.nonce),
                    len(envelope_wire),
                ) + session_wire + self.authenticated_binding + envelope_wire
            return _SESSION_UPLOAD_HEADER.pack(
                _SESSION_UPLOAD_MAGIC,
                self.client_id,
                self.round_id,
                self.sequence,
                len(session_wire),
                len(self.envelope.nonce),
                len(envelope_wire),
            ) + session_wire + envelope_wire
        return _UPLOAD_HEADER.pack(
            _UPLOAD_MAGIC,
            self.client_id,
            self.round_id,
            len(envelope_wire),
        ) + envelope_wire

    @classmethod
    def deserialize(cls, wire: bytes) -> "SecureClientUpload":
        if len(wire) < _UPLOAD_HEADER.size:
            raise ValueError("Secure client upload is truncated")
        magic = wire[:4]
        if magic == _BOUND_SESSION_UPLOAD_MAGIC:
            if len(wire) < _BOUND_SESSION_UPLOAD_HEADER.size:
                raise ValueError("Bound authenticated session upload is truncated")
            (
                _, client_id, round_id, sequence, session_len, binding_len,
                nonce_len, envelope_len,
            ) = _BOUND_SESSION_UPLOAD_HEADER.unpack_from(wire)
            expected = (
                _BOUND_SESSION_UPLOAD_HEADER.size + session_len + binding_len + envelope_len
            )
            if len(wire) != expected:
                raise ValueError("Bound authenticated session upload length mismatch")
            offset = _BOUND_SESSION_UPLOAD_HEADER.size
            session_id = wire[offset : offset + session_len].decode("utf-8")
            offset += session_len
            binding = bytes(wire[offset : offset + binding_len])
            if not binding:
                raise ValueError("Bound authenticated session upload has an empty binding")
            offset += binding_len
            envelope = SecureEnvelope.deserialize(wire[offset:])
            if len(envelope.nonce) != nonce_len:
                raise ValueError("Bound authenticated session nonce length mismatch")
            return cls(
                client_id, round_id, envelope, session_id, sequence, binding
            )
        if magic == _SESSION_UPLOAD_MAGIC:
            if len(wire) < _SESSION_UPLOAD_HEADER.size:
                raise ValueError("Authenticated session upload is truncated")
            _, client_id, round_id, sequence, session_len, nonce_len, envelope_len = (
                _SESSION_UPLOAD_HEADER.unpack_from(wire)
            )
            expected = _SESSION_UPLOAD_HEADER.size + session_len + envelope_len
            if len(wire) != expected:
                raise ValueError("Authenticated session upload length mismatch")
            offset = _SESSION_UPLOAD_HEADER.size
            session_id = wire[offset : offset + session_len].decode("utf-8")
            envelope = SecureEnvelope.deserialize(wire[offset + session_len :])
            if len(envelope.nonce) != nonce_len:
                raise ValueError("Authenticated session nonce length mismatch")
            return cls(client_id, round_id, envelope, session_id, sequence)
        magic, client_id, round_id, envelope_len = _UPLOAD_HEADER.unpack_from(wire)
        if magic != _UPLOAD_MAGIC:
            raise ValueError("Invalid secure client upload magic/version")
        if len(wire) != _UPLOAD_HEADER.size + envelope_len:
            raise ValueError("Secure client upload length mismatch")
        return cls(
            client_id,
            round_id,
            SecureEnvelope.deserialize(wire[_UPLOAD_HEADER.size :]),
        )

    @property
    def wire_size_bytes(self) -> int:
        return len(self.serialize())


@dataclass(frozen=True)
class ExpectedEncryptedPayload:
    """Server-side expectation derived independently from the frozen layout."""

    vector_length: int
    pack_size: int
    pack_indices: Tuple[int, ...]


class SecureAggregationClient:
    def __init__(
        self,
        client_id: int,
        ckks_public_context: bytes,
        server_mlkem_public_key: bytes,
        pack_size: int = 4096,
        ckks_parameters: CKKSParameters = CKKSParameters(),
        authenticated_session: Optional[EstablishedSession] = None,
    ):
        self.client_id = int(client_id)
        self._ckks = CKKSPublicEngine(ckks_public_context, ckks_parameters)
        self._server_mlkem_public_key = bytes(server_mlkem_public_key)
        self.pack_size = int(pack_size)
        self._session = authenticated_session
        self._sequence = 0
        self._used_nonces = set()

    @property
    def ckks_parameters(self) -> CKKSParameters:
        return self._ckks.parameters

    @property
    def ckks_public_context_sha256(self) -> str:
        return self._ckks.public_context_sha256

    def prepare_upload(
        self,
        update: Sequence[float],
        round_id: int,
        weight: float,
        selected_pack_indices: Optional[Iterable[int]] = None,
        authenticated_binding: Optional[bytes] = None,
    ) -> Tuple[SecureClientUpload, Dict[str, float]]:
        binding = bytes(authenticated_binding or b"")
        if binding and self._session is None:
            raise ValueError("Authenticated transport binding requires an authenticated session")
        started = time.perf_counter_ns()
        encrypted = self._ckks.encrypt(
            update,
            selected_pack_indices=selected_pack_indices,
            scale=weight,
            pack_size=self.pack_size,
        )
        ckks_encrypt_ms = (time.perf_counter_ns() - started) / 1e6
        encrypted_wire = encrypted.serialize()
        if self._session is None:
            envelope, channel_metrics = seal(
                self._server_mlkem_public_key,
                encrypted_wire,
                _aad(self.client_id, round_id),
            )
            upload = SecureClientUpload(self.client_id, int(round_id), envelope)
            aad = _aad(self.client_id, round_id)
        else:
            if str(self.client_id) != self._session.client_id:
                raise ValueError("Authenticated session identity does not match client id")
            self._sequence += 1
            aad = (
                _bound_session_aad(
                    self._session.session_id,
                    self.client_id,
                    round_id,
                    self._sequence,
                    binding,
                )
                if binding
                else _session_aad(
                    self._session.session_id,
                    self.client_id,
                    round_id,
                    self._sequence,
                )
            )
            envelope, channel_metrics = seal_session(
                self._session.session_key,
                encrypted_wire,
                aad,
            )
            if envelope.nonce in self._used_nonces:
                raise RuntimeError("AES-GCM nonce reuse detected on client")
            self._used_nonces.add(envelope.nonce)
            upload = SecureClientUpload(
                self.client_id,
                int(round_id),
                envelope,
                self._session.session_id,
                self._sequence,
                binding,
            )
        aead_tag_bytes = len(envelope.ciphertext) - len(encrypted_wire)
        if aead_tag_bytes < 0:
            raise RuntimeError("Encrypted transport payload is shorter than its CKKS plaintext")
        transport_header_bytes = (
            upload.wire_size_bytes
            - len(encrypted_wire)
            - len(envelope.nonce)
            - aead_tag_bytes
        )
        return upload, {
            "ckks_encrypt_ms": ckks_encrypt_ms,
            **channel_metrics,
            "upload_bytes": float(upload.wire_size_bytes),
            "ckks_ciphertext_bytes": float(len(encrypted_wire)),
            "transport_header_bytes": float(transport_header_bytes),
            "aead_nonce_bytes": float(len(envelope.nonce)),
            "aead_tag_bytes": float(aead_tag_bytes),
            # AAD is deterministically reconstructed at both endpoints and is
            # authenticated but not transmitted on the wire.
            "aead_aad_bytes_not_on_wire": float(len(aad)),
            "authenticated_binding_bytes": float(len(binding)),
        }


class SecureAggregationServer:
    """Open transport envelopes and add CKKS ciphertexts without a CKKS secret."""

    def __init__(
        self,
        ckks_public_context: bytes,
        mlkem_keypair: Optional[MLKEMKeyPair] = None,
        ckks_parameters: CKKSParameters = CKKSParameters(),
        authenticated_sessions: Optional[Mapping[int, EstablishedSession]] = None,
    ):
        self._ckks = CKKSPublicEngine(ckks_public_context, ckks_parameters)
        self._authenticated_sessions = dict(authenticated_sessions or {})
        self._mlkem = mlkem_keypair or (None if self._authenticated_sessions else generate_keypair())
        self._completed_rounds = set()
        self._last_sequence_by_client: Dict[int, int] = {}
        self._seen_nonces_by_client: Dict[int, set[bytes]] = {}
        self._rejected_sequences_by_client: Dict[int, set[int]] = {}

    @property
    def ckks_parameters(self) -> CKKSParameters:
        return self._ckks.parameters

    @property
    def ckks_public_context_sha256(self) -> str:
        return self._ckks.public_context_sha256

    @property
    def mlkem_public_key(self) -> bytes:
        return b"" if self._mlkem is None else self._mlkem.public_key

    def aggregate_round(
        self,
        uploads: List[SecureClientUpload],
        round_id: int,
        expected_bindings: Optional[Mapping[int, bytes]] = None,
        expected_payloads: Optional[Mapping[int, ExpectedEncryptedPayload]] = None,
    ) -> Tuple[EncryptedPackedVector, Dict[str, object]]:
        if not uploads:
            raise ValueError("No secure client uploads to aggregate")
        if int(round_id) in self._completed_rounds:
            raise ValueError("Aggregation round has already been completed")
        encrypted_vectors: List[EncryptedPackedVector] = []
        kem_ms = 0.0
        aead_ms = 0.0
        total_bytes = 0
        seen_clients = set()
        pending_session_state: List[Tuple[int, int, bytes]] = []
        expected = (
            {int(client_id): bytes(value) for client_id, value in expected_bindings.items()}
            if expected_bindings is not None
            else None
        )
        payload_expectations = (
            {int(client_id): value for client_id, value in expected_payloads.items()}
            if expected_payloads is not None
            else None
        )
        binding_bytes_total = 0
        payload_errors: List[str] = []
        for upload in uploads:
            if upload.round_id != int(round_id):
                raise ValueError("Upload round does not match aggregation round")
            if upload.client_id in seen_clients:
                raise ValueError("Duplicate client upload in aggregation round")
            seen_clients.add(upload.client_id)
            if expected is not None:
                if upload.client_id not in expected:
                    raise ValueError("Unexpected client in authenticated transport binding set")
                if upload.authenticated_binding != expected[upload.client_id]:
                    raise ValueError("Authenticated transport binding does not match expectation")
            elif upload.authenticated_binding:
                raise ValueError(
                    "Bound upload requires an explicit server-side binding expectation"
                )
            binding_bytes_total += len(upload.authenticated_binding)
            if self._authenticated_sessions:
                session = self._authenticated_sessions.get(upload.client_id)
                if session is None:
                    raise ValueError("Unknown authenticated client identity")
                if upload.session_id != session.session_id:
                    raise ValueError("Upload session does not match authenticated client session")
                if isinstance(upload.sequence, bool) or not isinstance(upload.sequence, int):
                    raise ValueError("Authenticated upload sequence must be an integer")
                if not 1 <= upload.sequence <= MAX_AUTHENTICATED_SEQUENCE:
                    raise ValueError("Authenticated upload sequence is outside the allowed range")
                last_sequence = self._last_sequence_by_client.get(upload.client_id, 0)
                rejected_between = self._rejected_sequences_by_client.get(
                    upload.client_id, set()
                )
                if len(rejected_between) > MAX_REJECTED_SEQUENCE_RECORDS:
                    raise RuntimeError("Rejected sequence history exceeds the bounded window")
                gap = upload.sequence - last_sequence
                if gap <= 0 or gap > MAX_AUTHENTICATED_SEQUENCE_GAP:
                    raise ValueError("Replayed or out-of-order authenticated upload")
                # Do not materialize range(last, attacker_sequence).  A set has
                # unique values, so exactly gap-1 retained records inside the
                # interval proves that every skipped sequence was previously
                # authenticated and rejected.
                covered = sum(
                    1 for value in rejected_between
                    if last_sequence < value < upload.sequence
                )
                if covered != gap - 1:
                    raise ValueError("Replayed or out-of-order authenticated upload")
                if upload.envelope.nonce in self._seen_nonces_by_client.get(upload.client_id, set()):
                    raise ValueError("Reused AES-GCM nonce in authenticated session")
                aad = (
                    _bound_session_aad(
                        upload.session_id,
                        upload.client_id,
                        upload.round_id,
                        upload.sequence,
                        upload.authenticated_binding,
                    )
                    if upload.authenticated_binding
                    else _session_aad(
                        upload.session_id,
                        upload.client_id,
                        upload.round_id,
                        upload.sequence,
                    )
                )
                payload, metrics = open_session(
                    session.session_key,
                    upload.envelope,
                    aad,
                )
                pending_session_state.append(
                    (upload.client_id, upload.sequence, upload.envelope.nonce)
                )
            else:
                if self._mlkem is None:
                    raise RuntimeError("Legacy per-upload ML-KEM key is unavailable")
                payload, metrics = open_envelope(
                    self._mlkem.secret_key,
                    upload.envelope,
                    _aad(upload.client_id, upload.round_id),
                )
            try:
                encrypted_vector = EncryptedPackedVector.deserialize(payload)
            except ValueError as exc:
                payload_errors.append(f"client {upload.client_id}: {exc}")
                continue
            if payload_expectations is not None:
                expectation = payload_expectations.get(upload.client_id)
                if expectation is None:
                    raise ValueError("Missing expected encrypted payload structure")
                actual_packs = tuple(sorted(int(index) for index in encrypted_vector.packs))
                if encrypted_vector.vector_length != int(expectation.vector_length):
                    payload_errors.append(
                        f"client {upload.client_id}: encrypted payload vector length does not match frozen layout"
                    )
                if encrypted_vector.pack_size != int(expectation.pack_size):
                    payload_errors.append(
                        f"client {upload.client_id}: encrypted payload pack size does not match frozen layout"
                    )
                if actual_packs != tuple(expectation.pack_indices):
                    payload_errors.append(
                        f"client {upload.client_id}: encrypted payload pack support does not match frozen layout"
                    )
            encrypted_vectors.append(encrypted_vector)
            kem_ms += metrics["kem_decaps_ms"]
            aead_ms += metrics["aead_decrypt_ms"]
            total_bytes += upload.wire_size_bytes

        if expected is not None and seen_clients != set(expected):
            raise ValueError("Authenticated transport binding set does not match upload cohort")
        if payload_expectations is not None and seen_clients != set(payload_expectations):
            raise ValueError("Encrypted payload expectation set does not match upload cohort")
        if payload_errors:
            # Authenticated messages were received but the round was not
            # accepted. Record their sequence numbers only as skippable gaps;
            # do not commit nonce, completed-round, or accepted replay state.
            for client_id, sequence, _ in pending_session_state:
                rejected = self._rejected_sequences_by_client.setdefault(client_id, set())
                if sequence in rejected or len(rejected) < MAX_REJECTED_SEQUENCE_RECORDS:
                    rejected.add(sequence)
            raise ValueError("; ".join(payload_errors))
        started = time.perf_counter_ns()
        aggregate = self._ckks.aggregate(encrypted_vectors)
        aggregate_ms = (time.perf_counter_ns() - started) / 1e6
        support = audit_pack_support(
            [list(vector.packs) for vector in encrypted_vectors],
            aggregate.vector_length,
            aggregate.pack_size,
        )
        if support["support_active_packs"] != len(aggregate.packs):
            raise RuntimeError("Aggregated ciphertext support differs from client support union")
        for client_id, sequence, nonce in pending_session_state:
            self._last_sequence_by_client[client_id] = sequence
            self._seen_nonces_by_client.setdefault(client_id, set()).add(nonce)
            rejected = self._rejected_sequences_by_client.get(client_id)
            if rejected:
                rejected.difference_update(
                    {value for value in rejected if value <= sequence}
                )
        self._completed_rounds.add(int(round_id))
        return aggregate, {
            "kem_decaps_ms": kem_ms,
            "aead_decrypt_ms": aead_ms,
            "ckks_aggregate_ms": aggregate_ms,
            "upload_bytes_total": float(total_bytes),
            "aggregate_ciphertext_bytes": float(len(aggregate.serialize())),
            "num_clients": float(len(uploads)),
            "aggregate_pack_count": len(aggregate.packs),
            "client_pack_count_total": sum(len(vector.packs) for vector in encrypted_vectors),
            "authenticated_binding_bytes_total": binding_bytes_total,
            **support,
        }


def establish_authenticated_secure_aggregation(
    client_ids: Iterable[int],
    ckks_public_context: bytes,
    *,
    pack_size: int = 4096,
    ckks_parameters: CKKSParameters = CKKSParameters(),
    server_id: str = "secure-fl-coordinator",
) -> Tuple[SecureAggregationServer, Dict[int, SecureAggregationClient], PQCIntegrationStats]:
    """Create the unified ML-DSA -> ML-KEM -> AES-GCM -> CKKS path."""
    ids = [int(client_id) for client_id in client_ids]
    control = PQCFLControlPlane.establish([str(client_id) for client_id in ids], server_id=server_id)
    server_sessions = {int(key): value for key, value in control.server_sessions.items()}
    client_sessions = {int(key): value for key, value in control.client_sessions.items()}
    server = SecureAggregationServer(
        ckks_public_context,
        ckks_parameters=ckks_parameters,
        authenticated_sessions=server_sessions,
    )
    clients = {
        client_id: SecureAggregationClient(
            client_id,
            ckks_public_context,
            server.mlkem_public_key,
            pack_size=pack_size,
            ckks_parameters=ckks_parameters,
            authenticated_session=client_sessions[client_id],
        )
        for client_id in ids
    }
    return server, clients, control.stats
