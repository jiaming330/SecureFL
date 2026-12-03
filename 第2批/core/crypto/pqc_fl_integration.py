from __future__ import annotations

"""Integration glue between the PQC control plane and the real CKKS data plane.

Competition V3 separates the sender-side creation of an authenticated CKKS upload
from the receiver-side verification step. This lets the security demo inject
network-style tampering *between* those two boundaries and verify that the
coordinator rejects altered or replayed uploads before CKKS aggregation.

The persistent control plane is established once per logical FL client using
ML-KEM-768 + ML-DSA-65. Each real CKKS upload is protected by an HMAC-SHA256 tag
computed over a canonical manifest binding:

* session id / client id / round index,
* selected pack indices,
* SHA-256 digests of the actual serialized CKKS ciphertexts.

The coordinator recomputes that manifest from the received payload, compares it
to the authenticated sender manifest, verifies the HMAC, and enforces monotonic
per-client round numbers. Any failure raises ``AuthenticationError`` before the
public CKKS aggregation routine is called.
"""

from dataclasses import dataclass
import hashlib
import copy
import hmac
from time import perf_counter
from typing import Dict, Iterable, List, Mapping, Sequence

from .pqc_identity_channel import (
    AuthenticationError,
    EstablishedSession,
    PQCClient,
    PQCServer,
    build_ckks_round_manifest,
    canonical_json_bytes,
    public_algorithm_metadata,
)


@dataclass
class PQCIntegrationStats:
    clients: int
    handshake_wire_bytes_total: int
    mean_handshake_wire_bytes: float
    mean_handshake_time_s: float
    identity_setup_time_s: float
    handshake_receipts: tuple[dict, ...] = ()


@dataclass(frozen=True)
class AuthenticatedCKKSUpload:
    """Authenticated envelope created by the logical sender.

    ``manifest`` and ``mac_hex`` travel beside the binary CKKS payload. The
    ciphertext bytes themselves are intentionally not copied into this object;
    they are supplied separately to the receiver so the receiver can recompute
    their digests from what was actually received on the data plane.
    """

    client_id: str
    round_index: int
    manifest: Dict[str, object]
    mac_hex: str

    @property
    def auth_wire_bytes(self) -> int:
        # Reference wire accounting: canonical JSON manifest + raw 32-byte tag.
        return len(canonical_json_bytes(self.manifest)) + 32


class PQCFLControlPlane:
    """Persistent PQC sessions used to authenticate per-round CKKS uploads."""

    def __init__(
        self,
        *,
        server: PQCServer,
        clients: Mapping[str, PQCClient],
        client_sessions: Mapping[str, EstablishedSession],
        server_sessions: Mapping[str, EstablishedSession],
        identity_setup_time_s: float,
        handshake_receipts: Sequence[Mapping[str, object]] = (),
    ):
        self.server = server
        self.clients = dict(clients)
        self.client_sessions = dict(client_sessions)
        self.server_sessions = dict(server_sessions)
        self.identity_setup_time_s = float(identity_setup_time_s)
        self.handshake_receipts = tuple(dict(item) for item in handshake_receipts)
        self._last_round_by_client: Dict[str, int] = {}

    @classmethod
    def establish(cls, client_ids: Iterable[str], server_id: str = "competition-coordinator") -> "PQCFLControlPlane":
        t0 = perf_counter()
        server = PQCServer.create(server_id)
        clients: Dict[str, PQCClient] = {}
        client_sessions: Dict[str, EstablishedSession] = {}
        server_sessions: Dict[str, EstablishedSession] = {}
        handshake_receipts = []

        for cid in [str(x) for x in client_ids]:
            client = PQCClient.create(
                cid,
                trusted_server_signature_public_key=server.identity.public_key,
            )
            server.register_client_identity(cid, client.identity.public_key)
            offer = server.create_offer()
            response, client_session = client.respond_to_offer(offer)
            offer_wire = offer.to_wire_bytes()
            response_wire = response.to_wire_bytes()
            handshake_receipts.extend([
                {
                    "message_type": "mlkem_mldsa_server_offer",
                    "direction": "identity_server_to_client",
                    "sender_role": "identity_server", "receiver_role": f"client:{cid}",
                    "client_id": cid, "session_id": client_session.session_id,
                    "serialized_bytes": len(offer_wire),
                    "serialized_sha256": hashlib.sha256(offer_wire).hexdigest(),
                    "measurement_kind": "application_serialized",
                },
                {
                    "message_type": "mlkem_mldsa_client_response",
                    "direction": "client_to_identity_server",
                    "sender_role": f"client:{cid}", "receiver_role": "identity_server",
                    "client_id": cid, "session_id": client_session.session_id,
                    "serialized_bytes": len(response_wire),
                    "serialized_sha256": hashlib.sha256(response_wire).hexdigest(),
                    "measurement_kind": "application_serialized",
                },
            ])
            server_session = server.accept_response(
                response,
                client_signature_public_key=client.identity.public_key,
            )
            if client_session.session_key != server_session.session_key:
                raise AuthenticationError(f"PQC session-key mismatch for client {cid}")
            clients[cid] = client
            client_sessions[cid] = client_session
            server_sessions[cid] = server_session

        return cls(
            server=server,
            clients=clients,
            client_sessions=client_sessions,
            server_sessions=server_sessions,
            identity_setup_time_s=perf_counter() - t0,
            handshake_receipts=handshake_receipts,
        )

    @property
    def stats(self) -> PQCIntegrationStats:
        sessions = list(self.client_sessions.values())
        total_wire = sum(s.total_wire_bytes for s in sessions)
        return PQCIntegrationStats(
            clients=len(sessions),
            handshake_wire_bytes_total=int(total_wire),
            mean_handshake_wire_bytes=(float(total_wire) / len(sessions) if sessions else 0.0),
            mean_handshake_time_s=(sum(s.handshake_time_s for s in sessions) / len(sessions) if sessions else 0.0),
            identity_setup_time_s=self.identity_setup_time_s,
            handshake_receipts=self.handshake_receipts,
        )

    @staticmethod
    def _payload_components(payload: Sequence[object]) -> tuple[List[int], List[bytes]]:
        pack_indices = [int(item.pack_idx) for item in payload]
        ciphertexts = [bytes(item.ciphertext) for item in payload]
        return pack_indices, ciphertexts

    def create_authenticated_upload(
        self,
        *,
        round_index: int,
        client_id: str,
        encrypted_payload: Sequence[object],
    ) -> AuthenticatedCKKSUpload:
        """Sender-side boundary: authenticate the exact CKKS bytes to be sent."""
        cid = str(client_id)
        if cid not in self.client_sessions:
            raise AuthenticationError(f"No client-side PQC session for client {cid}")
        session = self.client_sessions[cid]
        pack_indices, ciphertexts = self._payload_components(encrypted_payload)
        manifest = build_ckks_round_manifest(
            session_id=session.session_id,
            client_id=cid,
            round_index=int(round_index),
            selected_pack_indices=pack_indices,
            serialized_ciphertexts=ciphertexts,
        )
        return AuthenticatedCKKSUpload(
            client_id=cid,
            round_index=int(round_index),
            manifest=manifest,
            mac_hex=session.manifest_mac(manifest),
        )

    def verify_authenticated_upload(
        self,
        *,
        envelope: AuthenticatedCKKSUpload,
        received_payload: Sequence[object],
        enforce_replay: bool = True,
    ) -> Dict[str, object]:
        """Receiver-side boundary: reject tampering/replay before aggregation.

        The coordinator does not trust the sender-provided digest list by itself.
        It rebuilds a manifest from the *received* pack indices and ciphertext
        bytes, then checks that this reconstructed manifest is exactly what the
        authenticated tag covers.
        """
        cid = str(envelope.client_id)
        if cid not in self.server_sessions:
            raise AuthenticationError(f"No server-side PQC session for client {cid}")

        if int(envelope.round_index) != int(envelope.manifest.get("round", -1)):
            raise AuthenticationError("Envelope round does not match authenticated manifest round")
        if str(envelope.manifest.get("client_id", "")) != cid:
            raise AuthenticationError("Envelope client id does not match authenticated manifest client id")

        if enforce_replay:
            last_round = self._last_round_by_client.get(cid, 0)
            if int(envelope.round_index) <= int(last_round):
                raise AuthenticationError(
                    f"Rejected replay/out-of-order upload from client {cid}: "
                    f"round {envelope.round_index} <= last accepted round {last_round}"
                )

        server_session = self.server_sessions[cid]
        pack_indices, ciphertexts = self._payload_components(received_payload)
        reconstructed = build_ckks_round_manifest(
            session_id=server_session.session_id,
            client_id=cid,
            round_index=int(envelope.round_index),
            selected_pack_indices=pack_indices,
            serialized_ciphertexts=ciphertexts,
        )

        # Constant-time comparison of canonical manifest bytes avoids accepting
        # a valid MAC that was computed over metadata different from what the
        # server actually received on the CKKS data plane.
        if not hmac.compare_digest(
            canonical_json_bytes(envelope.manifest),
            canonical_json_bytes(reconstructed),
        ):
            raise AuthenticationError(
                f"Rejected CKKS upload from client {cid}: received payload does not match authenticated manifest"
            )

        if not server_session.verify_manifest_mac(reconstructed, envelope.mac_hex):
            raise AuthenticationError(
                f"Rejected CKKS upload from client {cid}: manifest authentication failed"
            )

        if enforce_replay:
            self._last_round_by_client[cid] = int(envelope.round_index)

        return {
            "pqc_authenticated": True,
            "client_id": cid,
            "round_index": int(envelope.round_index),
            "auth_wire_bytes": int(envelope.auth_wire_bytes),
        }

    def authenticate_encrypted_uploads(
        self,
        *,
        round_index: int,
        client_ids: Sequence[str],
        encrypted_clients: Sequence[Sequence[object]],
    ) -> Dict[str, object]:
        """Normal training path: sender envelope -> server verification -> aggregate.

        This method keeps the V2 trainer API while internally using the V3
        two-boundary sender/receiver model.
        """
        if len(client_ids) != len(encrypted_clients):
            raise ValueError("client_ids and encrypted_clients must have equal length")

        t0 = perf_counter()
        overhead_bytes = 0
        verified = 0
        manifest_bytes_total = 0
        tag_bytes_total = 0

        for cid, payload in zip([str(x) for x in client_ids], encrypted_clients):
            envelope = self.create_authenticated_upload(
                round_index=int(round_index),
                client_id=cid,
                encrypted_payload=payload,
            )
            self.verify_authenticated_upload(
                envelope=envelope,
                received_payload=payload,
                enforce_replay=True,
            )
            manifest_bytes = len(canonical_json_bytes(envelope.manifest))
            manifest_bytes_total += manifest_bytes
            tag_bytes_total += 32
            overhead_bytes += envelope.auth_wire_bytes
            verified += 1

        dt = perf_counter() - t0
        return {
            "pqc_authenticated": True,
            "pqc_verified_uploads": int(verified),
            "pqc_rejected_uploads": 0,
            "pqc_round_auth_time_s": float(dt),
            "pqc_round_auth_overhead_bytes": int(overhead_bytes),
            "pqc_round_manifest_bytes": int(manifest_bytes_total),
            "pqc_round_mac_bytes": int(tag_bytes_total),
            "pqc_algorithms": public_algorithm_metadata(),
        }

    def make_tampered_manifest_rejected_test(
        self,
        *,
        client_id: str,
        round_index: int,
        pack_indices: Sequence[int],
        ciphertexts: Sequence[bytes],
    ) -> bool:
        """Compatibility self-test retained from V2."""
        cid = str(client_id)
        cs = self.client_sessions[cid]
        ss = self.server_sessions[cid]
        manifest = build_ckks_round_manifest(
            session_id=cs.session_id,
            client_id=cid,
            round_index=int(round_index),
            selected_pack_indices=pack_indices,
            serialized_ciphertexts=ciphertexts,
        )
        tag = cs.manifest_mac(manifest)
        tampered = copy.deepcopy(manifest)
        digests = list(tampered.get("ciphertext_sha256", []))
        if not digests:
            return False
        first = digests[0]
        digests[0] = ("0" if first[:1] != "0" else "1") + first[1:]
        tampered["ciphertext_sha256"] = digests
        return not ss.verify_manifest_mac(tampered, tag)
